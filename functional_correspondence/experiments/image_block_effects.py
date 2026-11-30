"""Minimal registered block-gain execution for the image-model experiment (section 6.2).

The caller owns endpoint loading and item materialization.  This module keeps
only the fixed image-model intervention semantics: whole eligible matrices, a CPU
float64 path, first-order natural-minus-removal effects, and the finite
``epsilon_demo`` quotient used for amount and exact-role validation.
"""

from __future__ import annotations

# The public ``nn.Module`` and readout boundaries intentionally accept generic
# endpoint outputs.
# pyright: reportAny=false, reportExplicitAny=false, reportUnreachable=false, reportUnknownArgumentType=false, reportUnknownVariableType=false
from collections.abc import Callable, Sequence
from typing import Any, Literal

import torch

from functional_correspondence.atoms.weight import (
    first_order_weight_effect,
    weight_atom,
)


_MATRIX_SUFFIXES = (
    "attn.qkv.weight",
    "attn.proj.weight",
    "mlp.fc1.weight",
    "mlp.fc2.weight",
)


def d1a_parameter_names(side: Literal["deit", "swin"]) -> tuple[str, ...]:
    """Return the fixed per-matrix image-model inventory in canonical model order."""

    if side == "deit":
        blocks = tuple(f"blocks.{layer}" for layer in range(12))
    elif side == "swin":
        blocks = tuple(
            f"layers.{stage}.blocks.{block}"
            for stage, count in enumerate((2, 2, 18, 2))
            for block in range(count)
        )
    else:
        raise ValueError("D1a side must be 'deit' or 'swin'")
    return tuple(f"{block}.{suffix}" for block in blocks for suffix in _MATRIX_SUFFIXES)


def evaluate_block_first_order_effects(
    model: torch.nn.Module,
    args: tuple[Any, ...],
    *,
    parameter_names: Sequence[str],
    readout: Callable[[Any], torch.Tensor],
) -> tuple[tuple[str, ...], torch.Tensor]:
    """Evaluate only the full registered per-matrix first-order inventory."""

    if model.training:
        raise ValueError("D1 v2 endpoint model must be in evaluation mode")
    floating_parameters = tuple(
        parameter for parameter in model.parameters() if parameter.is_floating_point()
    )
    if not floating_parameters or any(
        parameter.dtype != torch.float32 for parameter in floating_parameters
    ):
        raise ValueError("D1 v2 primitive model computation must use float32")
    device = floating_parameters[0].device
    if any(parameter.device != device for parameter in floating_parameters):
        raise ValueError("D1 v2 endpoint parameters must share one execution device")
    for value in args:
        if isinstance(value, torch.Tensor) and value.is_floating_point() and (
            value.dtype != torch.float32 or value.device != device
        ):
            raise ValueError("D1 v2 floating inputs must match the float32 model device")
    parameters = dict(model.named_parameters())
    if not parameter_names or len(set(parameter_names)) != len(parameter_names):
        raise ValueError("D1 block parameter names must be nonempty and unique")
    missing = [name for name in parameter_names if name not in parameters]
    if missing:
        raise KeyError(f"registered D1 parameters are absent from the endpoint: {missing}")
    atom_ids: list[str] = []
    effects: list[torch.Tensor] = []
    for name in parameter_names:
        atom_id = f"block/{name}"
        atom = weight_atom(model, atom_id=atom_id, directions={name: parameters[name].detach()})
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            effect = first_order_weight_effect(model, args, atoms=(atom,), readout=readout)
        if effect.dtype != torch.float32 or effect.device != device:
            raise ValueError("D1 v2 primitive effects must remain float32 on the model device")
        if not bool(torch.all(torch.isfinite(effect))):
            raise ValueError("D1 v2 primitive effects must be finite")
        atom_ids.append(atom_id)
        effects.append(effect.detach().clone())
    return tuple(atom_ids), torch.stack(effects)


__all__ = [
    "d1a_parameter_names",
    "evaluate_block_first_order_effects",
]
