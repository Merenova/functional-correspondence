"""Compact Llama/OLMo native WeightDiff slices and ActDiff residual writes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from torch import nn


@dataclass(frozen=True, slots=True)
class NativeWeightSlice:
    atom_id: str
    parameter_name: str
    axis: Literal["input", "output"]
    coordinate: int
    atom_class: str
    layer: int


@dataclass(frozen=True, slots=True)
class NativeActivationAtom:
    atom_id: str
    atom_class: Literal["mlp_channel", "attention_head"]
    layer: int
    coordinate: int


_OUTPUT_CLASSES = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")
_INPUT_CLASSES = ("o_proj", "down_proj")


def _layers(model: nn.Module) -> tuple[tuple[int, nn.Module, str], ...]:
    candidates = (
        (getattr(getattr(model, "model", None), "layers", None), "model.layers"),
        (getattr(model, "layers", None), "layers"),
        (
            getattr(getattr(getattr(model, "language_model", None), "model", None), "layers", None),
            "language_model.model.layers",
        ),
    )
    for values, prefix in candidates:
        if isinstance(values, (nn.ModuleList, list, tuple)) and all(
            isinstance(block, nn.Module) for block in values
        ):
            return tuple((index, block, f"{prefix}.{index}") for index, block in enumerate(values))
    raise TypeError("native atoms require a model with ordered decoder layers")


def _linear(block: nn.Module, group: str, projection: str) -> nn.Linear:
    module = getattr(block, group, None)
    if not isinstance(module, nn.Module):
        raise ValueError(f"native block lacks {group}")
    value = getattr(module, projection, None)
    if not isinstance(value, nn.Linear):
        raise ValueError(f"native block lacks unfused {group}.{projection}")
    if (
        getattr(module, "qkv_proj", None) is not None
        or getattr(module, "gate_up_proj", None) is not None
    ):
        raise ValueError("fused projections are not a registered native atom layout")
    return value


def _atom_id(layer: int, atom_class: str, coordinate: int) -> str:
    return f"native/{layer}/{atom_class}/{coordinate}"


def enumerate_native_weight_slices(model: nn.Module) -> tuple[NativeWeightSlice, ...]:
    """Enumerate seven compact operator-coordinate classes in registered layer order."""

    result: list[NativeWeightSlice] = []
    for layer, block, prefix in _layers(model):
        for atom_class in _OUTPUT_CLASSES:
            group = "self_attn" if atom_class.endswith("proj") and atom_class[0] in "qkv" else "mlp"
            projection = _linear(block, group, atom_class)
            for coordinate in range(projection.out_features):
                result.append(
                    NativeWeightSlice(
                        _atom_id(layer, atom_class, coordinate),
                        f"{prefix}.{group}.{atom_class}.weight",
                        "output",
                        coordinate,
                        atom_class,
                        layer,
                    )
                )
        for atom_class in _INPUT_CLASSES:
            group = "self_attn" if atom_class == "o_proj" else "mlp"
            projection = _linear(block, group, atom_class)
            for coordinate in range(projection.in_features):
                result.append(
                    NativeWeightSlice(
                        _atom_id(layer, atom_class, coordinate),
                        f"{prefix}.{group}.{atom_class}.weight",
                        "input",
                        coordinate,
                        atom_class,
                        layer,
                    )
                )
    return tuple(result)


def enumerate_native_activation_atoms(model: nn.Module) -> tuple[NativeActivationAtom, ...]:
    """Enumerate every native MLP channel and attention-head residual write."""

    result: list[NativeActivationAtom] = []
    for layer, block, _ in _layers(model):
        mlp = _linear(block, "mlp", "down_proj")
        attention = _linear(block, "self_attn", "o_proj")
        configuration = getattr(block.self_attn, "config", None)
        heads = getattr(configuration, "num_attention_heads", None)
        head_dim = getattr(block.self_attn, "head_dim", None)
        if (
            type(heads) is not int
            or type(head_dim) is not int
            or heads * head_dim != attention.in_features
        ):
            raise ValueError("attention head layout is ambiguous")
        for coordinate in range(mlp.in_features):
            result.append(
                NativeActivationAtom(
                    _atom_id(layer, "mlp_channel", coordinate), "mlp_channel", layer, coordinate
                )
            )
        for coordinate in range(heads):
            result.append(
                NativeActivationAtom(
                    _atom_id(layer, "attention_head", coordinate),
                    "attention_head",
                    layer,
                    coordinate,
                )
            )
    return tuple(result)
