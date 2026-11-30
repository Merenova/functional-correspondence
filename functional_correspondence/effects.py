"""Paper-level exact and first-order intervention effects."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch


def _floating_tensor(value: object, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} registered readout must return a torch tensor")
    if not value.is_floating_point():
        raise TypeError(f"{name} registered readout must return floating point values")
    return value


def first_order_effect[StateT](
    state_under_removal: Callable[[torch.Tensor], StateT],
    *,
    readout: Callable[[StateT], torch.Tensor],
    strength_zero: torch.Tensor,
) -> torch.Tensor:
    r"""Return ``-d Y(lambda removed) / d lambda`` at ``lambda = 0``.

    The minus sign fixes the natural-minus-intervened convention. Thus a
    parameter path ``W - lambda * alpha`` and an activation path
    ``z - lambda * a`` both return the positive directional derivative of the
    natural computation along the removed object. ``strength_zero`` is explicit
    only so callers can match the model's dtype and device without a backend
    abstraction.
    """

    if strength_zero.ndim != 0:
        raise ValueError("strength_zero must be scalar")
    if not strength_zero.is_floating_point():
        raise TypeError("strength_zero must use a floating point dtype")
    if strength_zero.detach().item() != 0.0:
        raise ValueError("strength_zero must be exactly zero")

    def evaluated(strength: torch.Tensor) -> torch.Tensor:
        return _floating_tensor(readout(state_under_removal(strength)), "first-order")

    natural, derivative = cast(
        tuple[torch.Tensor, torch.Tensor],
        torch.func.jvp(  # pyright: ignore[reportUnknownMemberType]
            evaluated,
            (strength_zero,),
            (torch.ones_like(strength_zero),),
            has_aux=False,
        ),
    )
    if not bool(torch.all(torch.isfinite(natural))):
        raise ValueError("natural registered readout must be finite")
    if not bool(torch.all(torch.isfinite(derivative))):
        raise ValueError("first-order effect must be finite")
    return -derivative
