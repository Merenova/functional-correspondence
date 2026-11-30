"""Stateless registered weight removals and their functional effects."""

# ``torch.func.functional_call`` exposes untyped arbitrary module I/O.
# pyright: reportAny=false, reportExplicitAny=false, reportPrivateUsage=false, reportUnnecessaryIsInstance=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnreachable=false

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import torch

from functional_correspondence.effects import first_order_effect


@dataclass(frozen=True, slots=True, eq=False)
class WeightAtom:
    """A named parameter direction registered to one concrete module."""

    atom_id: str
    _directions: Mapping[str, torch.Tensor] = field(repr=False, compare=False)
    _parameters: Mapping[str, torch.nn.Parameter] = field(repr=False, compare=False)

    @property
    def directions(self) -> Mapping[str, torch.Tensor]:
        """Return defensive copies; mutation cannot change the registered direction."""

        return MappingProxyType(
            {name: direction.detach().clone() for name, direction in self._directions.items()}
        )


def weight_atom(
    model: torch.nn.Module,
    *,
    atom_id: str,
    directions: Mapping[str, torch.Tensor],
) -> WeightAtom:
    """Register explicit parameter directions without changing ``model``."""

    if not isinstance(atom_id, str) or not atom_id:
        raise ValueError("atom_id must be non-empty text")
    if not directions:
        raise ValueError("weight atom must contain at least one parameter direction")
    parameters = dict(model.named_parameters())
    registered_directions: dict[str, torch.Tensor] = {}
    bindings: dict[str, torch.nn.Parameter] = {}
    for name, direction in directions.items():
        if name not in parameters:
            raise KeyError(f"weight atom parameter {name!r} is missing from the model")
        parameter = parameters[name]
        if not isinstance(direction, torch.Tensor):
            raise TypeError(f"weight atom direction for {name!r} must be a torch tensor")
        if direction.shape != parameter.shape:
            raise ValueError(f"weight atom direction for {name!r} has the wrong shape")
        if direction.dtype != parameter.dtype or direction.device != parameter.device:
            raise ValueError(
                f"weight atom direction for {name!r} must match parameter dtype and device"
            )
        if not bool(torch.all(torch.isfinite(direction))):
            raise ValueError(f"weight atom direction for {name!r} must be finite")
        registered_directions[name] = direction.detach().clone()
        bindings[name] = parameter
    return WeightAtom(
        atom_id=atom_id,
        _directions=MappingProxyType(registered_directions),
        _parameters=MappingProxyType(bindings),
    )


def _checked_atoms(
    model: torch.nn.Module, atoms: Sequence[WeightAtom]
) -> dict[str, list[torch.Tensor]]:
    parameters = dict(model.named_parameters())
    grouped: dict[str, list[torch.Tensor]] = {}
    for atom in atoms:
        if not isinstance(atom, WeightAtom):
            raise TypeError("weight removals require registered WeightAtom instances")
        if not atom._directions or set(atom._directions) != set(atom._parameters):
            raise ValueError("weight atom has invalid registered parameter bindings")
        for name, direction in atom._directions.items():
            if name not in parameters:
                raise KeyError(f"weight atom parameter {name!r} is missing from the model")
            parameter = parameters[name]
            if atom._parameters.get(name) is not parameter:
                raise ValueError("weight atom is registered to a different model")
            if not isinstance(direction, torch.Tensor):
                raise TypeError(f"weight atom direction for {name!r} must be a torch tensor")
            if direction.shape != parameter.shape:
                raise ValueError(f"weight atom direction for {name!r} has the wrong shape")
            if direction.dtype != parameter.dtype or direction.device != parameter.device:
                raise ValueError(
                    f"weight atom direction for {name!r} must match parameter dtype and device"
                )
            if not bool(torch.all(torch.isfinite(direction))):
                raise ValueError(f"weight atom direction for {name!r} must be finite")
            grouped.setdefault(name, []).append(direction)
    return grouped


def removed_parameters(
    model: torch.nn.Module,
    atoms: Sequence[WeightAtom],
    *,
    strength: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Return stateless ``W - strength * alpha`` parameters for registered atoms."""

    if strength.ndim != 0:
        raise ValueError("removal strength must be scalar")
    if not strength.is_floating_point():
        raise TypeError("removal strength must use a floating point dtype")
    grouped = _checked_atoms(model, atoms)
    result: dict[str, torch.Tensor] = dict(model.named_parameters())
    for name, directions in grouped.items():
        parameter = result[name]
        combined = sum(directions, torch.zeros_like(parameter))
        result[name] = (
            parameter - strength.to(dtype=parameter.dtype, device=parameter.device) * combined
        )
    return result


def _removed_output(
    model: torch.nn.Module,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    atoms: Sequence[WeightAtom],
    strength: torch.Tensor,
) -> Any:
    parameters = removed_parameters(model, atoms, strength=strength)
    return _functional_output(model, parameters, args, kwargs)


def _functional_output(
    model: torch.nn.Module,
    parameters: Mapping[str, torch.Tensor],
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> Any:
    """Evaluate with fresh parameter and buffer state, including under JVP."""

    temporary_parameters = {name: value.clone() for name, value in parameters.items()}
    temporary_buffers = {name: buffer.detach().clone() for name, buffer in model.named_buffers()}

    return torch.func.functional_call(
        model, (temporary_parameters, temporary_buffers), args, dict(kwargs)
    )


def first_order_weight_effect(
    model: torch.nn.Module,
    args: tuple[Any, ...],
    *,
    atoms: Sequence[WeightAtom],
    readout: Callable[[Any], torch.Tensor],
    kwargs: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    r"""Return ``D_W Y[alpha]`` for the registered ``W - lambda alpha`` path."""

    call_kwargs = {} if kwargs is None else kwargs
    zero = torch.zeros((), dtype=_atom_dtype(atoms), device=_atom_device(atoms))
    return first_order_effect(
        lambda strength: _removed_output(model, args, call_kwargs, atoms, strength),
        readout=readout,
        strength_zero=zero,
    )


def _atom_dtype(atoms: Sequence[WeightAtom]) -> torch.dtype:
    if not atoms or not atoms[0]._directions:
        raise ValueError("weight effects require at least one registered atom")
    return next(iter(atoms[0]._directions.values())).dtype


def _atom_device(atoms: Sequence[WeightAtom]) -> torch.device:
    if not atoms or not atoms[0]._directions:
        raise ValueError("weight effects require at least one registered atom")
    return next(iter(atoms[0]._directions.values())).device
