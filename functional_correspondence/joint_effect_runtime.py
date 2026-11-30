"""Exact simultaneous native interventions for the section 5 set and target-set removals.

This deliberately has no selector logic: callers supply already-frozen atoms and
supports.  Each support is applied in a single forward pass, never by summing
single-atom exact effects.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from torch.utils.hooks import RemovableHandle

from functional_correspondence.atoms.native import NativeActivationAtom, NativeWeightSlice
from functional_correspondence.model_effect_runtime import (
    LensItemTensors,
    SchemaFamily,
    _batched_objectives,
    _collate_lens_items,
    _enable_deterministic_backend,
    _model_input_device,
    _objective,
    _require_float32_model,
    _reraise_deterministic_error,
    _runtime_layers,
    _weight_module,
    natural_scalar_objectives_batch,
)

NativeAtom = NativeWeightSlice | NativeActivationAtom
E5W_SCALAR_PARITY_RULE_V3 = "e5w_scalar_exact_fp32_64eps_unit_floor_numeric_only/v3"


@dataclass(frozen=True, slots=True)
class ExactJointScalarEffect:
    """Natural-minus-simultaneously-removed scalar effect for one item."""

    natural: torch.Tensor
    removed: torch.Tensor
    effect: torch.Tensor


@dataclass(frozen=True, slots=True)
class ExactRestorationEffect:
    """One weight removal followed by exact natural-value ActDiff restoration."""

    natural: torch.Tensor
    weight_removed: torch.Tensor
    restored: torch.Tensor
    weight_effect: torch.Tensor
    restored_effect: torch.Tensor
    restoration_dose: float


def _atom_id_for(layer: int, atom_class: str, coordinate: int) -> str:
    return f"native/{layer}/{atom_class}/{coordinate}"


def _validate_atoms(atoms: Sequence[NativeAtom]) -> tuple[NativeAtom, ...]:
    result = tuple(atoms)
    if not result:
        raise ValueError("joint exact intervention requires at least one native atom")
    if len({atom.atom_id for atom in result}) != len(result):
        raise ValueError("joint exact intervention requires unique native atom IDs")
    first_type = type(result[0])
    if first_type not in {NativeWeightSlice, NativeActivationAtom} or any(
        type(atom) is not first_type for atom in result
    ):
        raise TypeError("one exact joint intervention cannot mix causal levels")
    return result


def _runtime_item(item: LensItemTensors, device: torch.device) -> LensItemTensors:
    return LensItemTensors(
        item.input_ids.to(device), item.scored_positions.to(device), item.scored_target_bytes
    )


def _validated_dose_map(
    atoms: Sequence[NativeAtom], strengths: Mapping[str, float] | None
) -> dict[str, float] | None:
    """Validate the exact-support fractional intervention contract."""

    if strengths is None:
        return None
    atom_ids = tuple(atom.atom_id for atom in atoms)
    if set(strengths) != set(atom_ids):
        missing = sorted(set(atom_ids) - set(strengths))
        extra = sorted(set(strengths) - set(atom_ids))
        raise ValueError(
            "strength/dose-map keys must exactly equal the intervention support "
            f"(missing={missing}, extra={extra})"
        )
    result = {atom_id: float(strengths[atom_id]) for atom_id in atom_ids}
    values = np.asarray(tuple(result.values()), dtype=np.float64)
    if not np.all(np.isfinite(values)) or np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("intervention strength/dose must be finite and lie in [0, 1]")
    return result


@contextmanager
def _simultaneous_weight_removal(
    model: nn.Module,
    atoms: Sequence[NativeWeightSlice],
    *,
    strengths: Mapping[str, float] | None = None,
) -> Iterator[None]:
    """Remove registered row/column fractions without dense weight copies.

    ``strengths=None`` preserves the plain hard-removal path exactly.
    """

    dose_map = _validated_dose_map(atoms, strengths)
    grouped: dict[nn.Linear, list[NativeWeightSlice]] = {}
    for atom in atoms:
        block = _runtime_layers(model)[atom.layer]
        grouped.setdefault(_weight_module(block, atom), []).append(atom)
    handles: list[RemovableHandle] = []
    try:
        for module, selected in grouped.items():
            output = tuple(sorted({atom.coordinate for atom in selected if atom.axis == "output"}))
            input_ = tuple(sorted({atom.coordinate for atom in selected if atom.axis == "input"}))
            output_doses = (
                None
                if dose_map is None
                else tuple(
                    dose_map[atom.atom_id]
                    for atom in sorted(
                        (atom for atom in selected if atom.axis == "output"),
                        key=lambda atom: atom.coordinate,
                    )
                )
            )
            input_doses = (
                None
                if dose_map is None
                else tuple(
                    dose_map[atom.atom_id]
                    for atom in sorted(
                        (atom for atom in selected if atom.axis == "input"),
                        key=lambda atom: atom.coordinate,
                    )
                )
            )
            if any(index >= module.out_features for index in output) or any(
                index >= module.in_features for index in input_
            ):
                raise ValueError("joint weight atom is incompatible with its registered module")

            def hook(
                _module: nn.Module,
                inputs: tuple[object, ...],
                value: object,
                *,
                _module_linear: nn.Linear = module,
                _output: tuple[int, ...] = output,
                _input: tuple[int, ...] = input_,
                _output_doses: tuple[float, ...] | None = output_doses,
                _input_doses: tuple[float, ...] | None = input_doses,
            ) -> torch.Tensor:
                if (
                    len(inputs) != 1
                    or not isinstance(inputs[0], torch.Tensor)
                    or not isinstance(value, torch.Tensor)
                ):
                    raise ValueError("joint linear hook received an invalid value")
                patched = value
                if _input:
                    columns = torch.tensor(_input, dtype=torch.long, device=value.device)
                    selected_inputs = inputs[0].index_select(-1, columns)
                    if _input_doses is not None:
                        selected_inputs = selected_inputs * torch.tensor(
                            _input_doses,
                            dtype=selected_inputs.dtype,
                            device=selected_inputs.device,
                        )
                    contribution = torch.nn.functional.linear(
                        selected_inputs,
                        _module_linear.weight.index_select(1, columns),
                        bias=None,
                    )
                    patched = patched - contribution
                if _output:
                    rows = torch.tensor(_output, dtype=torch.long, device=value.device)
                    patched = patched.clone()
                    selected_output = patched.index_select(-1, rows)
                    bias = (
                        torch.zeros_like(selected_output)
                        if _module_linear.bias is None
                        else _module_linear.bias.index_select(0, rows).expand_as(selected_output)
                    )
                    if _output_doses is None:
                        replacement = bias
                    else:
                        doses = torch.tensor(
                            _output_doses,
                            dtype=selected_output.dtype,
                            device=selected_output.device,
                        )
                        replacement = selected_output - (selected_output - bias) * doses
                    patched.index_copy_(-1, rows, replacement)
                return patched

            handles.append(module.register_forward_hook(hook))
        yield
    finally:
        for handle in reversed(handles):
            handle.remove()


@contextmanager
def _materialized_fractional_weight_removal(
    model: nn.Module,
    atoms: Sequence[NativeWeightSlice],
    *,
    strengths: Mapping[str, float],
) -> Iterator[None]:
    """Explicit parameter realization used only for runtime qualification."""

    dose_map = _validated_dose_map(atoms, strengths)
    assert dose_map is not None
    grouped: dict[nn.Linear, list[NativeWeightSlice]] = {}
    for atom in atoms:
        block = _runtime_layers(model)[atom.layer]
        grouped.setdefault(_weight_module(block, atom), []).append(atom)
    originals: dict[
        nn.Linear, tuple[tuple[int, ...], torch.Tensor, tuple[int, ...], torch.Tensor]
    ] = {}
    for module, selected in grouped.items():
        rows = tuple(sorted({atom.coordinate for atom in selected if atom.axis == "output"}))
        columns = tuple(sorted({atom.coordinate for atom in selected if atom.axis == "input"}))
        row_index = torch.tensor(rows, dtype=torch.long, device=module.weight.device)
        column_index = torch.tensor(columns, dtype=torch.long, device=module.weight.device)
        originals[module] = (
            rows,
            module.weight.index_select(0, row_index).detach().clone(),
            columns,
            module.weight.index_select(1, column_index).detach().clone(),
        )
    try:
        with torch.no_grad():
            for module, selected in grouped.items():
                for atom in selected:
                    factor = 1.0 - dose_map[atom.atom_id]
                    if atom.axis == "output":
                        module.weight[atom.coordinate, :].mul_(factor)
                    elif atom.axis == "input":
                        module.weight[:, atom.coordinate].mul_(factor)
                    else:
                        raise ValueError("registered weight atom has an invalid axis")
        yield
    finally:
        with torch.no_grad():
            for module, (rows, row_values, columns, column_values) in originals.items():
                if rows:
                    row_index = torch.tensor(rows, dtype=torch.long, device=module.weight.device)
                    module.weight.index_copy_(0, row_index, row_values)
                if columns:
                    column_index = torch.tensor(
                        columns, dtype=torch.long, device=module.weight.device
                    )
                    module.weight.index_copy_(1, column_index, column_values)


def _olmo_scale(norm: nn.Module, raw: torch.Tensor) -> torch.Tensor:
    gamma = getattr(norm, "weight", None)
    epsilon = getattr(norm, "variance_epsilon", None)
    if not isinstance(gamma, torch.Tensor) or not isinstance(epsilon, float):
        raise ValueError("OLMo RMSNorm has an incompatible registered surface")
    return gamma * torch.rsqrt(
        torch.mean(raw.float() * raw.float(), dim=-1, keepdim=True) + epsilon
    )


def _weight_vector(
    weights: Sequence[float] | None, count: int, *, device: torch.device, dtype: torch.dtype
) -> torch.Tensor | None:
    if weights is None:
        return None
    if len(weights) != count:
        raise ValueError("removal strengths must align with the selected coordinates")
    values = torch.tensor(tuple(float(w) for w in weights), device=device, dtype=dtype)
    if (
        not bool(torch.all(torch.isfinite(values)))
        or bool(torch.any(values < 0))
        or bool(torch.any(values > 1))
    ):
        raise ValueError("removal strength must be finite and lie in [0, 1]")
    return values


def _mlp_write(
    block: nn.Module,
    states: torch.Tensor,
    coordinates: tuple[int, ...],
    weights: Sequence[float] | None = None,
) -> torch.Tensor:
    mlp = block.mlp
    intermediate = mlp.act_fn(mlp.gate_proj(states)) * mlp.up_proj(states)
    index = torch.tensor(coordinates, device=states.device, dtype=torch.long)
    selected = intermediate.index_select(-1, index)
    scale = _weight_vector(weights, len(coordinates), device=states.device, dtype=selected.dtype)
    if scale is not None:
        selected = selected * scale
    return torch.nn.functional.linear(
        selected, mlp.down_proj.weight.index_select(1, index), bias=None
    )


def _attention_write(
    block: nn.Module,
    pre_output: torch.Tensor,
    coordinates: tuple[int, ...],
    weights: Sequence[float] | None = None,
) -> torch.Tensor:
    attention = block.self_attn
    head_dim = getattr(attention, "head_dim", None)
    if type(head_dim) is not int or head_dim <= 0:
        raise ValueError("registered attention head layout is incompatible")
    dimensions = torch.tensor(
        [
            dimension
            for head in coordinates
            for dimension in range(head * head_dim, (head + 1) * head_dim)
        ],
        device=pre_output.device,
        dtype=torch.long,
    )
    selected = pre_output.index_select(-1, dimensions)
    scale = _weight_vector(
        weights, len(coordinates), device=pre_output.device, dtype=selected.dtype
    )
    if scale is not None:
        selected = selected * scale.repeat_interleave(head_dim)
    return torch.nn.functional.linear(
        selected, attention.o_proj.weight.index_select(1, dimensions), bias=None
    )


class _ActivationPatch:
    """Patch registered residual writes as a union at their actual add sites."""

    def __init__(
        self,
        model: nn.Module,
        atoms: Sequence[NativeActivationAtom],
        *,
        schema_family: SchemaFamily,
        mode: Literal["capture", "remove", "restore"],
        natural_writes: Mapping[tuple[int, str], torch.Tensor] | None = None,
        strengths: Mapping[str, float] | None = None,
    ) -> None:
        self.model = model
        self.schema_family = schema_family
        self.mode = mode
        self.natural_writes = dict(natural_writes or {})
        self.captured: dict[tuple[int, str], torch.Tensor] = {}
        self._handles: list[RemovableHandle] = []
        grouped: dict[tuple[int, str], list[int]] = {}
        for atom in atoms:
            grouped.setdefault((atom.layer, atom.atom_class), []).append(atom.coordinate)
        self._coordinates = {key: tuple(sorted(set(values))) for key, values in grouped.items()}
        self._weights: dict[tuple[int, str], tuple[float, ...] | None] = {}
        if strengths is None:
            self._weights = {key: None for key in self._coordinates}
        else:
            dose_map = _validated_dose_map(atoms, strengths)
            assert dose_map is not None
            for key, coordinates in self._coordinates.items():
                layer, atom_class = key
                self._weights[key] = tuple(
                    dose_map[_atom_id_for(layer, atom_class, coordinate)]
                    for coordinate in coordinates
                )

    def __enter__(self) -> _ActivationPatch:
        for (layer, atom_class), coordinates in self._coordinates.items():
            block = _runtime_layers(self.model)[layer]
            if atom_class == "mlp_channel":
                self._install_mlp(layer, block, coordinates)
            elif atom_class == "attention_head":
                self._install_attention(layer, block, coordinates)
            else:
                raise ValueError("unsupported registered activation atom class")
        return self

    def __exit__(self, *_: object) -> None:
        for handle in reversed(self._handles):
            handle.remove()

    def _apply(
        self, key: tuple[int, str], natural_site: torch.Tensor, current: torch.Tensor
    ) -> torch.Tensor:
        if self.mode == "capture":
            self.captured[key] = current.detach().clone()
            return natural_site
        if self.mode == "remove":
            return natural_site - current
        try:
            frozen = self.natural_writes[key].to(
                device=natural_site.device, dtype=natural_site.dtype
            )
        except KeyError as error:
            raise ValueError("restoration lacks a selected natural activation write") from error
        if frozen.shape != natural_site.shape:
            raise ValueError("restoration natural write has an incompatible residual-add shape")
        return natural_site - current + frozen

    def _install_mlp(self, layer: int, block: nn.Module, coordinates: tuple[int, ...]) -> None:
        states: torch.Tensor | None = None

        def pre(_module: nn.Module, inputs: tuple[object, ...]) -> None:
            nonlocal states
            if len(inputs) != 1 or not isinstance(inputs[0], torch.Tensor):
                raise ValueError("joint MLP hook received invalid hidden states")
            states = inputs[0]

        self._handles.append(block.mlp.register_forward_pre_hook(pre))
        if self.schema_family == "llama":

            def patch(
                _module: nn.Module, _inputs: tuple[object, ...], output: object
            ) -> torch.Tensor:
                if states is None or not isinstance(output, torch.Tensor):
                    raise ValueError("joint Llama MLP capture is incomplete")
                return self._apply(
                    (layer, "mlp_channel"),
                    output,
                    _mlp_write(block, states, coordinates, self._weights[(layer, "mlp_channel")]),
                )

            self._handles.append(block.mlp.register_forward_hook(patch))
            return

        raw: torch.Tensor | None = None

        def capture_raw(_module: nn.Module, _inputs: tuple[object, ...], output: object) -> None:
            nonlocal raw
            if not isinstance(output, torch.Tensor):
                raise ValueError("joint OLMo MLP capture is incomplete")
            raw = output

        def patch_norm(
            _module: nn.Module, _inputs: tuple[object, ...], output: object
        ) -> torch.Tensor:
            if states is None or raw is None or not isinstance(output, torch.Tensor):
                raise ValueError("joint OLMo MLP normalization capture is incomplete")
            selected = _mlp_write(
                block, states, coordinates, self._weights[(layer, "mlp_channel")]
            ) * _olmo_scale(block.post_feedforward_layernorm, raw)
            return self._apply((layer, "mlp_channel"), output, selected)

        self._handles.append(block.mlp.register_forward_hook(capture_raw))
        self._handles.append(block.post_feedforward_layernorm.register_forward_hook(patch_norm))

    def _install_attention(
        self, layer: int, block: nn.Module, coordinates: tuple[int, ...]
    ) -> None:
        pre_output: torch.Tensor | None = None

        def pre(_module: nn.Module, inputs: tuple[object, ...]) -> None:
            nonlocal pre_output
            if len(inputs) != 1 or not isinstance(inputs[0], torch.Tensor):
                raise ValueError("joint attention hook received invalid pre-output")
            pre_output = inputs[0]

        self._handles.append(block.self_attn.o_proj.register_forward_pre_hook(pre))
        if self.schema_family == "llama":

            def patch(_module: nn.Module, _inputs: tuple[object, ...], output: object) -> object:
                if (
                    pre_output is None
                    or not isinstance(output, tuple)
                    or not isinstance(output[0], torch.Tensor)
                ):
                    raise ValueError("joint Llama attention capture is incomplete")
                return (
                    self._apply(
                        (layer, "attention_head"),
                        output[0],
                        _attention_write(
                            block, pre_output, coordinates, self._weights[(layer, "attention_head")]
                        ),
                    ),
                    *output[1:],
                )

            self._handles.append(block.self_attn.register_forward_hook(patch))
            return

        raw: torch.Tensor | None = None

        def capture_raw(_module: nn.Module, _inputs: tuple[object, ...], output: object) -> None:
            nonlocal raw
            if not isinstance(output, tuple) or not isinstance(output[0], torch.Tensor):
                raise ValueError("joint OLMo attention capture is incomplete")
            raw = output[0]

        def patch_norm(
            _module: nn.Module, _inputs: tuple[object, ...], output: object
        ) -> torch.Tensor:
            if pre_output is None or raw is None or not isinstance(output, torch.Tensor):
                raise ValueError("joint OLMo attention normalization capture is incomplete")
            selected = _attention_write(
                block, pre_output, coordinates, self._weights[(layer, "attention_head")]
            ) * _olmo_scale(block.post_attention_layernorm, raw)
            return self._apply((layer, "attention_head"), output, selected)

        self._handles.append(block.self_attn.register_forward_hook(capture_raw))
        self._handles.append(block.post_attention_layernorm.register_forward_hook(patch_norm))


@contextmanager
def _simultaneous_activation_removal(
    model: nn.Module,
    atoms: Sequence[NativeActivationAtom],
    *,
    schema_family: SchemaFamily,
    strengths: Mapping[str, float] | None = None,
) -> Iterator[None]:
    with _ActivationPatch(
        model, atoms, schema_family=schema_family, mode="remove", strengths=strengths
    ):
        yield


def exact_joint_scalar_effect(
    model: nn.Module,
    item: LensItemTensors,
    *,
    schema_family: SchemaFamily,
    atoms: Sequence[NativeAtom],
    natural: torch.Tensor | None = None,
    strengths: Mapping[str, float] | None = None,
) -> ExactJointScalarEffect:
    """Evaluate one exact simultaneous support in one native forward pass."""

    selected = _validate_atoms(atoms)
    _validated_dose_map(selected, strengths)
    _enable_deterministic_backend()
    _require_float32_model(model)
    model.eval()
    device = next(model.parameters()).device
    runtime_item = _runtime_item(item, device)
    try:
        with torch.no_grad():
            natural = (
                _objective(model, runtime_item).detach().clone()
                if natural is None
                else natural.detach().clone()
            )
            if (
                natural.dtype is not torch.float32
                or natural.shape != ()
                or not bool(torch.isfinite(natural))
            ):
                raise ValueError("cached natural objective must be one finite FP32 scalar")
            if isinstance(selected[0], NativeWeightSlice):
                with _simultaneous_weight_removal(
                    model,
                    tuple(selected),  # type: ignore[arg-type]
                    strengths=strengths,
                ):
                    removed = _objective(model, runtime_item).detach().clone()
            else:
                with _simultaneous_activation_removal(
                    model,
                    tuple(selected),
                    schema_family=schema_family,  # type: ignore[arg-type]
                    strengths=strengths,
                ):
                    removed = _objective(model, runtime_item).detach().clone()
    except RuntimeError as error:
        _reraise_deterministic_error(error)
    return ExactJointScalarEffect(natural, removed, (natural - removed).detach().clone())


def exact_joint_scalar_effects_batch(
    model: nn.Module,
    items: Sequence[LensItemTensors],
    *,
    schema_family: SchemaFamily,
    atoms: Sequence[NativeAtom],
    natural: Sequence[torch.Tensor] | None = None,
    pad_to_length: int | None = None,
    strengths: Mapping[str, float] | None = None,
) -> tuple[ExactJointScalarEffect, ...]:
    """Evaluate one simultaneous native intervention over an operational item batch."""

    selected = _validate_atoms(atoms)
    _validated_dose_map(selected, strengths)
    if not items:
        raise ValueError("joint exact item batching requires at least one item")
    if natural is not None and len(natural) != len(items):
        raise ValueError("cached natural objectives must match the joint item batch")
    _enable_deterministic_backend()
    _require_float32_model(model)
    model.eval()
    runtime_items = _collate_lens_items(
        items, device=_model_input_device(model), pad_to_length=pad_to_length
    )
    try:
        with torch.no_grad():
            natural_values = (
                _batched_objectives(model, runtime_items)
                if natural is None
                else torch.stack(tuple(value.detach().clone() for value in natural))
            )
            if isinstance(selected[0], NativeWeightSlice):
                with _simultaneous_weight_removal(
                    model,
                    tuple(selected),  # type: ignore[arg-type]
                    strengths=strengths,
                ):
                    removed_values = _batched_objectives(model, runtime_items)
            else:
                with _simultaneous_activation_removal(
                    model,
                    tuple(selected),
                    schema_family=schema_family,  # type: ignore[arg-type]
                    strengths=strengths,
                ):
                    removed_values = _batched_objectives(model, runtime_items)
    except RuntimeError as error:
        _reraise_deterministic_error(error)
    if (
        natural_values.dtype is not torch.float32
        or removed_values.dtype is not torch.float32
        or natural_values.shape != removed_values.shape
        or natural_values.numel() != len(items)
        or not bool(torch.all(torch.isfinite(natural_values)))
        or not bool(torch.all(torch.isfinite(removed_values)))
    ):
        raise ValueError("joint exact batch produced invalid scalar objectives")
    return tuple(
        ExactJointScalarEffect(
            natural_value.detach().clone(),
            removed_value.detach().clone(),
            (natural_value - removed_value).detach().clone(),
        )
        for natural_value, removed_value in zip(
            natural_values.unbind(), removed_values.unbind(), strict=True
        )
    )


def e5w_scalar_fp32_batch_parity_error_v3(
    name: str,
    expected: torch.Tensor,
    actual: torch.Tensor,
    atom_ids: tuple[str, ...],
) -> str | None:
    """Apply the scalar numerical-equivalence rule, including near-zero sign/zero flips.

    This is the scalar rule for weight-group joint removals.  It accepts a sign or
    exact-zero representation difference only when its absolute numerical
    difference remains inside the pre-approved unit-floor FP32 envelope.
    """

    reference = expected.detach().reshape(-1)
    candidate = actual.detach().reshape(-1)
    if (
        expected.dtype is not torch.float32
        or actual.dtype is not torch.float32
        or reference.shape != candidate.shape
        or reference.numel() != len(atom_ids)
    ):
        return f"{name}:invalid_shape_or_dtype"
    if not bool(torch.all(torch.isfinite(reference))) or not bool(
        torch.all(torch.isfinite(candidate))
    ):
        return f"{name}:nonfinite"
    left = reference.to(dtype=torch.float64)
    right = candidate.to(dtype=torch.float64)
    difference = torch.abs(right - left)
    scale = torch.maximum(
        torch.ones_like(left), torch.maximum(torch.abs(left), torch.abs(right))
    )
    bound = 64.0 * torch.finfo(torch.float32).eps * scale
    mismatch = difference > bound
    if not bool(torch.any(mismatch)):
        return None
    relative = torch.where(scale > 0.0, difference / scale, torch.zeros_like(scale))
    largest = int(torch.argmax(difference).item())
    return (
        f"{name}:max_abs={float(torch.max(difference)):.9g},"
        f"max_rel={float(torch.max(relative)):.9g},"
        f"mismatch_count={int(torch.count_nonzero(mismatch))},"
        f"largest_atom={atom_ids[largest]}"
    )


def require_exact_joint_item_batch_parity_e5w_scalar_v3(
    model: nn.Module,
    items: Sequence[LensItemTensors],
    *,
    schema_family: SchemaFamily,
    atoms: Sequence[NativeAtom],
    strengths: Mapping[str, float] | None = None,
) -> None:
    """Validate weight-group scalar batching under the scalar numerical-equivalence rule only."""

    if len(items) < 2:
        raise ValueError("joint exact batch parity requires at least two registered items")
    selected = _validate_atoms(atoms)
    _validated_dose_map(selected, strengths)
    reference = tuple(
        exact_joint_scalar_effect(
            model, item, schema_family=schema_family, atoms=selected, strengths=strengths
        )
        for item in items
    )
    naturals = natural_scalar_objectives_batch(model, items)
    candidate = exact_joint_scalar_effects_batch(
        model,
        items,
        schema_family=schema_family,
        atoms=selected,
        natural=naturals,
        strengths=strengths,
    )
    errors: list[str] = []
    support_id = "+".join(atom.atom_id for atom in selected)
    for item_index, (left, right) in enumerate(zip(reference, candidate, strict=True)):
        for name in ("natural", "removed", "effect"):
            error = e5w_scalar_fp32_batch_parity_error_v3(
                name,
                getattr(left, name).reshape(1),
                getattr(right, name).reshape(1),
                (support_id,),
            )
            if error is not None:
                errors.append(f"item={item_index}:{error}")
    if errors:
        raise RuntimeError("BLOCKED_E5W_SCALAR_ITEM_BATCH_PARITY_V3:" + ";".join(errors))


def exact_weight_to_activation_restorations_batch(
    model: nn.Module,
    items: Sequence[LensItemTensors],
    *,
    schema_family: SchemaFamily,
    weight_atoms: Sequence[NativeWeightSlice],
    activation_supports: Mapping[str, Sequence[NativeActivationAtom]],
    weight_strengths: Mapping[str, float],
    pad_to_length: int | None = None,
) -> dict[str, tuple[ExactRestorationEffect, ...]]:
    """Restore fixed packet supports for a fixed batch of registered items.

    This intentionally accepts one weight prescription and one named support
    map.  Callers must loop packets outside this primitive: mixing packets in
    one tensor batch would change the frozen intervention prescription.
    """

    if not items:
        raise ValueError("E4-R restoration item batching requires at least one item")
    weights = tuple(_validate_atoms(weight_atoms))
    dose_map = _validated_dose_map(weights, weight_strengths)
    assert dose_map is not None
    if not isinstance(weights[0], NativeWeightSlice) or not activation_supports:
        raise ValueError("multi-arm restoration requires weight doses and activation supports")
    supports: dict[str, tuple[NativeActivationAtom, ...]] = {}
    for name, atoms in activation_supports.items():
        selected = tuple(_validate_atoms(atoms))
        if not isinstance(selected[0], NativeActivationAtom):
            raise TypeError("multi-arm restoration requires activation supports")
        supports[name] = selected  # type: ignore[assignment]
    _enable_deterministic_backend()
    _require_float32_model(model)
    model.eval()
    runtime_items = _collate_lens_items(
        items, device=_model_input_device(model), pad_to_length=pad_to_length
    )
    captures: dict[str, _ActivationPatch] = {}
    restored_values: dict[str, torch.Tensor] = {}
    try:
        with torch.no_grad():
            with ExitStack() as stack:
                for name, atoms in supports.items():
                    captures[name] = stack.enter_context(
                        _ActivationPatch(model, atoms, schema_family=schema_family, mode="capture")
                    )
                natural_values = _batched_objectives(model, runtime_items)
            with _materialized_fractional_weight_removal(
                model,
                weights,
                strengths=dose_map,  # type: ignore[arg-type]
            ):
                weight_removed_values = _batched_objectives(model, runtime_items)
                for name, atoms in supports.items():
                    with _ActivationPatch(
                        model,
                        atoms,
                        schema_family=schema_family,
                        mode="restore",
                        natural_writes=captures[name].captured,
                    ):
                        restored_values[name] = _batched_objectives(model, runtime_items)
    except RuntimeError as error:
        _reraise_deterministic_error(error)
    expected_shape = (len(items),)
    if (
        natural_values.dtype is not torch.float32
        or weight_removed_values.dtype is not torch.float32
        or natural_values.shape != expected_shape
        or weight_removed_values.shape != expected_shape
        or any(
            values.dtype is not torch.float32 or values.shape != expected_shape
            for values in restored_values.values()
        )
        or not bool(torch.all(torch.isfinite(natural_values)))
        or not bool(torch.all(torch.isfinite(weight_removed_values)))
        or any(not bool(torch.all(torch.isfinite(values))) for values in restored_values.values())
    ):
        raise ValueError("E4-R restoration item batch produced invalid scalar objectives")
    return {
        name: tuple(
            ExactRestorationEffect(
                natural_value.detach().clone(),
                removed_value.detach().clone(),
                restored_value.detach().clone(),
                (natural_value - removed_value).detach().clone(),
                (natural_value - restored_value).detach().clone(),
                1.0,
            )
            for natural_value, removed_value, restored_value in zip(
                natural_values.unbind(),
                weight_removed_values.unbind(),
                restored_values[name].unbind(),
                strict=True,
            )
        )
        for name in supports
    }


class _ActivationWriteInputs:
    """Capture compact native-write inputs, never an atom-by-token write tensor."""

    def __init__(
        self,
        model: nn.Module,
        atoms: Sequence[NativeActivationAtom],
        *,
        schema_family: SchemaFamily,
    ) -> None:
        self.model = model
        self.schema_family = schema_family
        self.coordinates: dict[tuple[int, str], tuple[int, ...]] = {}
        for atom in atoms:
            key = (atom.layer, atom.atom_class)
            self.coordinates[key] = (*self.coordinates.get(key, ()), atom.coordinate)
        self.inputs: dict[tuple[int, str], torch.Tensor] = {}
        self.raw: dict[tuple[int, str], torch.Tensor] = {}
        self.handles: list[RemovableHandle] = []

    def __enter__(self) -> _ActivationWriteInputs:
        for (layer, atom_class), _coordinates in self.coordinates.items():
            block = _runtime_layers(self.model)[layer]
            if atom_class == "mlp_channel":
                self._install_mlp(layer, block)
            elif atom_class == "attention_head":
                self._install_attention(layer, block)
            else:
                raise ValueError("unsupported registered activation atom class")
        return self

    def __exit__(self, *_: object) -> None:
        for handle in reversed(self.handles):
            handle.remove()

    def _install_mlp(self, layer: int, block: nn.Module) -> None:
        key = (layer, "mlp_channel")

        def pre(_module: nn.Module, inputs: tuple[object, ...]) -> None:
            if len(inputs) != 1 or not isinstance(inputs[0], torch.Tensor):
                raise ValueError("E4-R MLP write capture received invalid hidden states")
            self.inputs[key] = inputs[0].detach().clone()

        self.handles.append(block.mlp.register_forward_pre_hook(pre))
        if self.schema_family == "olmo":

            def post(_module: nn.Module, _inputs: tuple[object, ...], output: object) -> None:
                if not isinstance(output, torch.Tensor):
                    raise ValueError("E4-R OLMo MLP write capture is incomplete")
                self.raw[key] = output.detach().clone()

            self.handles.append(block.mlp.register_forward_hook(post))

    def _install_attention(self, layer: int, block: nn.Module) -> None:
        key = (layer, "attention_head")

        def pre(_module: nn.Module, inputs: tuple[object, ...]) -> None:
            if len(inputs) != 1 or not isinstance(inputs[0], torch.Tensor):
                raise ValueError("E4-R attention write capture received invalid projection input")
            self.inputs[key] = inputs[0].detach().clone()

        self.handles.append(block.self_attn.o_proj.register_forward_pre_hook(pre))
        if self.schema_family == "olmo":

            def post(_module: nn.Module, _inputs: tuple[object, ...], output: object) -> None:
                if not isinstance(output, tuple) or not isinstance(output[0], torch.Tensor):
                    raise ValueError("E4-R OLMo attention write capture is incomplete")
                self.raw[key] = output[0].detach().clone()

            self.handles.append(block.self_attn.register_forward_hook(post))


def _activation_capture_layer_chunks(
    activations: tuple[NativeActivationAtom, ...], *, max_layers: int | None
) -> tuple[tuple[NativeActivationAtom, ...], ...]:
    """Partition a fixed activation inventory by consecutive registered layers.

    Capturing a write input is a layer-sized tensor irrespective of how many
    coordinates from that layer are later reduced.  Splitting by coordinate
    would therefore not reduce peak memory.  This helper instead repeats the
    deterministic natural/removed forward for disjoint consecutive layer
    groups, while retaining the original atom order within every returned
    profile vector.
    """

    if max_layers is None:
        return (activations,)
    if isinstance(max_layers, bool) or not isinstance(max_layers, int) or max_layers <= 0:
        raise ValueError("E4-R activation capture layer chunk must be a positive integer")
    layers: list[int] = []
    for atom in activations:
        if atom.layer not in layers:
            layers.append(atom.layer)
    chunks: list[tuple[NativeActivationAtom, ...]] = []
    for start in range(0, len(layers), max_layers):
        layer_set = frozenset(layers[start : start + max_layers])
        chunk = tuple(atom for atom in activations if atom.layer in layer_set)
        if not chunk:
            raise AssertionError("registered activation layer chunk is empty")
        chunks.append(chunk)
    return tuple(chunks)


def _e4r_coordinate_chunk() -> int:
    """Coordinate-block width for the section 5.1 write-delta reduction.

    Purely a memory/throughput knob: each block computes independent
    per-coordinate write energies whose per-atom scalars are concatenated, with
    no reduction across coordinates, so the width cannot change any returned
    value. It is exposed because the block tensor is [batch, seq, width, d_model]
    in float32 -- at width 32 with a long item and an 8B fp32 model resident that
    is the allocation that exhausts a 95 GiB card.
    """

    raw = os.environ.get("MC_E4R_COORDINATE_CHUNK", "32")
    try:
        width = int(raw)
    except ValueError as error:
        raise ValueError("MC_E4R_COORDINATE_CHUNK must be a positive integer") from error
    if width <= 0:
        raise ValueError("MC_E4R_COORDINATE_CHUNK must be a positive integer")
    return width


def _fractional_projection_columns(
    weight: torch.Tensor,
    dimensions: torch.Tensor,
    projection_doses: Sequence[tuple[str, int, float]],
) -> tuple[torch.Tensor, torch.Tensor]:
    natural = weight.index_select(1, dimensions)
    if not projection_doses:
        return natural, natural
    removed = natural.clone()
    dimension_positions = {int(value): index for index, value in enumerate(dimensions.tolist())}
    for axis, coordinate, dose in projection_doses:
        factor = 1.0 - dose
        if axis == "output":
            removed[coordinate, :].mul_(factor)
        elif coordinate in dimension_positions:
            removed[:, dimension_positions[coordinate]].mul_(factor)
    return natural, removed


def _fractional_linear_output(
    module: nn.Linear,
    inputs: torch.Tensor,
    projection_doses: Sequence[tuple[str, int, float]],
) -> torch.Tensor:
    natural = module(inputs)
    if not projection_doses:
        return natural
    removed = natural
    input_doses = tuple(
        (coordinate, dose) for axis, coordinate, dose in projection_doses if axis == "input"
    )
    if input_doses:
        columns = torch.tensor(
            [coordinate for coordinate, _ in input_doses],
            dtype=torch.long,
            device=inputs.device,
        )
        selected = inputs.index_select(-1, columns) * torch.tensor(
            [dose for _, dose in input_doses], dtype=inputs.dtype, device=inputs.device
        )
        removed = removed - torch.nn.functional.linear(
            selected, module.weight.index_select(1, columns), bias=None
        )
    output_doses = tuple(
        (coordinate, dose) for axis, coordinate, dose in projection_doses if axis == "output"
    )
    if output_doses:
        rows = torch.tensor(
            [coordinate for coordinate, _ in output_doses],
            dtype=torch.long,
            device=inputs.device,
        )
        selected = removed.index_select(-1, rows)
        bias = (
            torch.zeros_like(selected)
            if module.bias is None
            else module.bias.index_select(0, rows).expand_as(selected)
        )
        doses = torch.tensor(
            [dose for _, dose in output_doses], dtype=selected.dtype, device=selected.device
        )
        removed = removed.clone()
        removed.index_copy_(-1, rows, selected - (selected - bias) * doses)
    return removed


@torch.no_grad()
def _write_delta_energy(
    natural_inputs: torch.Tensor,
    removed_inputs: torch.Tensor,
    weight: torch.Tensor,
    coordinates: tuple[int, ...],
    *,
    natural_scale: torch.Tensor | None,
    removed_scale: torch.Tensor | None,
    projection_doses: Sequence[tuple[str, int, float]] = (),
) -> torch.Tensor:
    """Return one mean-token squared delta per atom using bounded coordinate chunks."""

    if natural_inputs.shape != removed_inputs.shape or natural_inputs.ndim != 3:
        raise ValueError("E4-R activation write inputs have incompatible shapes")
    if weight.ndim != 2 or natural_inputs.shape[-1] != weight.shape[1]:
        raise ValueError("E4-R activation write inputs do not match their projection")
    if (natural_scale is None) != (removed_scale is None):
        raise ValueError("E4-R activation normalization capture is incomplete")
    if natural_scale is not None and (
        natural_scale.shape != natural_inputs.shape[:2] + (weight.shape[0],)
        or removed_scale is None
        or removed_scale.shape != natural_scale.shape
    ):
        raise ValueError("E4-R activation normalization scale has an incompatible shape")
    result: list[torch.Tensor] = []
    width = _e4r_coordinate_chunk()
    for start in range(0, len(coordinates), width):
        current = coordinates[start : start + width]
        index = torch.tensor(current, dtype=torch.long, device=weight.device)
        natural_weight, removed_weight = _fractional_projection_columns(
            weight, index, projection_doses
        )
        natural = natural_inputs.index_select(-1, index).unsqueeze(-1) * natural_weight.transpose(
            0, 1
        )
        removed = removed_inputs.index_select(-1, index).unsqueeze(-1) * removed_weight.transpose(
            0, 1
        )
        if natural_scale is not None:
            natural = natural * natural_scale.unsqueeze(-2)
            removed = removed * removed_scale.unsqueeze(-2)  # type: ignore[union-attr]
        result.append((natural - removed).float().square().sum(dim=-1).mean(dim=(0, 1)))
    return torch.cat(result)


@torch.no_grad()
def _attention_write_delta_energy(
    natural_inputs: torch.Tensor,
    removed_inputs: torch.Tensor,
    weight: torch.Tensor,
    coordinates: tuple[int, ...],
    *,
    head_dim: int,
    natural_scale: torch.Tensor | None,
    removed_scale: torch.Tensor | None,
    projection_doses: Sequence[tuple[str, int, float]] = (),
) -> torch.Tensor:
    """Stream each head's full residual write, preserving within-head cross terms."""

    if head_dim <= 0:
        raise ValueError("registered attention head layout is incompatible")
    result: list[torch.Tensor] = []
    width = _e4r_coordinate_chunk()
    for start in range(0, len(coordinates), width):
        heads = coordinates[start : start + width]
        dimensions = torch.tensor(
            [
                dimension
                for head in heads
                for dimension in range(head * head_dim, (head + 1) * head_dim)
            ],
            dtype=torch.long,
            device=weight.device,
        )
        if natural_inputs.shape != removed_inputs.shape or natural_inputs.ndim != 3:
            raise ValueError("E4-R attention write inputs have incompatible shapes")
        if weight.ndim != 2 or natural_inputs.shape[-1] != weight.shape[1]:
            raise ValueError("E4-R attention write inputs do not match their projection")
        natural_weight, removed_weight = _fractional_projection_columns(
            weight, dimensions, projection_doses
        )
        natural = torch.einsum(
            "bthd,ohd->btho",
            natural_inputs.index_select(-1, dimensions).reshape(
                *natural_inputs.shape[:2], len(heads), head_dim
            ),
            natural_weight.reshape(weight.shape[0], len(heads), head_dim),
        )
        removed = torch.einsum(
            "bthd,ohd->btho",
            removed_inputs.index_select(-1, dimensions).reshape(
                *removed_inputs.shape[:2], len(heads), head_dim
            ),
            removed_weight.reshape(weight.shape[0], len(heads), head_dim),
        )
        if (natural_scale is None) != (removed_scale is None):
            raise ValueError("E4-R activation normalization capture is incomplete")
        if natural_scale is not None:
            if (
                natural_scale.shape != natural.shape[:2] + (natural.shape[-1],)
                or removed_scale is None
                or removed_scale.shape != natural_scale.shape
            ):
                raise ValueError("E4-R activation normalization scale has an incompatible shape")
            natural = natural * natural_scale.unsqueeze(-2)
            removed = removed * removed_scale.unsqueeze(-2)
        result.append((natural - removed).float().square().sum(dim=-1).mean(dim=(0, 1)))
    return torch.cat(result)


def _activation_perturbation_energy_array_from_captures(
    model: nn.Module,
    *,
    schema_family: SchemaFamily,
    runtime_item: LensItemTensors,
    weights: tuple[NativeWeightSlice, ...],
    activations: tuple[NativeActivationAtom, ...],
    dose_map: dict[str, float] | None,
    natural: _ActivationWriteInputs,
    removed: _ActivationWriteInputs,
) -> NDArray[np.float32]:
    groups: dict[tuple[int, str], list[NativeActivationAtom]] = {}
    for atom in activations:
        groups.setdefault((atom.layer, atom.atom_class), []).append(atom)
    activation_index = {atom.atom_id: index for index, atom in enumerate(activations)}
    energy = np.empty(len(activations), dtype=np.float32)
    for key, atoms in groups.items():
        layer, atom_class = key
        coordinates = tuple(atom.coordinate for atom in atoms)
        block = _runtime_layers(model)[layer]
        scored_positions = runtime_item.scored_positions.to(natural.inputs[key].device)
        natural_inputs = natural.inputs[key].index_select(1, scored_positions)
        removed_inputs = removed.inputs[key].index_select(1, scored_positions)
        if atom_class == "mlp_channel":
            gate_doses = (
                tuple(
                    (atom.axis, atom.coordinate, dose_map[atom.atom_id])
                    for atom in weights
                    if atom.layer == layer and _weight_module(block, atom) is block.mlp.gate_proj
                )
                if dose_map is not None
                else ()
            )
            up_doses = (
                tuple(
                    (atom.axis, atom.coordinate, dose_map[atom.atom_id])
                    for atom in weights
                    if atom.layer == layer and _weight_module(block, atom) is block.mlp.up_proj
                )
                if dose_map is not None
                else ()
            )
            projection_doses = (
                tuple(
                    (atom.axis, atom.coordinate, dose_map[atom.atom_id])
                    for atom in weights
                    if atom.layer == layer and _weight_module(block, atom) is block.mlp.down_proj
                )
                if dose_map is not None
                else ()
            )
            natural_input = block.mlp.act_fn(block.mlp.gate_proj(natural_inputs))
            natural_input = natural_input * block.mlp.up_proj(natural_inputs)
            removed_input = block.mlp.act_fn(
                _fractional_linear_output(block.mlp.gate_proj, removed_inputs, gate_doses)
            )
            removed_input = removed_input * _fractional_linear_output(
                block.mlp.up_proj, removed_inputs, up_doses
            )
            natural_scale = (
                _olmo_scale(
                    block.post_feedforward_layernorm,
                    natural.raw[key].index_select(1, scored_positions),
                )
                if schema_family == "olmo"
                else None
            )
            removed_scale = (
                _olmo_scale(
                    block.post_feedforward_layernorm,
                    removed.raw[key].index_select(1, scored_positions),
                )
                if schema_family == "olmo"
                else None
            )
            values = _write_delta_energy(
                natural_input,
                removed_input,
                block.mlp.down_proj.weight,
                coordinates,
                natural_scale=natural_scale,
                removed_scale=removed_scale,
                projection_doses=projection_doses,
            )
        else:
            attention = block.self_attn
            head_dim = getattr(attention, "head_dim", None)
            if type(head_dim) is not int or head_dim <= 0:
                raise ValueError("registered attention head layout is incompatible")
            projection_doses = (
                tuple(
                    (atom.axis, atom.coordinate, dose_map[atom.atom_id])
                    for atom in weights
                    if atom.layer == layer and _weight_module(block, atom) is attention.o_proj
                )
                if dose_map is not None
                else ()
            )
            values = _attention_write_delta_energy(
                natural_inputs,
                removed_inputs,
                attention.o_proj.weight,
                coordinates,
                head_dim=head_dim,
                natural_scale=(
                    _olmo_scale(
                        block.post_attention_layernorm,
                        natural.raw[key].index_select(1, scored_positions),
                    )
                    if schema_family == "olmo"
                    else None
                ),
                removed_scale=(
                    _olmo_scale(
                        block.post_attention_layernorm,
                        removed.raw[key].index_select(1, scored_positions),
                    )
                    if schema_family == "olmo"
                    else None
                ),
                projection_doses=projection_doses,
            )
        indices = np.asarray([activation_index[atom.atom_id] for atom in atoms], dtype=np.int64)
        energy[indices] = values.detach().cpu().numpy()
    return energy


@dataclass(frozen=True, slots=True)
class _ActivationWriteInputSlice:
    """One registered item's unpadded view of a batched write capture."""

    inputs: dict[tuple[int, str], torch.Tensor]
    raw: dict[tuple[int, str], torch.Tensor]


def _slice_activation_write_inputs(
    captures: _ActivationWriteInputs,
    *,
    item_index: int,
    item_length: int,
) -> _ActivationWriteInputSlice:
    """Drop batch peers and padding before the unchanged scored-position reduction."""

    if item_index < 0 or item_length <= 0:
        raise ValueError("E4-R item batch capture slice is invalid")
    return _ActivationWriteInputSlice(
        inputs={
            key: value[item_index : item_index + 1, :item_length].detach()
            for key, value in captures.inputs.items()
        },
        raw={
            key: value[item_index : item_index + 1, :item_length].detach()
            for key, value in captures.raw.items()
        },
    )


def weight_induced_activation_perturbation_energy_arrays_item_batch(
    model: nn.Module,
    items: Sequence[LensItemTensors],
    *,
    schema_family: SchemaFamily,
    weight_atoms: Sequence[NativeWeightSlice],
    weight_strengths: Mapping[str, float] | None,
    activation_atoms: Sequence[NativeActivationAtom],
    pad_to_length: int | None = None,
    activation_capture_layer_chunk: int | None = None,
) -> tuple[NDArray[np.float32], ...]:
    """Profile one frozen weight prescription over a fixed batch of items.

    Natural and removed forwards are shared across items only.  The existing
    per-item scored-position reduction is deliberately retained verbatim after
    slicing each capture back to its registered (unpadded) sequence length.
    """

    if not items:
        raise ValueError("E4-R realization item batching requires at least one item")
    activations = tuple(_validate_atoms(activation_atoms))
    if not isinstance(activations[0], NativeActivationAtom):
        raise TypeError("E4-R requires ActDiff write atoms")
    capture_chunks = _activation_capture_layer_chunks(
        activations, max_layers=activation_capture_layer_chunk
    )
    weights = tuple(_validate_atoms(weight_atoms))
    if not isinstance(weights[0], NativeWeightSlice):
        raise TypeError("E4-R requires WeightDiff removal atoms")
    dose_map = _validated_dose_map(weights, weight_strengths)
    if dose_map is None:
        dose_map = {atom.atom_id: 1.0 for atom in weights}
    _enable_deterministic_backend()
    _require_float32_model(model)
    model.eval()
    runtime_items = _collate_lens_items(
        items, device=_model_input_device(model), pad_to_length=pad_to_length
    )
    try:
        with torch.no_grad():
            results = [np.empty(len(activations), dtype=np.float32) for _ in items]
            activation_index = {atom.atom_id: index for index, atom in enumerate(activations)}
            for capture_atoms in capture_chunks:
                with _ActivationWriteInputs(
                    model, capture_atoms, schema_family=schema_family
                ) as natural:
                    _ = _batched_objectives(model, runtime_items)
                with (
                    _simultaneous_weight_removal(model, weights, strengths=weight_strengths),
                    _ActivationWriteInputs(
                        model, capture_atoms, schema_family=schema_family
                    ) as removed,
                ):
                    _ = _batched_objectives(model, runtime_items)
                indices = np.asarray(
                    [activation_index[atom.atom_id] for atom in capture_atoms], dtype=np.int64
                )
                for index, item in enumerate(items):
                    values = _activation_perturbation_energy_array_from_captures(
                        model,
                        schema_family=schema_family,
                        runtime_item=item,
                        weights=weights,  # type: ignore[arg-type]
                        activations=capture_atoms,
                        dose_map=dose_map,
                        natural=_slice_activation_write_inputs(
                            natural, item_index=index, item_length=runtime_items.lengths[index]
                        ),
                        removed=_slice_activation_write_inputs(
                            removed, item_index=index, item_length=runtime_items.lengths[index]
                        ),
                    )
                    results[index][indices] = values
            return tuple(results)
    except RuntimeError as error:
        _reraise_deterministic_error(error)
