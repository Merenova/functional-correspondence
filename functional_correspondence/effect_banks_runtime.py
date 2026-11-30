"""Minimal reusable endpoint effect banks (section 2) from registered scalar-effect streams."""

from __future__ import annotations

import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import numpy as np
import torch
import yaml
from numpy.typing import NDArray

from functional_correspondence.atoms.native import (
    enumerate_native_activation_atoms,
    enumerate_native_weight_slices,
)
from functional_correspondence.inputs import (
    CommonLensManifest,
    InputMaterializationError,
    TokenizedItemEvidence,
    validate_common_manifest,
)
from functional_correspondence.model_effect_runtime import (
    EffectObservation,
    FirstOrderItemEffects,
    LensItemTensors,
    LoadedEndpoint,
    first_order_item_effects,
    first_order_item_effects_batch,
    load_frozen_hf_endpoint,
    require_exact_item_batch_parity,
    tokenized_registered_item,
)
from functional_correspondence.runner import emit_progress

Lens = Literal["general", "instruction"]
Level = Literal["weight", "activation"]


@dataclass(frozen=True, slots=True)
class EndpointLevelBank:
    """One causal level's amounts and temporary FP32 item values in atom order."""

    atom_ids: tuple[str, ...]
    amounts: NDArray[np.float64]
    masses: NDArray[np.float64]
    profiles: NDArray[np.float32]
    role_defined: NDArray[np.bool_]
    representation_profiles: NDArray[np.float32] | None
    representation_defined: NDArray[np.bool_] | None
    profile_kind: Literal["normalized", "effect", "energy"] = "normalized"
    representation_profile_kind: Literal["normalized", "energy"] | None = None


@dataclass(frozen=True, slots=True)
class EndpointLensBank:
    """One reusable endpoint/lens effect bank; no edge-specific copy is made."""

    endpoint_id: str
    lens: Lens
    mass_item_ids: tuple[str, ...]
    role_item_ids: tuple[str, ...]
    weight: EndpointLevelBank
    activation: EndpointLevelBank


@dataclass(slots=True)
class _VectorPairwiseReducer:
    """Registered-order binary64 pairwise reduction for atom-aligned leaves."""

    width: int
    _levels: list[NDArray[np.float64] | None]

    def __init__(self, width: int) -> None:
        if width <= 0:
            raise ValueError("pairwise reducer width must be positive")
        self.width = width
        self._levels = []

    def add(self, leaf: NDArray[np.float64]) -> None:
        current = np.asarray(leaf, dtype=np.float64)
        if current.shape != (self.width,) or not np.all(np.isfinite(current)):
            raise ValueError("pairwise reduction leaf must be a finite atom-aligned vector")
        current = current.copy()
        level = 0
        while level < len(self._levels) and self._levels[level] is not None:
            earlier = self._levels[level]
            assert earlier is not None
            current = earlier + current  # earlier logical leaves remain left.
            self._levels[level] = None
            level += 1
        if level == len(self._levels):
            self._levels.append(current)
        else:
            self._levels[level] = current

    def finish(self) -> NDArray[np.float64]:
        result = np.zeros(self.width, dtype=np.float64)
        have_result = False
        for current in reversed(self._levels):
            if current is None:
                continue
            result = current.copy() if not have_result else result + current
            have_result = True
        return result


ItemBuilder = Callable[..., object]
EffectStream = Callable[..., object]
BulkEffects = Callable[..., FirstOrderItemEffects]
BatchEffects = Callable[..., tuple[FirstOrderItemEffects, ...]]


def _ids(value: tuple[str, ...], name: str) -> tuple[str, ...]:
    if not value or len(set(value)) != len(value) or any(not item for item in value):
        raise ValueError(f"{name} must be unique nonempty canonical IDs")
    return value


def _freeze_float64(value: NDArray[np.float64]) -> NDArray[np.float64]:
    result = np.ascontiguousarray(value, dtype=np.float64)
    result.flags.writeable = False
    return result


def _freeze_float32(value: NDArray[np.float32]) -> NDArray[np.float32]:
    result = np.ascontiguousarray(value, dtype=np.float32)
    result.flags.writeable = False
    return result


def _freeze_bool(value: NDArray[np.bool_]) -> NDArray[np.bool_]:
    result = np.ascontiguousarray(value, dtype=np.bool_)
    result.flags.writeable = False
    return result


def _pairwise_axis_zero(values: NDArray[np.float64]) -> NDArray[np.float64]:
    nodes = np.asarray(values, dtype=np.float64)
    while nodes.shape[0] > 1:
        pair_count = nodes.shape[0] // 2
        reduced = np.empty((pair_count + nodes.shape[0] % 2, nodes.shape[1]), dtype=np.float64)
        if pair_count:
            reduced[:pair_count] = nodes[: 2 * pair_count : 2] + nodes[1 : 2 * pair_count : 2]
        if nodes.shape[0] % 2:
            reduced[-1] = nodes[-1]
        nodes = reduced
    return np.zeros(values.shape[1], dtype=np.float64) if nodes.size == 0 else nodes[0]


def _profiles_from_fp32_items(
    values: NDArray[np.float32], *, square: bool
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Transpose the FP32 cache and determine roles with canonical FP64 energy reductions."""

    if values.ndim != 2 or values.shape[0] == 0 or not np.all(np.isfinite(values)):
        raise ValueError("profile item cache must be a finite nonempty matrix")
    profiles = np.ascontiguousarray(values.T, dtype=np.float32)
    defined = np.zeros(values.shape[1], dtype=np.bool_)
    for start in range(0, values.shape[1], 4096):
        stop = min(start + 4096, values.shape[1])
        block = np.asarray(values[:, start:stop], dtype=np.float64)
        energy = block * block if square else block
        totals = _pairwise_axis_zero(energy)
        available = totals != 0.0
        defined[start:stop] = available
    return profiles, defined


def _cache_array(
    directory: Path | None, name: str, shape: tuple[int, ...], dtype: np.dtype[np.generic]
) -> NDArray[np.generic]:
    if directory is None:
        return np.zeros(shape, dtype=dtype)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.npy"
    mode = "r+" if path.is_file() else "w+"
    try:
        value = np.lib.format.open_memmap(path, mode=mode, dtype=dtype, shape=shape)
    except ValueError as error:
        raise ValueError(f"temporary profile cache is incompatible: {path.name}") from error
    return value


def _scalar(observation: EffectObservation, *, name: str) -> np.float64:
    value = observation.effect
    if (
        not isinstance(value, torch.Tensor)
        or value.dtype is not torch.float32
        or value.numel() != 1
    ):
        raise TypeError(f"{name} must be one float32 scalar")
    result = np.float64(value.detach().cpu().item())
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _representation_energy(observation: EffectObservation) -> np.float64:
    value = observation.representation_energy
    if (
        not isinstance(value, torch.Tensor)
        or value.dtype is not torch.float32
        or value.numel() != 1
    ):
        raise TypeError("activation representation energy must be one float32 scalar")
    result = np.float64(value.detach().cpu().item())
    if not np.isfinite(result) or result < 0.0:
        raise ValueError("activation representation energy must be finite and nonnegative")
    return result


def _scalar_tree_sum(values: NDArray[np.float64]) -> np.float64:
    nodes = np.asarray(values, dtype=np.float64).reshape(-1).copy()
    while nodes.size > 1:
        pair_count = nodes.size // 2
        next_nodes = np.empty(pair_count + nodes.size % 2, dtype=np.float64)
        if pair_count:
            next_nodes[:pair_count] = nodes[: 2 * pair_count : 2] + nodes[1 : 2 * pair_count : 2]
        if nodes.size % 2:
            next_nodes[-1] = nodes[-1]
        nodes = next_nodes
    return np.float64(0.0) if nodes.size == 0 else nodes[0]


def _build_item(
    loaded: LoadedEndpoint, evidence: TokenizedItemEvidence, lens: Lens, device: torch.device
) -> LensItemTensors:
    del device  # The loaded endpoint owns its embedding/input placement.
    scored = dict(evidence.scored_intervals_by_endpoint).get(loaded.endpoint_id)
    if scored is None:
        raise ValueError("registered item lacks endpoint scored intervals")
    return tokenized_registered_item(
        loaded.tokenizer,
        canonical_utf8=evidence.canonical_utf8,
        lens=lens,
        assistant_intervals=evidence.assistant_intervals,
        registered_scored_intervals=scored,
        device=loaded.input_device,
    )


def build_endpoint_lens_bank(
    *,
    endpoint_id: str,
    schema_family: str,
    model: object,
    manifest: CommonLensManifest,
    lens: Lens,
    weight_atom_ids: tuple[str, ...],
    activation_atom_ids: tuple[str, ...],
    item_builder: ItemBuilder,
    stream_effects: EffectStream | None = None,
    bulk_effects: BulkEffects | None = None,
    batch_effects: BatchEffects | None = None,
    item_batch_size: int = 1,
    cache_dir: Path | None = None,
) -> EndpointLensBank:
    """Reduce one endpoint/lens into exact float64 effect-bank sufficient statistics.

    Primitive effects remain float32, while every amount and item-profile
    reduction follows one registered binary64 tree.  The stream seam remains
    available only for focused callers; production passes bulk tensors.
    """

    if lens not in {"general", "instruction"}:
        raise ValueError("endpoint bank lens must be general or instruction")
    weight_ids = _ids(weight_atom_ids, "weight atom IDs")
    activation_ids = _ids(activation_atom_ids, "activation atom IDs")
    try:
        split = manifest.split_ids[lens]
        mass_ids = tuple(split["D_mass"])
        role_ids = tuple(split["D_role"])
    except KeyError as error:
        raise ValueError("registered manifest lacks E4 mass/role split") from error
    _ids(mass_ids, "mass item IDs")
    _ids(role_ids, "role item IDs")
    if set(mass_ids).intersection(role_ids):
        raise ValueError("registered mass and role item splits must be disjoint")
    if sum(value is not None for value in (stream_effects, bulk_effects, batch_effects)) != 1:
        raise ValueError("endpoint bank requires exactly one first-order effect producer")
    if isinstance(item_batch_size, bool) or item_batch_size < 1:
        raise ValueError("item batch size must be a positive integer")
    evidence_by_id = {evidence.stable_id: evidence for evidence in manifest.items}
    if not set((*mass_ids, *role_ids)).issubset(evidence_by_id):
        raise ValueError("registered E4 item is absent from manifest evidence")

    ids_by_level: dict[Level, tuple[str, ...]] = {
        "weight": weight_ids,
        "activation": activation_ids,
    }
    index_by_level = {
        level: {atom_id: index for index, atom_id in enumerate(atom_ids)}
        for level, atom_ids in ids_by_level.items()
    }
    mass_reducers = {
        level: _VectorPairwiseReducer(len(atom_ids)) for level, atom_ids in ids_by_level.items()
    }
    if cache_dir is not None:
        mass_done_exists = (cache_dir / "mass_completed.npy").is_file()
        role_done_exists = (cache_dir / "role_completed.npy").is_file()
        mass_value_files = tuple(
            cache_dir / f"mass_{level}_effects_f32.npy" for level in ids_by_level
        )
        role_value_files = tuple(
            cache_dir / f"role_{level}_effects_f32.npy" for level in ids_by_level
        ) + (cache_dir / "role_activation_representation_energy_f32.npy",)
        if mass_done_exists and not all(path.is_file() for path in mass_value_files):
            raise ValueError("temporary mass cache completion state lacks item values")
        if role_done_exists and not all(path.is_file() for path in role_value_files):
            raise ValueError("temporary role cache completion state lacks item values")
    mass_effects: dict[Level, NDArray[np.float32]] = {
        level: cast(
            NDArray[np.float32],
            _cache_array(
                cache_dir,
                f"mass_{level}_effects_f32",
                (len(mass_ids), len(atom_ids)),
                np.dtype("float32"),
            ),
        )
        for level, atom_ids in ids_by_level.items()
    }
    role_effects: dict[Level, NDArray[np.float32]] = {
        level: cast(
            NDArray[np.float32],
            _cache_array(
                cache_dir,
                f"role_{level}_effects_f32",
                (len(role_ids), len(atom_ids)),
                np.dtype("float32"),
            ),
        )
        for level, atom_ids in ids_by_level.items()
    }
    representation_effects = cast(
        NDArray[np.float32],
        _cache_array(
            cache_dir,
            "role_activation_representation_energy_f32",
            (len(role_ids), len(activation_ids)),
            np.dtype("float32"),
        ),
    )
    mass_done = cast(
        NDArray[np.uint8],
        _cache_array(cache_dir, "mass_completed", (len(mass_ids),), np.dtype("uint8")),
    )
    role_done = cast(
        NDArray[np.uint8],
        _cache_array(cache_dir, "role_completed", (len(role_ids),), np.dtype("uint8")),
    )

    def unpack_bulk(
        bulk: FirstOrderItemEffects,
    ) -> tuple[dict[Level, NDArray[np.float32]], NDArray[np.float32]]:
        if (
            bulk.weight_atom_ids != weight_ids
            or bulk.activation_atom_ids != activation_ids
            or bulk.weight_effects.dtype is not torch.float32
            or bulk.activation_effects.dtype is not torch.float32
            or bulk.activation_representation_energy.dtype is not torch.float32
        ):
            raise ValueError("bulk effects must cover the complete registered atom inventory")
        weight = bulk.weight_effects.detach().cpu().numpy().astype(np.float32, copy=False)
        activation = bulk.activation_effects.detach().cpu().numpy().astype(np.float32, copy=False)
        representation = (
            bulk.activation_representation_energy.detach()
            .cpu()
            .numpy()
            .astype(np.float32, copy=False)
        )
        if (
            weight.shape != (len(weight_ids),)
            or activation.shape != (len(activation_ids),)
            or representation.shape != (len(activation_ids),)
            or not np.all(np.isfinite(weight))
            or not np.all(np.isfinite(activation))
            or not np.all(np.isfinite(representation))
            or bool(np.any(representation < 0.0))
        ):
            raise ValueError("bulk effects must be finite registered float32 vectors")
        values: dict[Level, NDArray[np.float32]] = {
            "weight": weight,
            "activation": activation,
        }
        return values, representation

    def stream_item(
        stable_id: str,
    ) -> tuple[dict[Level, NDArray[np.float32]], NDArray[np.float32]]:
        evidence = evidence_by_id[stable_id]
        runtime_item = item_builder(evidence)
        if bulk_effects is not None:
            bulk = bulk_effects(model, runtime_item, schema_family=schema_family)
            return unpack_bulk(bulk)
        if batch_effects is not None:
            results = batch_effects(model, (runtime_item,), schema_family=schema_family)
            if len(results) != 1:
                raise ValueError("batch effects must return one result per registered item")
            return unpack_bulk(results[0])
        values: dict[Level, NDArray[np.float32]] = {
            level: np.zeros(len(atom_ids), dtype=np.float32)
            for level, atom_ids in ids_by_level.items()
        }
        seen = {
            level: np.zeros(len(atom_ids), dtype=np.bool_)
            for level, atom_ids in ids_by_level.items()
        }
        representation = np.zeros(len(activation_ids), dtype=np.float32)

        def emit(observation: EffectObservation) -> None:
            if observation.causal_level not in ids_by_level:
                raise ValueError("primitive stream has an unregistered causal level")
            level = observation.causal_level
            index = index_by_level[level].get(observation.atom_id)
            if index is None:
                raise ValueError("primitive stream emitted an unregistered atom")
            if seen[level][index]:
                raise ValueError("primitive stream emitted a registered atom more than once")
            seen[level][index] = True
            values[level][index] = np.float32(_scalar(observation, name="primitive scalar effect"))
            if level == "activation":
                representation[index] = np.float32(_representation_energy(observation))

        assert stream_effects is not None
        stream_effects(model, runtime_item, schema_family=schema_family, emit=emit)
        if any(not bool(np.all(seen[level])) for level in ids_by_level):
            raise ValueError("primitive stream must cover the complete registered atom inventory")
        return values, representation

    profile_started = time.monotonic()
    total_profile_items = len(mass_ids) + len(role_ids)

    def report_profile_progress(completed: int) -> None:
        elapsed = time.monotonic() - profile_started
        new_items = completed - initial_profile_items
        eta = (
            elapsed * (total_profile_items - completed) / new_items
            if new_items > 0 and completed < total_profile_items
            else None
        )
        emit_progress(
            f"profiles/{lens}",
            completed,
            total_profile_items,
            unit="items",
            phase_index=1 if lens == "general" else 2,
            phase_total=2,
            elapsed=elapsed,
            eta=eta,
        )

    initial_profile_items = int(np.count_nonzero(mass_done)) + int(np.count_nonzero(role_done))
    report_profile_progress(initial_profile_items)

    def fill_missing(
        item_ids: tuple[str, ...],
        done: NDArray[np.uint8],
        effect_arrays: dict[Level, NDArray[np.float32]],
        representation_array: NDArray[np.float32] | None,
        *,
        completed_offset: int,
    ) -> None:
        if batch_effects is None or item_batch_size == 1:
            for index, item_id in enumerate(item_ids):
                if int(done[index]) != 0:
                    continue
                values, representation = stream_item(item_id)
                for level in ids_by_level:
                    effect_arrays[level][index] = values[level]
                if representation_array is not None:
                    representation_array[index] = representation
                for array in effect_arrays.values():
                    if isinstance(array, np.memmap):
                        array.flush()
                if isinstance(representation_array, np.memmap):
                    representation_array.flush()
                done[index] = 1
                if isinstance(done, np.memmap):
                    done.flush()
                report_profile_progress(completed_offset + int(np.count_nonzero(done)))
            return

        if bool(np.all(done)):
            return
        runtime_rows = [
            (index, item_builder(evidence_by_id[item_id])) for index, item_id in enumerate(item_ids)
        ]
        pending = [row for row in runtime_rows if int(done[row[0]]) == 0]
        pending.sort(
            key=lambda row: (
                int(row[1].input_ids.shape[1]) if isinstance(row[1], LensItemTensors) else 0,
                row[0],
            )
        )
        pad_to_length = (
            max(int(row[1].input_ids.shape[1]) for row in runtime_rows)
            if runtime_rows and all(isinstance(row[1], LensItemTensors) for row in runtime_rows)
            else None
        )
        for start in range(0, len(pending), item_batch_size):
            chunk = pending[start : start + item_batch_size]
            arguments = tuple(runtime_item for _, runtime_item in chunk)
            results = (
                batch_effects(
                    model,
                    arguments,
                    schema_family=schema_family,
                    pad_to_length=pad_to_length,
                )
                if pad_to_length is not None
                else batch_effects(model, arguments, schema_family=schema_family)
            )
            if len(results) != len(chunk):
                raise ValueError("batch effects must return one result per registered item")
            for (index, _runtime_item), result in zip(chunk, results, strict=True):
                values, representation = unpack_bulk(result)
                for level in ids_by_level:
                    effect_arrays[level][index] = values[level]
                if representation_array is not None:
                    representation_array[index] = representation
            for array in effect_arrays.values():
                if isinstance(array, np.memmap):
                    array.flush()
            if isinstance(representation_array, np.memmap):
                representation_array.flush()
            for index, _runtime_item in chunk:
                done[index] = 1
            if isinstance(done, np.memmap):
                done.flush()
            report_profile_progress(completed_offset + int(np.count_nonzero(done)))

    fill_missing(mass_ids, mass_done, mass_effects, None, completed_offset=0)
    for index, _item_id in enumerate(mass_ids):
        for level in ids_by_level:
            mass_reducers[level].add(
                np.abs(np.asarray(mass_effects[level][index], dtype=np.float64))
            )
    fill_missing(
        role_ids,
        role_done,
        role_effects,
        representation_effects,
        completed_offset=len(mass_ids),
    )

    levels: dict[Level, EndpointLevelBank] = {}
    for level, atom_ids in ids_by_level.items():
        amounts = mass_reducers[level].finish() / np.float64(len(mass_ids))
        denominator = _scalar_tree_sum(amounts)
        masses = np.zeros_like(amounts) if denominator == 0.0 else amounts / denominator
        profiles, defined = _profiles_from_fp32_items(
            np.asarray(role_effects[level], dtype=np.float32), square=True
        )
        if level == "activation":
            representation_profiles, representation_defined = _profiles_from_fp32_items(
                np.asarray(representation_effects, dtype=np.float32), square=False
            )
        else:
            representation_profiles = None
            representation_defined = None
        levels[level] = EndpointLevelBank(
            atom_ids,
            _freeze_float64(amounts),
            _freeze_float64(masses),
            _freeze_float32(profiles),
            _freeze_bool(defined),
            None if representation_profiles is None else _freeze_float32(representation_profiles),
            None if representation_defined is None else _freeze_bool(representation_defined),
            "effect",
            "energy" if level == "activation" else None,
        )
    return EndpointLensBank(
        endpoint_id,
        lens,
        mass_ids,
        role_ids,
        levels["weight"],
        levels["activation"],
    )


def produce_endpoint_lens_bank(
    loaded: LoadedEndpoint,
    manifest: CommonLensManifest,
    *,
    lens: Lens,
    device: torch.device,
    cache_dir: Path | None = None,
) -> EndpointLensBank:
    """Real-HF wrapper around :func:`build_endpoint_lens_bank`."""

    weight_atoms = enumerate_native_weight_slices(loaded.model)
    activation_atoms = enumerate_native_activation_atoms(loaded.model)
    raw_batch_size = (
        os.environ.get("MC_ITEM_BATCH_SIZE", "1")
        if os.environ.get("MC_ITEM_BATCH_AUTHORIZED") == "1"
        else "1"
    )
    try:
        item_batch_size = int(raw_batch_size)
    except ValueError as error:
        raise ValueError("MC_ITEM_BATCH_SIZE must be a positive integer") from error
    if item_batch_size < 1:
        raise ValueError("MC_ITEM_BATCH_SIZE must be a positive integer")
    return build_endpoint_lens_bank(
        endpoint_id=loaded.endpoint_id,
        schema_family=loaded.schema_family,
        model=loaded.model,
        manifest=manifest,
        lens=lens,
        weight_atom_ids=tuple(atom.atom_id for atom in weight_atoms),
        activation_atom_ids=tuple(atom.atom_id for atom in activation_atoms),
        item_builder=lambda evidence: _build_item(loaded, evidence, lens, device),
        bulk_effects=first_order_item_effects if item_batch_size == 1 else None,
        batch_effects=first_order_item_effects_batch if item_batch_size > 1 else None,
        item_batch_size=item_batch_size,
        cache_dir=cache_dir,
    )


def _bank_path(cache_root: Path, endpoint_id: str, lens: Lens) -> Path:
    return cache_root / f"{endpoint_id.replace(':', '__')}__{lens}.npz"


def _validate_materialized_bank(
    bank: EndpointLensBank,
    manifest: CommonLensManifest,
    *,
    endpoint_id: str,
    lens: Lens,
) -> None:
    if bank.endpoint_id != endpoint_id or bank.lens != lens:
        raise ValueError("endpoint bank identity does not match its canonical location")
    if endpoint_id not in {endpoint.endpoint_id for endpoint in manifest.endpoints}:
        raise ValueError("endpoint bank references an endpoint outside the frozen common manifest")
    split = manifest.split_ids.get(lens)
    if split is None:
        raise ValueError("frozen common manifest lacks the requested lens")
    if bank.mass_item_ids != tuple(split["D_mass"]) or bank.role_item_ids != tuple(split["D_role"]):
        raise ValueError("endpoint bank item order does not match the frozen common manifest")


def materialize_endpoint_lens_bank(
    loaded: LoadedEndpoint,
    manifest: CommonLensManifest,
    *,
    lens: Lens,
    cache_root: Path,
) -> EndpointLensBank:
    """Load or create one endpoint/lens first-order bank."""

    path = _bank_path(cache_root, loaded.endpoint_id, lens)
    if path.is_file():
        try:
            bank = load_endpoint_lens_bank(path)
            _validate_materialized_bank(
                bank,
                manifest,
                endpoint_id=loaded.endpoint_id,
                lens=lens,
            )
            return bank
        except ValueError:
            pass
    raw_cache = path.parent / f"{path.stem}.chunks"
    bank = produce_endpoint_lens_bank(
        loaded,
        manifest,
        lens=lens,
        device=loaded.input_device,
        cache_dir=raw_cache,
    )
    _validate_materialized_bank(
        bank,
        manifest,
        endpoint_id=loaded.endpoint_id,
        lens=lens,
    )
    save_endpoint_lens_bank(path, bank)
    persisted = load_endpoint_lens_bank(path)
    _validate_materialized_bank(
        persisted,
        manifest,
        endpoint_id=loaded.endpoint_id,
        lens=lens,
    )
    return persisted


def prewarm_endpoint_lens_banks(root: Path, endpoint_id: str) -> int:
    """Materialize both registered lens banks for one endpoint on its visible GPU."""

    config_path = root / "configs" / "experiment.yaml"
    cache_root = root / ".cache" / "e4" / "profiles"
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        manifest = validate_common_manifest(
            Path(config["datasets"]["final_common_manifest"]["path"]), config_path
        )
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        yaml.YAMLError,
        InputMaterializationError,
    ) as error:
        print(getattr(error, "status", "BLOCKED_E3_COMMON_MANIFEST"))
        return 2
    try:
        for lens in ("general", "instruction"):
            _validate_materialized_bank(
                load_endpoint_lens_bank(_bank_path(cache_root, endpoint_id, cast(Lens, lens))),
                manifest,
                endpoint_id=endpoint_id,
                lens=cast(Lens, lens),
            )
    except ValueError:
        pass
    else:
        print(f"ENDPOINT_BANKS_READY: {endpoint_id}")
        return 0
    loaded: LoadedEndpoint | None = None
    try:
        loaded = load_frozen_hf_endpoint(config_path, endpoint_id, device=torch.device("cuda:0"))
        item_batch_size = (
            int(os.environ.get("MC_ITEM_BATCH_SIZE", "1"))
            if os.environ.get("MC_ITEM_BATCH_AUTHORIZED") == "1"
            else 1
        )
        if item_batch_size > 1:
            evidence_by_id = {item.stable_id: item for item in manifest.items}
            try:
                for lens in ("general", "instruction"):
                    for split in ("D_mass", "D_role"):
                        split_items = tuple(
                            _build_item(
                                loaded,
                                evidence_by_id[item_id],
                                cast(Lens, lens),
                                loaded.input_device,
                            )
                            for item_id in manifest.split_ids[lens][split]
                        )
                        ordered = tuple(
                            item
                            for _index, item in sorted(
                                enumerate(split_items),
                                key=lambda row: (
                                    int(row[1].input_ids.shape[1])
                                    if isinstance(row[1], LensItemTensors)
                                    else 0,
                                    row[0],
                                ),
                            )
                        )
                        maximum = (
                            max(int(item.input_ids.shape[1]) for item in split_items)
                            if split_items
                            and all(isinstance(item, LensItemTensors) for item in split_items)
                            else None
                        )
                        cardinalities = {min(item_batch_size, len(ordered))}
                        remainder = len(ordered) % item_batch_size
                        if remainder > 1:
                            cardinalities.add(remainder)
                        for cardinality in sorted(cardinalities):
                            parity_arguments = {
                                "schema_family": loaded.schema_family,
                                **({"pad_to_length": maximum} if maximum is not None else {}),
                            }
                            require_exact_item_batch_parity(
                                loaded.model,
                                ordered[:cardinality],
                                **parity_arguments,
                            )
            except RuntimeError as error:
                if not str(error).startswith("BLOCKED_ITEM_BATCH_PARITY"):
                    raise
                print(f"ITEM_BATCH_PARITY_DIAGNOSTIC: {error}")
                os.environ["MC_ITEM_BATCH_SIZE"] = "1"
                os.environ["MC_ITEM_BATCH_AUTHORIZED"] = "0"
                print(f"ITEM_BATCH_DISABLED_PARITY: {endpoint_id}")
        for lens in ("general", "instruction"):
            materialize_endpoint_lens_bank(
                loaded,
                manifest,
                lens=cast(Lens, lens),
                cache_root=cache_root,
            )
    except RuntimeError as error:
        message = str(error)
        print(message if message.startswith("BLOCKED_") else f"ENDPOINT_PREWARM_FAILED: {error}")
        return 2 if message.startswith("BLOCKED_") else 1
    except (TypeError, ValueError) as error:
        print(f"ENDPOINT_PREWARM_FAILED: {error}")
        return 1
    finally:
        del loaded
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"ENDPOINT_BANKS_READY: {endpoint_id}")
    return 0


def _array_text(values: object, name: str) -> tuple[str, ...]:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"persisted {name} must be one-dimensional")
    return _ids(tuple(str(value) for value in array.tolist()), name)


def _load_level(
    archive: np.lib.npyio.NpzFile, prefix: str, item_count: int, metadata_path: Path
) -> EndpointLevelBank:
    atom_ids = _array_text(archive[f"{prefix}_atom_ids"], f"{prefix} atom IDs")
    count = len(atom_ids)
    amounts = np.asarray(archive[f"{prefix}_amounts"], dtype=np.float64)
    masses = np.asarray(archive[f"{prefix}_masses"], dtype=np.float64)
    profiles = np.load(
        metadata_path.with_name(f"{metadata_path.stem}.{prefix}_item_values_f32.npy"),
        mmap_mode="r",
        allow_pickle=False,
    )
    defined = np.asarray(archive[f"{prefix}_role_defined"])
    profile_kind = str(np.asarray(archive[f"{prefix}_profile_kind"]).item())
    if (
        amounts.shape != (count,)
        or masses.shape != (count,)
        or profiles.shape != (count, item_count)
        or profiles.dtype != np.float32
        or defined.dtype != np.bool_
        or defined.shape != (count,)
        or profile_kind not in {"normalized", "effect", "energy"}
    ):
        raise ValueError("persisted endpoint level bank has inconsistent shape")
    representation_profiles: NDArray[np.float32] | None = None
    representation_defined: NDArray[np.bool_] | None = None
    representation_profile_kind: Literal["normalized", "energy"] | None = None
    if prefix == "activation":
        representation_profiles = np.load(
            metadata_path.with_name(
                f"{metadata_path.stem}.activation_representation_item_values_f32.npy"
            ),
            mmap_mode="r",
            allow_pickle=False,
        )
        representation_defined = np.asarray(archive["activation_representation_defined"])
        representation_profile_kind_value = str(
            np.asarray(archive["activation_representation_profile_kind"]).item()
        )
        if (
            representation_profiles.shape != (count, item_count)
            or representation_profiles.dtype != np.float32
            or representation_defined.dtype != np.bool_
            or representation_defined.shape != (count,)
            or representation_profile_kind_value not in {"normalized", "energy"}
        ):
            raise ValueError("persisted activation representation bank has inconsistent shape")
        representation_profile_kind = cast(
            Literal["normalized", "energy"], representation_profile_kind_value
        )
    return EndpointLevelBank(
        atom_ids,
        _freeze_float64(amounts),
        _freeze_float64(masses),
        _freeze_float32(np.asarray(profiles, dtype=np.float32)),
        _freeze_bool(defined),
        None
        if representation_profiles is None
        else _freeze_float32(np.asarray(representation_profiles, dtype=np.float32)),
        None if representation_defined is None else _freeze_bool(representation_defined),
        cast(Literal["normalized", "effect", "energy"], profile_kind),
        representation_profile_kind,
    )


def save_endpoint_lens_bank(path: Path, bank: EndpointLensBank) -> None:
    """Persist small FP64 summaries plus deletable FP32 item-value cache sidecars."""

    representation_profiles = bank.activation.representation_profiles
    representation_defined = bank.activation.representation_defined
    if representation_profiles is None or representation_defined is None:
        raise ValueError("activation endpoint bank lacks its required representation profile")
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix, values in (
        ("weight_item_values_f32", bank.weight.profiles),
        ("activation_item_values_f32", bank.activation.profiles),
        ("activation_representation_item_values_f32", representation_profiles),
    ):
        output = path.with_name(f"{path.stem}.{suffix}.npy")
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
        )
        try:
            with os.fdopen(descriptor, "wb") as handle:
                np.save(handle, np.asarray(values, dtype=np.float32), allow_pickle=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, output)
        except BaseException:
            Path(temporary_name).unlink(missing_ok=True)
            raise
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.savez(
                handle,
                endpoint_id=np.asarray(bank.endpoint_id),
                lens=np.asarray(bank.lens),
                mass_item_ids=np.asarray(bank.mass_item_ids),
                role_item_ids=np.asarray(bank.role_item_ids),
                weight_atom_ids=np.asarray(bank.weight.atom_ids),
                weight_amounts=bank.weight.amounts,
                weight_masses=bank.weight.masses,
                weight_role_defined=bank.weight.role_defined,
                weight_profile_kind=np.asarray(bank.weight.profile_kind),
                activation_atom_ids=np.asarray(bank.activation.atom_ids),
                activation_amounts=bank.activation.amounts,
                activation_masses=bank.activation.masses,
                activation_role_defined=bank.activation.role_defined,
                activation_profile_kind=np.asarray(bank.activation.profile_kind),
                activation_representation_defined=representation_defined,
                activation_representation_profile_kind=np.asarray(
                    bank.activation.representation_profile_kind or "normalized"
                ),
            )
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def load_endpoint_lens_bank(path: Path) -> EndpointLensBank:
    """Load one persisted bank and validate its scientific array alignment."""

    try:
        with np.load(path, allow_pickle=False) as archive:
            endpoint = np.asarray(archive["endpoint_id"])
            lens = np.asarray(archive["lens"])
            loaded_lens = str(lens.item()) if lens.shape == () else ""
            if (
                endpoint.shape != ()
                or lens.shape != ()
                or loaded_lens not in {"general", "instruction"}
            ):
                raise ValueError("persisted endpoint bank identity is invalid")
            mass_ids = _array_text(archive["mass_item_ids"], "mass item IDs")
            role_ids = _array_text(archive["role_item_ids"], "role item IDs")
            if set(mass_ids).intersection(role_ids):
                raise ValueError("persisted endpoint bank has overlapping mass/role items")
            weight = _load_level(archive, "weight", len(role_ids), path)
            activation = _load_level(archive, "activation", len(role_ids), path)
    except (KeyError, OSError) as error:
        raise ValueError("persisted endpoint bank is unreadable") from error
    return EndpointLensBank(
        str(endpoint.item()),
        cast(Lens, loaded_lens),
        mass_ids,
        role_ids,
        weight,
        activation,
    )


