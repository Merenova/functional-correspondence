#!/usr/bin/env python3
"""Run one weight-group singleton case (exact joint removal of 16-slice weight groups).

It consumes exactly one selected certified coupling row and
implements the fractional amount intervention: source and
functional target use that row's amount; both controls greedily fill the same
amount under the coarse target capacities.  Each target arm is one exact joint
intervention.  No barycenter, path integration, or singleton-effect summation
is present in this entry point.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))

from functional_correspondence.joint_effect_runtime import (
    E5W_SCALAR_PARITY_RULE_V3,
    exact_joint_scalar_effects_batch,
    require_exact_joint_item_batch_parity_e5w_scalar_v3,
)
from functional_correspondence.model_effect_runtime import natural_scalar_objectives_batch
from experiments.sec5_prediction.index_weight_groups import (
    _group_index,
)


def _configured_e5w_item_batch_size() -> int:
    """Return the mechanical item batch size (production: 32)."""

    raw = os.environ.get("MC_E5W_ITEM_BATCH_SIZE", "32")
    try:
        value = int(raw)
    except ValueError as error:
        raise RuntimeError("INVALID_E5W_ITEM_BATCH_SIZE") from error
    if value < 2:
        raise RuntimeError("INVALID_E5W_ITEM_BATCH_SIZE")
    return value


E5W_ITEM_BATCH_SIZE = _configured_e5w_item_batch_size()


class CurrentScopeE5WError(RuntimeError):
    """The selected fractional weight-group run is not admissible."""


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _partition_path(root: Path, edge_id: str, lens: str) -> Path:
    return root / "results/method/weight_groups/partitions" / f"{edge_id}__{lens}" / "contiguous_k16.npz"


def _validated_bank(path: Path, *, expected_groups: int) -> np.ndarray:
    """Load the coarse effect bank and check it against the partition's group axis."""

    try:
        bank = np.load(path, mmap_mode="r", allow_pickle=False)
        if bank.ndim != 2 or bank.shape[0] != expected_groups:
            raise ValueError
    except (OSError, ValueError, TypeError) as error:
        raise CurrentScopeE5WError("INVALID_SELECTED_COARSE_BANK") from error
    return np.asarray(bank.T, dtype=np.float64)


def _group_doses_to_native(group_doses: Sequence[tuple[str, float]], atoms: Sequence[object], members: np.ndarray) -> tuple[tuple[str, float], ...]:
    result: list[tuple[str, float]] = []
    for group_id, dose in group_doses:
        try:
            index = _group_index(group_id)
            group_members = members[index]
        except (IndexError, ValueError) as error:
            raise CurrentScopeE5WError("INVALID_COARSE_GROUP_DOSE") from error
        for member in group_members.tolist():
            atom = atoms[member]
            result.append((str(atom.atom_id), float(dose)))
    if not result or len({atom_id for atom_id, _ in result}) != len(result):
        raise CurrentScopeE5WError("INVALID_COARSE_GROUP_DOSE")
    return tuple(result)


def _native_support(
    atoms: Sequence[object], doses: Sequence[tuple[str, float]]
) -> tuple[tuple[object, ...], Mapping[str, float]]:
    by_id = {str(atom.atom_id): atom for atom in atoms}
    try:
        selected = tuple(by_id[atom_id] for atom_id, _ in doses)
    except KeyError as error:
        raise CurrentScopeE5WError("COARSE_NATIVE_SUPPORT_DOES_NOT_RESOLVE") from error
    strengths = {atom_id: float(dose) for atom_id, dose in doses}
    if (
        not selected
        or len(selected) != len(strengths)
        or any(not 0.0 <= dose <= 1.0 for dose in strengths.values())
    ):
        raise CurrentScopeE5WError("INVALID_COARSE_NATIVE_SUPPORT")
    return selected, strengths


def _registered_item_chunks(item_ids: Sequence[str]) -> tuple[tuple[str, ...], ...]:
    """Freeze contiguous registered-order chunks for the configured batch size."""

    if not item_ids or len(set(item_ids)) != len(item_ids):
        raise CurrentScopeE5WError("INVALID_E5W_ITEM_BATCH_AXIS")
    return tuple(
        tuple(item_ids[start : start + E5W_ITEM_BATCH_SIZE])
        for start in range(0, len(item_ids), E5W_ITEM_BATCH_SIZE)
    )


def _batch_witness_path(output: Path, *, endpoint: str, role: str) -> Path:
    safe = role.replace("/", "_").replace(":", "_")
    # A distinct path from older parity witnesses: an older BLOCKED_PARITY file
    # must neither be altered nor accepted as proof for the scalar
    # numerical-equivalence envelope used here.
    return output.with_name(
        f"{output.stem}.{endpoint}.{safe}.batch{E5W_ITEM_BATCH_SIZE}."
        "e5w_scalar_parity_v3.json"
    )


def _batch_runtime_witness_path(output: Path, *, endpoint: str, role: str) -> Path:
    """Keep a later runtime OOM distinct from a passed parity witness."""

    parity_path = _batch_witness_path(output, endpoint=endpoint, role=role)
    return parity_path.with_suffix(".runtime.json")


def _write_or_validate_batch_witness(path: Path, document: dict[str, object]) -> None:
    """Record a batch parity outcome for its exact support and doses."""

    encoded = _canonical(document) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise CurrentScopeE5WError("E5W_ITEM_BATCH_WITNESS_CONFLICT")
        return
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".json", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as error:
            if path.read_text(encoding="utf-8") != encoded:
                raise CurrentScopeE5WError("E5W_ITEM_BATCH_WITNESS_CONFLICT") from error
    finally:
        temporary.unlink(missing_ok=True)


def _witness_identity(identity: Mapping[str, object]) -> dict[str, object]:
    """Use the stable JSON representation for dose rows in parity witnesses."""

    normalized = dict(sorted(identity.items()))
    strengths = normalized.get("strengths")
    if isinstance(strengths, (list, tuple)):
        normalized["strengths"] = [list(row) for row in strengths]
    return normalized


def _raise_if_batch_runtime_blocked(
    *,
    output: Path,
    endpoint: str,
    role: str,
    identity: Mapping[str, object],
    item_ids: Sequence[str],
) -> None:
    """Preserve a configured-B OOM as a typed resume blocker, never a retry hint."""

    path = _batch_runtime_witness_path(output, endpoint=endpoint, role=role)
    if not path.exists():
        return
    expected = {
        "schema": "l1-tv-e5w-scalar-item-batch-parity/v3",
        "parity_rule": E5W_SCALAR_PARITY_RULE_V3,
        "endpoint": endpoint,
        "role": role,
        "batch_size": E5W_ITEM_BATCH_SIZE,
        "identity": _witness_identity(identity),
        "fixture_item_ids": list(item_ids[:E5W_ITEM_BATCH_SIZE]),
        "registered_item_chunks": [list(chunk) for chunk in _registered_item_chunks(item_ids)],
    }
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
        if {key: existing.get(key) for key in expected} != expected:
            raise ValueError
        state = existing.get("state")
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise CurrentScopeE5WError("E5W_ITEM_BATCH_WITNESS_CONFLICT") from error
    if state == "BLOCKED_OOM":
        raise CurrentScopeE5WError("BLOCKED_E5W_FRACTIONAL_ITEM_BATCH_OOM")
    raise CurrentScopeE5WError("E5W_ITEM_BATCH_WITNESS_CONFLICT")


def _require_fractional_batch_parity(
    *,
    output: Path,
    endpoint: str,
    role: str,
    identity: Mapping[str, object],
    model: torch.nn.Module,
    schema_family: object,
    item_ids: Sequence[str],
    items: Mapping[str, object],
    atoms: Sequence[object],
    strengths: Mapping[str, float],
) -> None:
    """Fail closed on a fixed-B fractional singleton-versus-batch mismatch."""

    if len(item_ids) < 2:
        raise CurrentScopeE5WError("E5W_ITEM_BATCH_REQUIRES_TWO_REGISTERED_ITEMS")
    witness_path = _batch_witness_path(output, endpoint=endpoint, role=role)
    expected = {
        "schema": "l1-tv-e5w-scalar-item-batch-parity/v3",
        "parity_rule": E5W_SCALAR_PARITY_RULE_V3,
        "endpoint": endpoint,
        "role": role,
        "batch_size": E5W_ITEM_BATCH_SIZE,
        "identity": _witness_identity(identity),
        "fixture_item_ids": list(item_ids[:E5W_ITEM_BATCH_SIZE]),
        "registered_item_chunks": [list(chunk) for chunk in _registered_item_chunks(item_ids)],
    }
    _raise_if_batch_runtime_blocked(
        output=output,
        endpoint=endpoint,
        role=role,
        identity=identity,
        item_ids=item_ids,
    )
    if witness_path.exists():
        try:
            existing = json.loads(witness_path.read_text(encoding="utf-8"))
            if {key: existing.get(key) for key in expected} != expected:
                raise ValueError
            state = existing.get("state")
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise CurrentScopeE5WError("E5W_ITEM_BATCH_WITNESS_CONFLICT") from error
        if state == "PASS":
            return
        if state == "BLOCKED_PARITY":
            raise CurrentScopeE5WError("BLOCKED_E5W_FRACTIONAL_ITEM_BATCH_PARITY")
        if state == "BLOCKED_OOM":
            raise CurrentScopeE5WError("BLOCKED_E5W_FRACTIONAL_ITEM_BATCH_OOM")
        raise CurrentScopeE5WError("E5W_ITEM_BATCH_WITNESS_CONFLICT")
    try:
        for chunk in _registered_item_chunks(item_ids):
            if len(chunk) < 2:
                continue
            require_exact_joint_item_batch_parity_e5w_scalar_v3(
                model,
                tuple(items[item_id] for item_id in chunk),  # type: ignore[arg-type]
                schema_family=schema_family,  # type: ignore[arg-type]
                atoms=atoms,  # type: ignore[arg-type]
                strengths=strengths,
            )
    except torch.cuda.OutOfMemoryError as error:
        _write_or_validate_batch_witness(
            witness_path, {**expected, "state": "BLOCKED_OOM", "error": type(error).__name__}
        )
        raise CurrentScopeE5WError("BLOCKED_E5W_FRACTIONAL_ITEM_BATCH_OOM") from error
    except RuntimeError as error:
        _write_or_validate_batch_witness(
            witness_path, {**expected, "state": "BLOCKED_PARITY", "error": str(error)}
        )
        raise CurrentScopeE5WError("BLOCKED_E5W_FRACTIONAL_ITEM_BATCH_PARITY") from error
    _write_or_validate_batch_witness(witness_path, {**expected, "state": "PASS"})


def _natural_cache(
    model: torch.nn.Module, *, item_ids: Sequence[str], items: Mapping[str, object]
) -> dict[str, torch.Tensor]:
    """Compute one fixed-B natural objective cache for a resident endpoint."""

    result: dict[str, torch.Tensor] = {}
    try:
        for chunk in _registered_item_chunks(item_ids):
            values = natural_scalar_objectives_batch(model, tuple(items[item_id] for item_id in chunk))  # type: ignore[arg-type]
            result.update(zip(chunk, values, strict=True))
    except torch.cuda.OutOfMemoryError as error:
        raise CurrentScopeE5WError("BLOCKED_E5W_ITEM_BATCH_NATURAL_OOM") from error
    if tuple(result) != tuple(item_ids):
        raise CurrentScopeE5WError("INVALID_E5W_ITEM_BATCH_NATURAL_CACHE")
    return result


def _exact_effect_vector(
    model: torch.nn.Module,
    *,
    schema_family: object,
    item_ids: Sequence[str],
    items: Mapping[str, object],
    atoms: Sequence[object],
    doses: Sequence[tuple[str, float]],
    natural: Mapping[str, torch.Tensor] | None = None,
    batch_output: Path | None = None,
    batch_endpoint: str | None = None,
    batch_role: str | None = None,
    batch_identity: Mapping[str, object] | None = None,
) -> np.ndarray:
    """Run exactly one simultaneous intervention per registered item.

    Fixed contiguous configured-size batches reuse an endpoint's
    natural-objective cache.  The batch path is available only after the
    singleton-versus-batch parity check passes for this support and dose.
    """

    support, strengths = _native_support(atoms, doses)
    values = np.empty(len(item_ids), dtype=np.float32)
    if natural is not None:
        if (
            batch_output is None
            or batch_endpoint is None
            or batch_role is None
            or batch_identity is None
            or tuple(natural) != tuple(item_ids)
        ):
            raise CurrentScopeE5WError("INVALID_E5W_ITEM_BATCH_ARGUMENTS")
        _require_fractional_batch_parity(
            output=batch_output,
            endpoint=batch_endpoint,
            role=batch_role,
            identity=batch_identity,
            model=model,
            schema_family=schema_family,
            item_ids=item_ids,
            items=items,
            atoms=support,
            strengths=strengths,
        )
        try:
            for start, chunk in enumerate(_registered_item_chunks(item_ids)):
                results = exact_joint_scalar_effects_batch(
                    model,
                    tuple(items[item_id] for item_id in chunk),  # type: ignore[arg-type]
                    schema_family=schema_family,  # type: ignore[arg-type]
                    atoms=support,  # type: ignore[arg-type]
                    natural=tuple(natural[item_id] for item_id in chunk),
                    strengths=strengths,
                )
                offset = start * E5W_ITEM_BATCH_SIZE
                values[offset : offset + len(chunk)] = np.asarray(
                    [float(result.effect.cpu()) for result in results], dtype=np.float32
                )
        except torch.cuda.OutOfMemoryError as error:
            witness_path = _batch_runtime_witness_path(
                batch_output, endpoint=batch_endpoint, role=batch_role
            )
            _write_or_validate_batch_witness(
                witness_path,
                {
                    "schema": "l1-tv-e5w-scalar-item-batch-parity/v3",
                    "parity_rule": E5W_SCALAR_PARITY_RULE_V3,
                    "endpoint": batch_endpoint,
                    "role": batch_role,
                    "batch_size": E5W_ITEM_BATCH_SIZE,
                    "identity": _witness_identity(batch_identity),
                    "fixture_item_ids": list(item_ids[:E5W_ITEM_BATCH_SIZE]),
                    "registered_item_chunks": [
                        list(chunk) for chunk in _registered_item_chunks(item_ids)
                    ],
                    "state": "BLOCKED_OOM",
                    "error": type(error).__name__,
                },
            )
            raise CurrentScopeE5WError("BLOCKED_E5W_FRACTIONAL_ITEM_BATCH_OOM") from error
        return values
    for index, item_id in enumerate(item_ids):
        batch = (items[item_id],)
        natural = natural_scalar_objectives_batch(model, batch)
        result = exact_joint_scalar_effects_batch(
            model,
            batch,
            schema_family=schema_family,  # type: ignore[arg-type]
            atoms=support,  # type: ignore[arg-type]
            natural=natural,
            strengths=strengths,
        )
        values[index] = float(result[0].effect.cpu())
    return values
