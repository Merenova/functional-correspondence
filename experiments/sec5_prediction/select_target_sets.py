#!/usr/bin/env python3
# ruff: noqa: E402, E501
"""Section 5.2 target sets (identity calibration and same-rung distributed support): input
preflight and selection.

Subcommands
-----------
``cell``   one cell (edge x lens x level): preflight inputs, pick kappa_c* by the
           selected-kappa rule, select identity/split cases from the selected-rung
           coupling, compute the level-native selector (WeightDiff: native weight-slice
           cosine; ActDiff: centered linear CKA on D_func), materialize every arm
           prescription, and write a write-once per-cell selection file.
``seal``   check all eight per-cell files, fix the qualitative exemplars, and write
           ``<out>/selection.json``.

No D_E5 outcome is opened here.  Only the D_E5 item *IDs* are read.  Selections, rankings and
outcomes of the earlier weight-group design are not read; only its code paths are reused.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from functional_correspondence import target_sets as sel
from functional_correspondence.atoms.native import NativeActivationAtom, _layers, _linear

OUT = Path("results/sec5_prediction/target_sets_first_design")
# Profiles: v1 = first design (superseded, kept); r12 = the paper's design (stratified identity
# cases, identity arm in the distributed-support cases) at the primary q = .5 anchor;
# r12_q025/r12_q075 = sensitivity anchors (accepted rung with T closest to .25 / .75).
PROFILES = {
    "v1": {"out": "results/sec5_prediction/target_sets_first_design", "design": "v1", "q": 0.5, "tag": "v1", "role": "PRIMARY_SUPERSEDED_BY_R12"},
    "r12": {"out": "results/sec5_prediction/target_sets", "design": "r12", "q": 0.5, "tag": "v2_r12", "role": "PRIMARY"},
    "r12_q025": {"out": "results/sec5_prediction/target_sets/sensitivity_q025", "design": "r12", "q": 0.25, "tag": "v2_r12_sensitivity_q025", "role": "SENSITIVITY"},
    "r12_q075": {"out": "results/sec5_prediction/target_sets/sensitivity_q075", "design": "r12", "q": 0.75, "tag": "v2_r12_sensitivity_q075", "role": "SENSITIVITY"},
}
PROFILE = PROFILES["v1"]


def set_profile(name: str) -> None:
    global OUT, PROFILE
    PROFILE = PROFILES[name]
    OUT = Path(PROFILE["out"])
RECONCILIATION = Path("results/method/coupling_paths.json")
CONFIG = Path("configs/experiment.yaml")
ITEMS = Path("inputs/exact_removal_items.json")
GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
EDGES = ("E4_OLMO_7B_BASE_TO_SFT", "E4_TULU_8B_BASE_TO_SFT")
LENSES = ("general", "instruction")
LEVELS = ("weight", "activation")
MODEL_DTYPE = "float32"
FEATURE_BATCH = 32


def all_cells() -> tuple[tuple[str, str, str], ...]:
    return tuple((e, l, v) for e in EDGES for l in LENSES for v in LEVELS)


def label(edge_id: str, lens: str, level: str) -> str:
    return f"{'OLMo' if 'OLMO' in edge_id else 'Tulu'}_{lens}_{level}"


def cell_key(edge_id: str, lens: str, level: str) -> str:
    return f"{edge_id}/{lens}/{level}"


def write_immutable_json(path: Path, value: object) -> None:
    encoded = json.dumps(value, sort_keys=True, indent=1, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != encoded:
            raise RuntimeError(f"E5IS_IMMUTABLE_CONFLICT:{path}")
        return
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def write_immutable_npz(path: Path, **arrays: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise RuntimeError(f"E5IS_IMMUTABLE_CONFLICT:{path}")
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


# --------------------------------------------------------------------------- input preflight


def reconciliation_rungs(root: Path, edge_id: str, lens: str, level: str) -> dict[float, dict]:
    """The 9 rungs of one setting in results/method/coupling_paths.json (experiments/method/
    index_coupling_paths.py): the certified coupling of each rung, or, where the rung did not
    certify within the solver policy, its kept uncertified coupling.  All 9 must have one."""
    document = json.loads((root / RECONCILIATION).read_text())
    name = f"{edge_id}__{lens}" if level == "weight" else f"{'OLMo' if 'OLMO' in edge_id else 'Tulu'}_{lens}_activation"
    rows = [
        r
        for r in document["rungs"]
        if r["level"] == level
        and r["cell"] == name
        and (level != "weight" or r.get("atomization") == "contiguous_k16")
    ]
    by_kappa = {float(r["kappa"]): r for r in rows}
    if tuple(sorted(by_kappa)) != GRID or len(rows) != 9 or any(r.get("coupling") is None for r in rows):
        raise RuntimeError("UNAVAILABLE_NO_PARTIAL_SELECTION")
    return by_kappa


def coupling_path(row: dict) -> Path:
    return Path(row["coupling"])


def load_coupling(root: Path, relative: Path, shape: tuple[int, int]) -> sel.CouplingRows:
    path = root / relative
    if not path.is_file():
        raise RuntimeError(f"MISSING_PARENT_ARTIFACT:{relative}")
    with np.load(path, allow_pickle=False) as archive:
        if "shape" in archive.files:
            stored = tuple(int(x) for x in archive["shape"].tolist())
            if stored != shape:
                raise RuntimeError("INVALID_INPUT:COUPLING_SHAPE")
        return sel.CouplingRows.from_coo(
            shape,
            np.asarray(archive["rows"], dtype=np.int64),
            np.asarray(archive["columns"], dtype=np.int64),
            np.asarray(archive["values"], dtype=np.float64),
        )


def load_activation_endpoints(root: Path, edge_id: str, lens: str) -> dict[str, object]:
    (src_ids, src_mass, src_role), (tgt_ids, tgt_mass, tgt_role) = _reopen_registered_e4_cell(
        root, edge_id=edge_id, lens=lens
    )
    return {
        "source_ids": tuple(src_ids),
        "target_ids": tuple(tgt_ids),
        "source_mass": np.asarray(src_mass, dtype=np.float64),
        "target_mass": np.asarray(tgt_mass, dtype=np.float64),
        "source_role": np.asarray(src_role, dtype=bool),
        "target_role": np.asarray(tgt_role, dtype=bool),
        "parents": {
            "amount_role_rule": "signed_factors_and_mass(registered D_func activation effects, atom x 768)",
        },
    }


def _partition_path(root: Path, edge_id: str, lens: str) -> Path:
    return (
        root
        / "results/method/weight_groups/partitions"
        / f"{edge_id}__{lens}"
        / "contiguous_k16.npz"
    )


def _bank_path(root: Path, edge_id: str, lens: str, endpoint: str) -> Path:
    return (
        root
        / "results/method/weight_groups/effect_banks"
        / f"{edge_id}__{lens}"
        / endpoint
        / "weight_effects_atom_by_item_coarse16_contiguous_f32.npy"
    )


def load_weight_endpoints(root: Path, edge_id: str, lens: str) -> dict[str, object]:
    from functional_correspondence.geometry.l1_tv.coarse16_partition import load_partition
    from functional_correspondence.geometry.l1_tv.coarse16_certified_runner import (
        coarse16_signed_factors_and_mass,
    )
    from experiments.sec5_prediction import remove_groups_jointly as current
    from experiments.sec5_prediction.index_weight_groups import _coarse_ids

    partition_path = _partition_path(root, edge_id, lens)
    partition = load_partition(
        partition_path,
        expected_kind="contiguous",
        expected_reference_endpoint_id=None,
        expected_fine_atom_count=1_581_056 if "OLMO" in edge_id else 1_703_936,
    )
    ids = _coarse_ids(partition.group_count)
    base = current._validated_bank(
        _bank_path(root, edge_id, lens, "base"),
        expected_groups=partition.group_count,
    )
    sft = current._validated_bank(
        _bank_path(root, edge_id, lens, "sft"),
        expected_groups=partition.group_count,
    )
    src_f, src_mass = coarse16_signed_factors_and_mass(base)
    tgt_f, tgt_mass = coarse16_signed_factors_and_mass(sft)
    return {
        "source_ids": ids,
        "target_ids": ids,
        "source_mass": np.asarray(src_mass, dtype=np.float64),
        "target_mass": np.asarray(tgt_mass, dtype=np.float64),
        "source_role": np.asarray(src_f.defined, dtype=bool),
        "target_role": np.asarray(tgt_f.defined, dtype=bool),
        "partition": partition,
        "parents": {
            "partition": {"path": str(partition_path.relative_to(root))},
            "source_bank": {"path": str(_bank_path(root, edge_id, lens, "base").relative_to(root))},
            "target_bank": {"path": str(_bank_path(root, edge_id, lens, "sft").relative_to(root))},
            "amount_role_rule": "coarse16_signed_factors_and_mass(contiguous_k16 bank)",
        },
    }


def validate_selected_certificate(root: Path, coupling_rel: Path, kappa: float) -> dict:
    from functional_correspondence.correspondence.pinned_coupling import certificate_path

    sidecar = certificate_path(root / coupling_rel)
    if not sidecar.is_file():
        raise RuntimeError("MISSING_PARENT_ARTIFACT:SELECTED_COUPLING_CERTIFICATE")
    record = json.loads(sidecar.read_text())
    cert = record["certificate"]
    if (
        cert.get("status") != "ACCEPTED"
        or cert.get("accepted") is not True
        or float(record["kappa"]) != kappa
    ):
        raise RuntimeError("INVALID_INPUT:SELECTED_COUPLING_NOT_ACCEPTED")
    return {"path": str(sidecar.relative_to(root)), "status": cert.get("status")}


def item_axis(root: Path, lens: str) -> dict[str, object]:
    from functional_correspondence.exact_removal_items import load_exact_e5_items
    from functional_correspondence.model_effect_runtime import validate_common_manifest_from_config

    manifest = validate_common_manifest_from_config(root / CONFIG)
    ids = tuple(load_exact_e5_items(root / ITEMS, parent_manifest=manifest).split_ids[lens]["D_E5"])
    if len(ids) != 128 or len(set(ids)) != 128:
        raise RuntimeError("INVALID_INPUT:D_E5_AXIS")
    d_func = tuple(manifest.split_ids[lens]["D_mass"]) + tuple(manifest.split_ids[lens]["D_role"])
    if set(ids) & set(d_func):
        raise RuntimeError("INVALID_INPUT:D_E5_OVERLAPS_DISCOVERY")
    return {"D_E5_item_ids": list(ids), "D_func_count": len(d_func)}


# --------------------------------------------------------------------------- native selectors


def weight_cosine_scores(root: Path, edge_id: str, lens: str, inputs: dict, sources: tuple[int, ...], device: str):
    """Signed cosine between Base source-group and SFT target-group weight blocks.

    A coarse16 contiguous group is 16 consecutive native slices of one parameter and
    orientation, so equal shape <=> same operator class (and orientation).  Only those
    targets are candidates; a zero-norm block is typed unavailable, never zero.
    """
    import torch

    from functional_correspondence.atoms.native import enumerate_native_weight_slices
    from functional_correspondence.model_effect_runtime import load_frozen_hf_endpoint

    partition = inputs["partition"]
    members = np.asarray(partition.members, dtype=np.int64)
    config = root / CONFIG
    base = load_frozen_hf_endpoint(config, f"{edge_id}:base", device=torch.device(device))
    try:
        atoms = tuple(enumerate_native_weight_slices(base.model))
        group_key: list[tuple[str, str, str, int]] = []
        for g in range(members.shape[0]):
            first = atoms[int(members[g][0])]
            coords = [atoms[int(i)].coordinate for i in members[g].tolist()]
            if (
                any(atoms[int(i)].parameter_name != first.parameter_name or atoms[int(i)].axis != first.axis for i in members[g].tolist())
                or coords != list(range(coords[0], coords[0] + 16))
                or coords[0] % 16 != 0
            ):
                raise RuntimeError("E5IS_WEIGHT_GROUP_NOT_ALIGNED_CONTIGUOUS_BLOCK")
            group_key.append((first.atom_class, first.axis, first.parameter_name, coords[0] // 16))
        params = dict(base.model.named_parameters())
        source_blocks = {}
        for r in sources:
            cls, axis, name, block = group_key[r]
            w = params[name].detach().to(device="cpu", dtype=torch.float64)
            source_blocks[r] = (w[block * 16 : block * 16 + 16, :] if axis == "output" else w[:, block * 16 : block * 16 + 16].T).clone()
        runtime_base = (str(next(base.model.parameters()).dtype).removeprefix("torch."), getattr(base.model.config, "_attn_implementation", None))
    finally:
        del base
        torch.cuda.empty_cache()
    index_of = {(k[2], k[3]): g for g, k in enumerate(group_key)}
    n = members.shape[0]
    scores = np.full((len(sources), n), np.nan, dtype=np.float64)
    defined = np.zeros((len(sources), n), dtype=bool)
    class_mask = np.zeros((len(sources), n), dtype=bool)
    target_norm = np.full(n, np.nan)
    sft = load_frozen_hf_endpoint(config, f"{edge_id}:sft", device=torch.device(device))
    try:
        params = dict(sft.model.named_parameters())
        names = sorted({k[2] for k in group_key})
        for name in names:
            axis = next(k[1] for k in group_key if k[2] == name)
            w = params[name].detach().to(dtype=torch.float64)
            blocks = (w if axis == "output" else w.T).reshape(-1, 16, (w.shape[1] if axis == "output" else w.shape[0]))
            norms = torch.linalg.vector_norm(blocks, dim=(1, 2)).cpu().numpy()
            gidx = np.asarray([index_of[(name, b)] for b in range(blocks.shape[0])], dtype=np.int64)
            target_norm[gidx] = norms
            cls = next(k[0] for k in group_key if k[2] == name)
            for row, r in enumerate(sources):
                if group_key[r][0] != cls or group_key[r][1] != axis:
                    continue
                src = source_blocks[r].to(device=w.device)
                if src.shape != blocks.shape[1:]:
                    continue
                dots = torch.einsum("bij,ij->b", blocks, src).cpu().numpy()
                s_norm = float(torch.linalg.vector_norm(src))
                class_mask[row, gidx] = True
                ok = (norms > 0.0) & (s_norm > 0.0)
                scores[row, gidx[ok]] = dots[ok] / (norms[ok] * s_norm)
                defined[row, gidx[ok]] = True
            del w, blocks
        runtime_sft = (str(next(sft.model.parameters()).dtype).removeprefix("torch."), getattr(sft.model.config, "_attn_implementation", None))
    finally:
        del sft
        torch.cuda.empty_cache()
    return scores, defined, {
        "selector": "WEIGHTDIFF_NATIVE_WEIGHT_SLICE_SIGNED_COSINE_BASE_SOURCE_BLOCK_VS_SFT_TARGET_BLOCK",
        "candidate_restriction": "SAME_OPERATOR_CLASS_AND_ORIENTATION_EQUAL_SHAPE_16_SLICE_BLOCK",
        "zero_norm": "TYPED_UNAVAILABLE_NOT_ZERO_SIMILARITY",
        "compute_dtype": "float64",
        "model_dtype": {"base": runtime_base, "sft": runtime_sft},
        "class_candidate_counts": [int(x) for x in class_mask.sum(axis=1)],
    }


DFUNC_FEATURE_SCHEMA = "e5a-centered-linear-cka-adl-native-features/v2"


class E5AAllCellError(RuntimeError):
    """An all-cell selector primitive is invalid."""


class FeatureCacheError(E5AAllCellError):
    """The D_func feature cache is malformed or holds different observations."""


@dataclass(frozen=True, slots=True)
class FeatureCache:
    endpoint_id: str
    lens: str
    d_func_item_ids: tuple[str, ...]
    observation_keys: tuple[str, ...]
    features: Mapping[str, np.ndarray]


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _producer_runtime(value: Mapping[str, object], *, batch_key: str) -> dict[str, object]:
    """Validate the small execution record stored with a cache payload."""

    try:
        runtime = {key: value[key] for key in (batch_key, "model_dtype", "attention_backend")}
        if (
            isinstance(runtime[batch_key], bool)
            or not isinstance(runtime[batch_key], int)
            or runtime[batch_key] < 1
            or not isinstance(runtime["model_dtype"], str)
            or not runtime["model_dtype"]
            or not isinstance(runtime["attention_backend"], str)
            or not runtime["attention_backend"]
        ):
            raise ValueError
    except (TypeError, KeyError, ValueError) as error:
        raise FeatureCacheError("CACHE_PRODUCER_RUNTIME_INVALID") from error
    return runtime


def _atomic_npz(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            np.savez_compressed(stream, **payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            return
    finally:
        temporary.unlink(missing_ok=True)


def write_feature_cache(
    path: Path,
    *,
    endpoint_id: str,
    lens: str,
    d_func_item_ids: Sequence[str],
    observation_keys: Sequence[str],
    features: Mapping[str, np.ndarray],
    producer_runtime: Mapping[str, object],
) -> None:
    """Persist D_func features with the full registered observation axis.

    The cache stores atom matrices individually under deterministic numeric
    keys, so IDs never become unsafe NPZ field names.  The item/position axis
    is mandatory: a mean over different scored positions is not reusable.
    """

    items = tuple(str(item) for item in d_func_item_ids)
    observations = tuple(str(key) for key in observation_keys)
    ids = tuple(sorted((str(atom_id) for atom_id in features), key=str.encode))
    if (
        not endpoint_id
        or lens not in {"general", "instruction"}
        or not items
        or len(set(items)) != len(items)
        or not observations
        or len(set(observations)) != len(observations)
        or not ids
    ):
        raise FeatureCacheError("FEATURE_CACHE_AXIS_INVALID")
    matrices: dict[str, np.ndarray] = {}
    for index, atom_id in enumerate(ids):
        matrix = np.asarray(features[atom_id], dtype=np.float32)
        if (
            matrix.ndim != 2
            or matrix.shape[0] != len(observations)
            or not np.all(np.isfinite(matrix))
        ):
            raise FeatureCacheError("FEATURE_CACHE_OBSERVATION_AXIS_MISMATCH")
        matrices[f"feature_{index}"] = matrix
    metadata = {
        "schema": DFUNC_FEATURE_SCHEMA,
        "endpoint_id": endpoint_id,
        "lens": lens,
        "d_func_item_ids": list(items),
        "observation_keys": list(observations),
        "atom_ids": list(ids),
        "producer_runtime": _producer_runtime(producer_runtime, batch_key="capture_batch_size"),
    }
    _atomic_npz(path, {"metadata": np.asarray(_canonical(metadata)), **matrices})


def load_feature_cache(
    path: Path,
    *,
    endpoint_id: str,
    lens: str,
    d_func_item_ids: Sequence[str],
) -> FeatureCache:
    try:
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"].item()))
            ids = tuple(str(atom_id) for atom_id in metadata["atom_ids"])
            features = {
                atom_id: np.asarray(archive[f"feature_{index}"], dtype=np.float32)
                for index, atom_id in enumerate(ids)
            }
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise FeatureCacheError("FEATURE_CACHE_UNREADABLE") from error
    if (
        metadata.get("schema") != DFUNC_FEATURE_SCHEMA
        or metadata.get("endpoint_id") != endpoint_id
        or metadata.get("lens") != lens
        or tuple(str(item) for item in metadata.get("d_func_item_ids", ()))
        != tuple(d_func_item_ids)
        or len(ids) != len(set(ids))
        or not ids
    ):
        raise FeatureCacheError("FEATURE_CACHE_MISMATCH")
    _producer_runtime(metadata.get("producer_runtime"), batch_key="capture_batch_size")
    observations = tuple(str(key) for key in metadata.get("observation_keys", ()))
    if (
        not observations
        or len(set(observations)) != len(observations)
        or any(matrix.shape[0] != len(observations) for matrix in features.values())
    ):
        raise FeatureCacheError("FEATURE_CACHE_OBSERVATION_AXIS_MISMATCH")
    return FeatureCache(endpoint_id, lens, tuple(d_func_item_ids), observations, features)


def _reopen_registered_e4_cell(root: Path, *, edge_id: str, lens: str):
    """Independently rebuild the activation axes/masses/roles from the unified effect bank."""

    try:
        bank_root = root / "results/method"
        rebuilt = []
        from functional_correspondence.geometry.l1_tv.certified_runner import (
            signed_factors_and_mass,
        )

        for role in ("base", "sft"):
            stem = f"{edge_id}__{role}__{lens}"
            axis_path = bank_root / "effect_bank_axes" / f"{stem}.npz"
            effect_path = bank_root / "effect_banks" / stem / "activation_effects_atom_by_item_f32.npy"
            with np.load(axis_path, allow_pickle=False) as axis:
                atom_ids = tuple(str(value) for value in axis["activation_atom_ids"].tolist())
            effects = np.load(effect_path, mmap_mode="r", allow_pickle=False)
            if effects.dtype != np.dtype("float32") or effects.shape != (len(atom_ids), 768):
                raise ValueError
            factors, mass = signed_factors_and_mass(effects.T)
            rebuilt.append(
                (
                    atom_ids,
                    np.asarray(mass, dtype=np.float64),
                    np.asarray(factors.defined, dtype=bool),
                )
            )
        return tuple(rebuilt)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise RuntimeError("INVALID_E5A_CKA_ADL_REGISTERED_E4_CELL") from error


def _requested_atoms(model: object, atom_ids: tuple[str, ...]) -> tuple[NativeActivationAtom, ...]:
    from functional_correspondence.experiments.target_set_inputs import _default_e5_atom_enumerator

    available = {atom.atom_id: atom for atom in _default_e5_atom_enumerator(model, "activation")}
    try:
        atoms = tuple(available[atom_id] for atom_id in atom_ids)
    except KeyError as error:
        raise RuntimeError("E5A_CKA_ADL_CAPTURE_UNKNOWN_NATIVE_ATOM") from error
    if any(type(atom) is not NativeActivationAtom for atom in atoms):
        raise RuntimeError("E5A_CKA_ADL_CAPTURE_NON_ACTIVATION_ATOM")
    return atoms


def _d_func_item_ids(root: Path, config: Path, lens: str) -> tuple[str, ...]:
    from functional_correspondence.model_effect_runtime import (
        validate_common_manifest_from_config,
    )

    manifest = validate_common_manifest_from_config(config)
    try:
        ids = tuple(manifest.split_ids[lens]["D_mass"]) + tuple(manifest.split_ids[lens]["D_role"])
        if len(ids) != 768 or len(set(ids)) != 768:
            raise ValueError
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError("INVALID_E5A_CKA_ADL_DFUNC_AXIS") from error
    return ids


def _endpoint_producer_runtime(endpoint: object, *, batch_size: int) -> dict[str, object]:
    """Return the execution record stored with the feature cache."""
    try:
        parameter = next(endpoint.model.parameters())
        dtype = str(parameter.dtype).removeprefix("torch.")
        config = endpoint.model.config
        backend = getattr(config, "_attn_implementation", None)
        if not isinstance(backend, str) or not backend:
            backend = getattr(config, "attn_implementation", None)
        if not isinstance(backend, str) or not backend:
            raise ValueError
    except (AttributeError, StopIteration, ValueError) as error:
        raise RuntimeError("E5A_CKA_ADL_CAPTURE_RUNTIME_RECORD") from error
    return {
        "capture_batch_size": batch_size,
        "model_dtype": dtype,
        "attention_backend": backend,
    }


def _select_scored_head_rows(
    values: object,
    *,
    positions: Sequence[Sequence[int]],
    head_coordinate: int,
):
    """Select one attention-head vector after explicit ``[B,L,H,D]`` layout.

    Unlike an MLP channel, a native attention atom indexes the head axis, not
    the final head-width axis.  Keeping this outside the hook makes that
    layout invariant directly regression-testable.
    """
    import torch

    if (
        not isinstance(values, torch.Tensor)
        or values.ndim != 4
        or values.shape[0] != len(positions)
        or not 0 <= head_coordinate < values.shape[2]
    ):
        raise RuntimeError("E5A_CKA_ADL_CAPTURE_HEAD_SELECTION_SHAPE")
    rows = []
    for batch_index, scored_positions in enumerate(positions):
        if not scored_positions:
            raise RuntimeError("E5A_CKA_ADL_CAPTURE_EMPTY_SCORED_POSITIONS")
        rows.append(values[batch_index, list(scored_positions), head_coordinate, :])
    return torch.cat(rows, dim=0)


def capture(
    *,
    root: Path,
    config: Path,
    endpoint_id: str,
    lens: str,
    atom_ids: tuple[str, ...],
    output: Path,
    batch_size: int = 8,
    device: str = "cuda:0",
) -> None:
    """Stream one endpoint once and store requested native feature matrices."""
    import torch

    from functional_correspondence.effect_banks_runtime import _build_item
    from functional_correspondence.model_effect_runtime import (
        load_frozen_hf_endpoint,
        validate_common_manifest_from_config,
    )

    if isinstance(batch_size, bool) or batch_size < 1:
        raise RuntimeError("INVALID_E5A_CKA_ADL_CAPTURE_BATCH_SIZE")
    d_func = _d_func_item_ids(root, config, lens)
    endpoint = load_frozen_hf_endpoint(config, endpoint_id, device=torch.device(device))
    try:
        selected = _requested_atoms(endpoint, atom_ids)
        by_layer: dict[int, dict[str, list[NativeActivationAtom]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for atom in selected:
            by_layer[atom.layer][atom.atom_class].append(atom)
        chunks: dict[str, list[np.ndarray]] = {atom.atom_id: [] for atom in selected}
        current_positions: tuple[tuple[int, ...], ...] = ()

        def selected_rows(values: torch.Tensor, *, coordinate: int | None = None) -> torch.Tensor:
            if values.shape[0] != len(current_positions):
                raise RuntimeError("E5A_CKA_ADL_CAPTURE_BATCH_SHAPE")
            rows = []
            for batch_index, positions in enumerate(current_positions):
                selected = values[batch_index, list(positions)]
                if coordinate is not None:
                    selected = selected[..., coordinate]
                rows.append(selected)
            return torch.cat(rows, dim=0)

        hooks = []
        for layer_index, block, _prefix in _layers(endpoint.model):
            requested = by_layer.get(layer_index)
            if not requested:
                continue
            if "mlp_channel" in requested:
                down = _linear(block, "mlp", "down_proj")

                def capture_mlp(_module, args, *, entries=tuple(requested["mlp_channel"])):
                    values = args[0]
                    if not isinstance(values, torch.Tensor) or values.ndim != 3:
                        raise RuntimeError("E5A_CKA_ADL_CAPTURE_MLP_SHAPE")
                    for atom in entries:
                        chunks[atom.atom_id].append(
                            selected_rows(values, coordinate=atom.coordinate)
                            .reshape(-1, 1)
                            .detach()
                            .float()
                            .cpu()
                            .numpy()
                        )

                hooks.append(down.register_forward_pre_hook(capture_mlp))
            if "attention_head" in requested:
                output_projection = _linear(block, "self_attn", "o_proj")
                attention = block.self_attn
                heads = getattr(getattr(attention, "config", None), "num_attention_heads", None)
                head_dim = getattr(attention, "head_dim", None)
                if (
                    type(heads) is not int
                    or type(head_dim) is not int
                    or heads * head_dim != output_projection.in_features
                ):
                    raise RuntimeError("E5A_CKA_ADL_CAPTURE_HEAD_LAYOUT")

                def capture_heads(
                    _module,
                    args,
                    *,
                    entries=tuple(requested["attention_head"]),
                    n_heads=heads,
                    width=head_dim,
                ):
                    values = args[0]
                    if not isinstance(values, torch.Tensor) or values.ndim != 3:
                        raise RuntimeError("E5A_CKA_ADL_CAPTURE_HEAD_SHAPE")
                    values = values.reshape(values.shape[0], values.shape[1], n_heads, width)
                    for atom in entries:
                        chunks[atom.atom_id].append(
                            _select_scored_head_rows(
                                values,
                                positions=current_positions,
                                head_coordinate=atom.coordinate,
                            )
                            .detach()
                            .float()
                            .cpu()
                            .numpy()
                        )

                hooks.append(output_projection.register_forward_pre_hook(capture_heads))
        try:
            manifest = validate_common_manifest_from_config(config)
            evidence = {record.stable_id: record for record in manifest.items}
            if not set(d_func).issubset(evidence):
                raise RuntimeError("E5A_CKA_ADL_CAPTURE_DFUNC_OUTSIDE_MANIFEST")
            items = [
                (item_id, _build_item(endpoint, evidence[item_id], lens, endpoint.input_device))
                for item_id in d_func
            ]
            from functional_correspondence.model_effect_runtime import _collate_lens_items

            observation_keys: list[str] = []
            endpoint.model.eval()
            with torch.no_grad():
                for start in range(0, len(items), batch_size):
                    item_chunk = items[start : start + batch_size]
                    current_positions = tuple(
                        tuple(int(position) for position in item.scored_positions.tolist())
                        for _item_id, item in item_chunk
                    )
                    if any(not positions for positions in current_positions):
                        raise RuntimeError("E5A_CKA_ADL_CAPTURE_EMPTY_SCORED_POSITIONS")
                    observation_keys.extend(
                        f"{item_id}:{position}"
                        for (item_id, _item), positions in zip(
                            item_chunk, current_positions, strict=True
                        )
                        for position in positions
                    )
                    batch = _collate_lens_items(
                        tuple(item for _item_id, item in item_chunk),
                        device=torch.device(device),
                    )
                    endpoint.model(
                        input_ids=batch.input_ids,
                        attention_mask=batch.attention_mask,
                        use_cache=False,
                    )
        finally:
            for hook in hooks:
                hook.remove()
        features = {atom_id: np.concatenate(parts, axis=0) for atom_id, parts in chunks.items()}
        write_feature_cache(
            output,
            endpoint_id=endpoint_id,
            lens=lens,
            d_func_item_ids=d_func,
            observation_keys=tuple(observation_keys),
            features=features,
            producer_runtime=_endpoint_producer_runtime(endpoint, batch_size=batch_size),
        )
    finally:
        del endpoint
        torch.cuda.empty_cache()


def _endpoint_runtime_signature(endpoint: object) -> tuple[str, str]:
    """Read the runtime properties that affect streamed feature production."""
    try:
        dtype = str(next(endpoint.model.parameters()).dtype).removeprefix("torch.")
        config = endpoint.model.config
        backend = getattr(config, "_attn_implementation", None)
        if not isinstance(backend, str) or not backend:
            backend = getattr(config, "attn_implementation", None)
        if not isinstance(backend, str) or not backend:
            raise ValueError
    except (AttributeError, StopIteration, ValueError) as error:
        raise RuntimeError("E5A_CKA_ADL_SCORE_RUNTIME_PROVENANCE") from error
    return dtype, backend


class _MemmapAllocator:
    """Keep target sufficient statistics out of RAM and separate by route."""

    def __init__(self, directory: Path, prefix: str) -> None:
        self.directory = directory
        self.prefix = prefix

    def for_route(self, route: tuple[int, str]):
        label = f"{self.prefix}-layer-{route[0]}-{route[1]}"

        def allocate(name: str, shape: tuple[int, ...]) -> np.ndarray:
            path = self.directory / f"{label}-{name}.npy"
            result = np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=shape)
            result[...] = 0.0
            return result

        return allocate


def _source_tuple(source: np.ndarray | Sequence[np.ndarray]) -> tuple[np.ndarray, ...]:
    values = (source,) if isinstance(source, np.ndarray) else tuple(source)
    result = tuple(np.asarray(value, dtype=np.float64) for value in values)
    if not result or any(value.ndim != 2 or value.shape[0] < 2 or not np.all(np.isfinite(value)) for value in result):
        raise RuntimeError("INVALID_E5A_CKA_ADL_SOURCE_FEATURES")
    if len({value.shape[0] for value in result}) != 1:
        raise RuntimeError("INVALID_E5A_CKA_ADL_SOURCE_OBSERVATION_AXIS")
    return result


class StreamingScalarTargetStatistics:
    """Float64 sufficient statistics for scalar target atoms (MLP channels)."""

    def __init__(self, source: np.ndarray | Sequence[np.ndarray], *, allocate=None, include_base: bool = True, include_sft: bool = True) -> None:
        self.sources = _source_tuple(source)
        self.source_sum = tuple(np.sum(value, axis=0, dtype=np.float64) for value in self.sources)
        self.source_gram = tuple(value.T @ value for value in self.sources)
        self.count = self.sources[0].shape[0]
        self.base_count = 0
        self.sft_count = 0
        self.base_sum: np.ndarray | None = None
        self.sft_sum: np.ndarray | None = None
        self.sft_square: np.ndarray | None = None
        self.cross: list[np.ndarray] | None = None
        self.allocate = allocate or (lambda _name, shape: np.zeros(shape, dtype=np.float64))
        self.include_base = include_base
        self.include_sft = include_sft

    def _allocate(self, target_count: int) -> None:
        if self.include_base:
            self.base_sum = self.allocate("base_sum", (target_count,))
        if self.include_sft:
            self.sft_sum = self.allocate("sft_sum", (target_count,))
            self.sft_square = self.allocate("sft_square", (target_count,))
            self.cross = [self.allocate(f"cross-{index}", (value.shape[1], target_count)) for index, value in enumerate(self.sources)]

    def update_base(self, target: np.ndarray) -> None:
        values = np.asarray(target, dtype=np.float64)
        if values.ndim != 2 or not np.all(np.isfinite(values)):
            raise RuntimeError("INVALID_E5A_CKA_ADL_SCALAR_TARGET_VALUES")
        if self.base_sum is None and self.sft_sum is None:
            self._allocate(values.shape[1])
        if self.base_sum is None:
            raise RuntimeError("INVALID_E5A_CKA_ADL_SCALAR_BASE_CONFIGURATION")
        if values.shape[1] != self.base_sum.shape[0]:
            raise RuntimeError("INVALID_E5A_CKA_ADL_SCALAR_TARGET_AXIS")
        self.base_sum += np.sum(values, axis=0, dtype=np.float64)
        self.base_count += values.shape[0]

    def update_sft(self, source: np.ndarray, target: np.ndarray) -> None:
        self.update_sft_many((source,), target)

    def update_sft_many(self, sources: Sequence[np.ndarray], target: np.ndarray) -> None:
        values = np.asarray(target, dtype=np.float64)
        current = _source_tuple(tuple(sources))
        if self.sft_sum is None and values.ndim == 2:
            self._allocate(values.shape[1])
        if (
            self.sft_sum is None
            or self.sft_square is None
            or self.cross is None
            or len(current) != len(self.sources)
            or values.ndim != 2
            or values.shape[1] != self.sft_sum.shape[0]
            or any(value.shape[0] != values.shape[0] or value.shape[1] != reference.shape[1] for value, reference in zip(current, self.sources, strict=True))
            or not np.all(np.isfinite(values))
        ):
            raise RuntimeError("INVALID_E5A_CKA_ADL_SCALAR_TARGET_AXIS")
        self.sft_sum += np.sum(values, axis=0, dtype=np.float64)
        self.sft_square += np.sum(np.square(values), axis=0, dtype=np.float64)
        for index, source_values in enumerate(current):
            self.cross[index] += source_values.T @ values
        self.sft_count += values.shape[0]

    def finalize(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if (
            self.base_sum is None
            or self.sft_sum is None
            or self.sft_square is None
            or self.cross is None
            or self.base_count != self.count
            or self.sft_count != self.count
        ):
            raise RuntimeError("INCOMPLETE_E5A_CKA_ADL_SCALAR_STATISTICS")
        target_gram = self.sft_square - np.square(self.sft_sum) / self.count
        target_norm = np.abs(target_gram)
        scores = np.full((len(self.sources), target_norm.shape[0]), np.nan, dtype=np.float64)
        defined = np.zeros(scores.shape, dtype=bool)
        for index, (sum_x, gram_x, cross) in enumerate(zip(self.source_sum, self.source_gram, self.cross, strict=True)):
            centered_cross = cross - np.outer(sum_x, self.sft_sum) / self.count
            source_norm = float(np.linalg.norm(gram_x - np.outer(sum_x, sum_x) / self.count, ord="fro"))
            usable = (source_norm > 0.0) & (target_norm > 0.0)
            scores[index, usable] = np.sum(np.square(centered_cross[:, usable]), axis=0) / (source_norm * target_norm[usable])
            defined[index, usable] = np.isfinite(scores[index, usable]) & (scores[index, usable] >= 0.0)
            scores[index, ~defined[index]] = np.nan
        adl = np.abs((self.sft_sum - self.base_sum) / self.count)
        return scores, defined, adl


class StreamingHeadTargetStatistics:
    """Float64 sufficient statistics for vector target atoms (attention heads)."""

    def __init__(self, source: np.ndarray | Sequence[np.ndarray], *, allocate=None, include_base: bool = True, include_sft: bool = True) -> None:
        self.sources = _source_tuple(source)
        self.source_sum = tuple(np.sum(value, axis=0, dtype=np.float64) for value in self.sources)
        self.source_gram = tuple(value.T @ value for value in self.sources)
        self.count = self.sources[0].shape[0]
        self.base_count = 0
        self.sft_count = 0
        self.base_sum: np.ndarray | None = None
        self.sft_sum: np.ndarray | None = None
        self.sft_gram: np.ndarray | None = None
        self.cross: list[np.ndarray] | None = None
        self.allocate = allocate or (lambda _name, shape: np.zeros(shape, dtype=np.float64))
        self.include_base = include_base
        self.include_sft = include_sft

    def _allocate(self, heads: int, width: int) -> None:
        if self.include_base:
            self.base_sum = self.allocate("base_sum", (heads, width))
        if self.include_sft:
            self.sft_sum = self.allocate("sft_sum", (heads, width))
            self.sft_gram = self.allocate("sft_gram", (heads, width, width))
            self.cross = [self.allocate(f"cross-{index}", (heads, value.shape[1], width)) for index, value in enumerate(self.sources)]

    def update_base(self, target: np.ndarray) -> None:
        values = np.asarray(target, dtype=np.float64)
        if values.ndim != 3 or not np.all(np.isfinite(values)):
            raise RuntimeError("INVALID_E5A_CKA_ADL_HEAD_TARGET_VALUES")
        if self.base_sum is None and self.sft_sum is None:
            self._allocate(values.shape[1], values.shape[2])
        if self.base_sum is None:
            raise RuntimeError("INVALID_E5A_CKA_ADL_HEAD_BASE_CONFIGURATION")
        if values.shape[1:] != self.base_sum.shape:
            raise RuntimeError("INVALID_E5A_CKA_ADL_HEAD_TARGET_AXIS")
        self.base_sum += np.sum(values, axis=0, dtype=np.float64)
        self.base_count += values.shape[0]

    def update_sft(self, source: np.ndarray, target: np.ndarray) -> None:
        self.update_sft_many((source,), target)

    def update_sft_many(self, sources: Sequence[np.ndarray], target: np.ndarray) -> None:
        values = np.asarray(target, dtype=np.float64)
        current = _source_tuple(tuple(sources))
        if self.sft_sum is None and values.ndim == 3:
            self._allocate(values.shape[1], values.shape[2])
        if (
            self.sft_sum is None
            or self.sft_gram is None
            or self.cross is None
            or len(current) != len(self.sources)
            or values.ndim != 3
            or values.shape[1:] != self.sft_sum.shape
            or any(value.shape[0] != values.shape[0] or value.shape[1] != reference.shape[1] for value, reference in zip(current, self.sources, strict=True))
            or not np.all(np.isfinite(values))
        ):
            raise RuntimeError("INVALID_E5A_CKA_ADL_HEAD_TARGET_AXIS")
        self.sft_sum += np.sum(values, axis=0, dtype=np.float64)
        self.sft_gram += np.einsum("nhd,nhe->hde", values, values, optimize=True)
        for index, source_values in enumerate(current):
            self.cross[index] += np.einsum("np,nhd->hpd", source_values, values, optimize=True)
        self.sft_count += values.shape[0]

    def finalize(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if (
            self.base_sum is None
            or self.sft_sum is None
            or self.sft_gram is None
            or self.cross is None
            or self.base_count != self.count
            or self.sft_count != self.count
        ):
            raise RuntimeError("INCOMPLETE_E5A_CKA_ADL_HEAD_STATISTICS")
        target_gram = self.sft_gram - np.einsum("hd,he->hde", self.sft_sum, self.sft_sum, optimize=True) / self.count
        target_norm = np.linalg.norm(target_gram, axis=(1, 2))
        scores = np.full((len(self.sources), target_norm.shape[0]), np.nan, dtype=np.float64)
        defined = np.zeros(scores.shape, dtype=bool)
        for index, (sum_x, gram_x, cross) in enumerate(zip(self.source_sum, self.source_gram, self.cross, strict=True)):
            centered_cross = cross - np.einsum("p,hd->hpd", sum_x, self.sft_sum, optimize=True) / self.count
            source_norm = float(np.linalg.norm(gram_x - np.outer(sum_x, sum_x) / self.count, ord="fro"))
            usable = (source_norm > 0.0) & (target_norm > 0.0)
            numerator = np.sum(np.square(centered_cross), axis=(1, 2))
            scores[index, usable] = numerator[usable] / (source_norm * target_norm[usable])
            defined[index, usable] = np.isfinite(scores[index, usable]) & (scores[index, usable] >= 0.0)
            scores[index, ~defined[index]] = np.nan
        adl = np.linalg.norm((self.sft_sum - self.base_sum) / self.count, axis=1)
        return scores, defined, adl


def _d_func(root: Path, config: Path, lens: str) -> tuple[str, ...]:
    from functional_correspondence.model_effect_runtime import (
        validate_common_manifest_from_config,
    )

    manifest = validate_common_manifest_from_config(config)
    values = tuple(manifest.split_ids[lens]["D_mass"]) + tuple(manifest.split_ids[lens]["D_role"])
    if len(values) != 768 or len(set(values)) != 768:
        raise RuntimeError("INVALID_E5A_CKA_ADL_DFUNC_AXIS")
    return values


def _selected_rows(values, positions: tuple[tuple[int, ...], ...]):
    import torch

    if not isinstance(values, torch.Tensor) or values.ndim != 3 or values.shape[0] != len(positions):
        raise RuntimeError("INVALID_E5A_CKA_ADL_HOOK_BATCH")
    return torch.cat([values[index, list(item_positions)] for index, item_positions in enumerate(positions)], dim=0)


def _build_target_stats(
    endpoint: object,
    *,
    target_atom_ids: Sequence[str],
    source_features: Sequence[np.ndarray],
    allocator: _MemmapAllocator | None = None,
    include_base: bool = True,
    include_sft: bool = True,
) -> tuple[dict[tuple[int, str], object], dict[tuple[int, str], np.ndarray]]:
    """Build hook routes; target arrays are only per-layer/operator statistics."""

    target_index = {atom_id: index for index, atom_id in enumerate(target_atom_ids)}
    from functional_correspondence.experiments.target_set_inputs import _default_e5_atom_enumerator

    atoms = _default_e5_atom_enumerator(endpoint, "activation")
    if set(target_index) != {atom.atom_id for atom in atoms}:
        raise RuntimeError("INVALID_E5A_CKA_ADL_TARGET_NATIVE_AXIS")
    routes: dict[tuple[int, str], list[NativeActivationAtom]] = {}
    for atom in atoms:
        routes.setdefault((atom.layer, atom.atom_class), []).append(atom)
    statistics: dict[tuple[int, str], object] = {}
    indices: dict[tuple[int, str], np.ndarray] = {}
    for key, entries in routes.items():
        entries = sorted(entries, key=lambda atom: atom.coordinate)
        if tuple(atom.coordinate for atom in entries) != tuple(range(len(entries))):
            raise RuntimeError("INVALID_E5A_CKA_ADL_TARGET_COORDINATES")
        route_allocator = allocator.for_route(key) if allocator is not None else None
        statistics[key] = (
            StreamingScalarTargetStatistics(source_features, allocate=route_allocator, include_base=include_base, include_sft=include_sft)
            if key[1] == "mlp_channel"
            else StreamingHeadTargetStatistics(source_features, allocate=route_allocator, include_base=include_base, include_sft=include_sft)
        )
        indices[key] = np.asarray([target_index[atom.atom_id] for atom in entries], dtype=np.int64)
    return statistics, indices


def _stream_endpoint(
    endpoint: object,
    *,
    root: Path,
    config: Path,
    lens: str,
    d_func_item_ids: Sequence[str],
    statistics: dict[tuple[int, str], object],
    source_features: Sequence[np.ndarray] | None,
    expected_observation_keys: Sequence[str] | None,
    batch_size: int,
    device: str = "cuda:0",
) -> tuple[str, ...]:
    """Run one endpoint with registered pre-write hooks, reducing each batch."""

    import torch

    from functional_correspondence.effect_banks_runtime import _build_item
    from functional_correspondence.model_effect_runtime import (
        _collate_lens_items,
        validate_common_manifest_from_config,
    )

    manifest = validate_common_manifest_from_config(config)
    evidence = {record.stable_id: record for record in manifest.items}
    if not set(d_func_item_ids).issubset(evidence):
        raise RuntimeError("E5A_CKA_ADL_DFUNC_OUTSIDE_MANIFEST")
    items = [
        (item_id, _build_item(endpoint, evidence[item_id], lens, endpoint.input_device))
        for item_id in d_func_item_ids
    ]
    current_positions: tuple[tuple[int, ...], ...] = ()
    current_sources: tuple[np.ndarray, ...] | None = None
    hooks = []
    for layer, block, _prefix in _layers(endpoint.model):
        scalar = statistics.get((layer, "mlp_channel"))
        if scalar is not None:
            down = _linear(block, "mlp", "down_proj")

            def hook_mlp(_module, args, *, receiver=scalar):
                rows = _selected_rows(args[0], current_positions).detach().float().cpu().numpy()
                if current_sources is None:
                    receiver.update_base(rows)
                else:
                    receiver.update_sft_many(current_sources, rows)

            hooks.append(down.register_forward_pre_hook(hook_mlp))
        head = statistics.get((layer, "attention_head"))
        if head is not None:
            output = _linear(block, "self_attn", "o_proj")
            attention = block.self_attn
            heads = getattr(getattr(attention, "config", None), "num_attention_heads", None)
            width = getattr(attention, "head_dim", None)
            if type(heads) is not int or type(width) is not int or heads * width != output.in_features:
                raise RuntimeError("E5A_CKA_ADL_HEAD_LAYOUT")

            def hook_head(_module, args, *, receiver=head, n_heads=heads, head_width=width):
                rows = _selected_rows(args[0], current_positions)
                rows = rows.reshape(rows.shape[0], n_heads, head_width).detach().float().cpu().numpy()
                if current_sources is None:
                    receiver.update_base(rows)
                else:
                    receiver.update_sft_many(current_sources, rows)

            hooks.append(output.register_forward_pre_hook(hook_head))
    observations: list[str] = []
    offset = 0
    try:
        endpoint.model.eval()
        with torch.no_grad():
            for start in range(0, len(items), batch_size):
                chunk = items[start : start + batch_size]
                current_positions = tuple(
                    tuple(int(position) for position in item.scored_positions.tolist())
                    for _item_id, item in chunk
                )
                if any(not positions for positions in current_positions):
                    raise RuntimeError("E5A_CKA_ADL_EMPTY_SCORED_POSITIONS")
                keys = tuple(
                    f"{item_id}:{position}"
                    for (item_id, _item), positions in zip(chunk, current_positions, strict=True)
                    for position in positions
                )
                if expected_observation_keys is not None and tuple(expected_observation_keys[offset : offset + len(keys)]) != keys:
                    raise RuntimeError("E5A_CKA_ADL_CROSS_ENDPOINT_OBSERVATION_AXIS_MISMATCH")
                if source_features is not None:
                    current_sources = tuple(
                        np.asarray(source[offset : offset + len(keys)], dtype=np.float64)
                        for source in source_features
                    )
                else:
                    current_sources = None
                batch = _collate_lens_items(tuple(item for _item_id, item in chunk), device=torch.device(device))
                endpoint.model(input_ids=batch.input_ids, attention_mask=batch.attention_mask, use_cache=False)
                observations.extend(keys)
                offset += len(keys)
    finally:
        for hook in hooks:
            hook.remove()
    if expected_observation_keys is not None and tuple(observations) != tuple(expected_observation_keys):
        raise RuntimeError("E5A_CKA_ADL_CROSS_ENDPOINT_OBSERVATION_AXIS_MISMATCH")
    return tuple(observations)


def activation_cka_scores(root: Path, edge_id: str, lens: str, inputs: dict, sources: tuple[int, ...], work: Path,
                          device: str = "cuda:0"):
    """Independent centered linear CKA: Base source features vs SFT target features on D_func."""
    import torch

    from functional_correspondence.model_effect_runtime import load_frozen_hf_endpoint

    source_ids = tuple(inputs["source_ids"][r] for r in sources)
    target_ids = tuple(inputs["target_ids"])
    feature_path = work / "source_features.npz"
    if not feature_path.exists():
        capture(
            root=root, config=root / CONFIG, endpoint_id=f"{edge_id}:base", lens=lens,
            atom_ids=source_ids, output=feature_path, batch_size=FEATURE_BATCH, device=device,
        )
    d_func = _d_func(root, root / CONFIG, lens)
    cache = load_feature_cache(feature_path, endpoint_id=f"{edge_id}:base", lens=lens, d_func_item_ids=d_func)
    features = tuple(np.asarray(cache.features[a], dtype=np.float64) for a in source_ids)
    sft = load_frozen_hf_endpoint(root / CONFIG, f"{edge_id}:sft", device=torch.device(device))
    try:
        runtime = _endpoint_runtime_signature(sft)
        stats, indices = _build_target_stats(
            sft, target_atom_ids=target_ids, source_features=features, allocator=None,
            include_base=False, include_sft=True,
        )
        observations = _stream_endpoint(
            sft, root=root, config=root / CONFIG, lens=lens, d_func_item_ids=d_func,
            statistics=stats, source_features=features,
            expected_observation_keys=cache.observation_keys, batch_size=FEATURE_BATCH, device=device,
        )
    finally:
        del sft
        torch.cuda.empty_cache()
    scores = np.full((len(sources), len(target_ids)), np.nan, dtype=np.float64)
    defined = np.zeros(scores.shape, dtype=bool)
    for key, stat in stats.items():
        # CKA needs no Base target pass; the ADL output of finalize() is discarded.
        stat.base_sum = np.zeros_like(stat.sft_sum)
        stat.base_count = stat.count
        route_scores, route_defined, _unused_adl = stat.finalize()
        scores[:, indices[key]] = route_scores
        defined[:, indices[key]] = route_defined
    return scores, defined, {
        "selector": "ACTDIFF_CENTERED_LINEAR_CKA_BASE_SOURCE_FEATURES_VS_SFT_TARGET_FEATURES",
        "observations": "REGISTERED_D_FUNC_SCORED_TOKEN_POSITIONS",
        "observation_count": len(observations),
        "source_feature_cache": {"path": str(feature_path.relative_to(root))},
        "zero_variance": "TYPED_UNAVAILABLE_NOT_ZERO_SIMILARITY",
        "model_dtype": list(runtime),
        "feature_batch_size": FEATURE_BATCH,
        "adl": "NOT_COMPUTED_NOT_AN_E5IS_ARM",
    }


# --------------------------------------------------------------------------- cell


def stability_diagnostic(root: Path, rungs: dict, sources: list[int], inputs: dict, shape: tuple[int, int]) -> dict:
    """Row support at every rung; diagnostic only, never used to re-select."""
    result: dict[str, object] = {}
    for kappa in GRID:
        try:
            coupling = load_coupling(root, coupling_path(rungs[kappa]), shape)
        except RuntimeError as error:
            result[f"{kappa:.1f}"] = {"state": str(error).split(":", 1)[0]}
            continue
        rows = {}
        for r in sources:
            atom = str(inputs["source_ids"][r])
            if coupling.row_mass(r) > 0.0:
                support, b_r, _b95 = sel.functional_support(coupling, r, inputs["target_ids"])
                rows[atom] = {"B_r": b_r, "k_r": len(support), "support_95": [str(inputs["target_ids"][t]) for t in support[:64]], "truncated_at_64": len(support) > 64}
            else:
                rows[atom] = {"B_r": 0.0, "k_r": 0, "support_95": [], "state": "ZERO_ROW_MASS"}
        result[f"{kappa:.1f}"] = {"state": "DEFINED", "provenance": rungs[kappa]["state"], "rows": rows}
    return result


def run_cell(root: Path, edge_id: str, lens: str, level: str, *, device: str, dry_run: bool) -> Path:
    os.environ["MC_MODEL_DTYPE"] = MODEL_DTYPE
    name = label(edge_id, lens, level)
    out_json = root / OUT / "selection" / f"{name}.json"
    if out_json.exists():
        print(f"EXISTS {out_json}")
        return out_json
    rungs = reconciliation_rungs(root, edge_id, lens, level)
    t_path = {k: float(rungs[k]["transported_mass_T"]) for k in GRID}
    kappa = sel.select_kappa_star(t_path, PROFILE["q"])
    rel = coupling_path(rungs[kappa])
    certificate = validate_selected_certificate(root, rel, kappa)
    if level == "activation":
        inputs = load_activation_endpoints(root, edge_id, lens)
    else:
        inputs = load_weight_endpoints(root, edge_id, lens)
    if tuple(inputs["source_ids"]) != tuple(inputs["target_ids"]):
        raise RuntimeError("INVALID_INPUT:IDENTITY_MAP_AXIS")
    shape = (len(inputs["source_ids"]), len(inputs["target_ids"]))
    coupling = load_coupling(root, rel, shape)
    t_recomputed = math.fsum(coupling.values.tolist())
    tol = 512.0 * np.finfo(np.float64).eps
    row_tot = np.bincount(np.repeat(np.arange(shape[0]), np.diff(coupling.starts)), weights=coupling.values, minlength=shape[0])
    col_tot = np.bincount(coupling.columns, weights=coupling.values, minlength=shape[1])
    if (
        not math.isclose(t_recomputed, t_path[kappa], rel_tol=1e-9, abs_tol=1e-12)
        or np.any(row_tot > inputs["source_mass"] + tol)
        or np.any(col_tot > inputs["target_mass"] + tol)
    ):
        raise RuntimeError("INVALID_INPUT:SELECTED_COUPLING_CAPACITY_OR_T")
    role_zero_mass = int(np.sum(inputs["target_role"] & ~(inputs["target_mass"] > 0.0)))
    common = dict(
        source_ids=inputs["source_ids"], target_ids=inputs["target_ids"], source_mass=inputs["source_mass"],
        source_role=inputs["source_role"], target_role=inputs["target_role"], coupling=coupling,
    )
    identity = (sel.select_identity_cases_stratified if PROFILE["design"] == "r12" else sel.select_identity_cases)(**common)
    split = sel.select_split_cases(**common, identity_sources=identity.sources)
    sources = list(identity.sources) + list(split.sources)
    print(name, "kappa*", kappa, "identity", identity.state, identity.sources, identity.scores, "split", split.state, split.sources, split.scores, flush=True)
    if dry_run:
        for r in split.sources:
            print("  split", inputs["source_ids"][r], sel.functional_support(coupling, r, inputs["target_ids"])[0][:10])
        return out_json
    work = root / OUT / "selection_work" / name
    work.mkdir(parents=True, exist_ok=True)
    if level == "weight":
        scores, defined, native_meta = weight_cosine_scores(root, edge_id, lens, inputs, tuple(sources), device)
    else:
        scores, defined, native_meta = activation_cka_scores(root, edge_id, lens, inputs, tuple(sources), work, device)
    usable = defined & inputs["target_role"][None, :]
    cases = []
    for row, r in enumerate(sources):
        design = "E5-I" if row < len(identity.sources) else "E5-S"
        builder = sel.build_identity_case if design == "E5-I" else sel.build_split_case
        case = builder(
            cell=cell_key(edge_id, lens, level), source=r, source_ids=inputs["source_ids"], target_ids=inputs["target_ids"],
            source_mass=inputs["source_mass"], target_mass=inputs["target_mass"], coupling=coupling,
            native_scores=np.where(usable[row], scores[row], 0.0), native_usable=usable[row],
            **({"arms": sel.SPLIT_ARMS_R12} if design == "E5-S" and PROFILE["design"] == "r12" else {}),
        )
        case["slot"] = row if design == "E5-I" else row - len(identity.sources)
        case["case_id"] = f"e5is-{PROFILE['tag']}/{cell_key(edge_id, lens, level)}/{design}/{case['source_atom_id']}"
        case["native_usable_universe_size"] = int(usable[row].sum())
        cols, vals = coupling.row(r)
        case["functional_row"] = {"targets": [str(inputs["target_ids"][c]) for c in cols.tolist()], "flows": vals.tolist()}
        cases.append(case)
    typed_slots = (
        [{"design": "E5-I", "slot": len(identity.sources) + i, "state": sel.INSUFFICIENT_IDENTITY} for i in range(identity.missing_slots)]
        + [{"design": "E5-S", "slot": len(split.sources) + i, "state": sel.INSUFFICIENT_SPLIT} for i in range(split.missing_slots)]
    )
    score_path = root / OUT / "selection" / f"{name}.native_scores.npz"
    write_immutable_npz(
        score_path,
        source_atom_ids=np.asarray([inputs["source_ids"][r] for r in sources]),
        scores=scores, defined=defined, usable=usable,
        target_mass=inputs["target_mass"], target_role=inputs["target_role"],
    )
    document = {
        "schema": "e5-is-l1-tv-minimal-cell-selection/v1",
        "profile": dict(PROFILE),
        "flow_quantile_anchor_q": PROFILE["q"],
        "realized_T_at_kappa_star": t_path[kappa],
        "cell": cell_key(edge_id, lens, level),
        "label": name,
        "edge_id": edge_id,
        "lens": lens,
        "level": level,
        "evidence_class": "APPEND_ONLY_EXPLORATORY_POST_HOC_SUCCESSOR",
        "compatibility": "SEPARATE_ESTIMAND_NO_E5W_E5A_SELECTION_OUTCOME_OR_EVIDENCE_REUSE (rulings R7)",
        "parents": {
            "scientific_config": {"path": str(CONFIG)},
            "exact_e5_items": {"path": str(ITEMS)},
            "kappa_selection_rule": {"rule": "per_cell_level_argmin_abs_T_minus_0.5; exact tie -> smaller kappa"},
            "path_completeness": {"path": str(RECONCILIATION), "state": "ALL_9_RUNGS_WITH_A_COUPLING"},
            **inputs["parents"],
        },
        "kappa_path": {
            f"{k:.1f}": {"T": t_path[k], "provenance": rungs[k]["state"]} for k in GRID
        },
        "kappa_star": kappa,
        "selected_coupling": {
            "path": str(rel), "certificate": certificate,
            "provenance": rungs[kappa]["state"], "T_recomputed_fsum": t_recomputed,
            "shape": list(shape), "nnz": int(coupling.values.size),
        },
        "atom_axis": {
            "identity_map": "SAME_CANONICAL_ATOM_ID_IN_TARGET_INVENTORY",
            "source_count": shape[0], "target_count": shape[1],
            "target_role_defined_but_zero_mass_count": role_zero_mass,
        },
        "item_axis": item_axis(root, lens),
        "target_eligibility": "ROLE_DEFINED_TARGET_AND_SELECTOR_DEFINED (random draws from the native selector's usable universe)",
        "native_selector": {**native_meta, "scores_npz": {"path": str(score_path.relative_to(root))}},
        "identity_selection": {"state": identity.state, "eligible_count": identity.eligible_count, "sources": [inputs["source_ids"][r] for r in identity.sources], "q_id": list(identity.scores)},
        "split_selection": {"state": split.state, "eligible_count": split.eligible_count, "sources": [inputs["source_ids"][r] for r in split.sources], "q_split": list(split.scores)},
        "cases": cases,
        "typed_unavailable_slots": typed_slots,
        "stability_diagnostic_row_support_by_rung": stability_diagnostic(root, rungs, sources, inputs, shape),
        "model_dtype": MODEL_DTYPE,
    }
    write_immutable_json(out_json, document)
    print(f"WROTE {out_json}")
    return out_json


QUAL_DIR = Path("results/sec5_prediction/target_sets/examples")


def qualitative_exemplars(root: Path, cells: dict) -> dict:
    """Exemplar rules, applied to the selection only (before any outcome)."""
    split, ident = [], []
    for key, entry in cells.items():
        document = json.loads((root / entry["path"]).read_text())
        for case in document["cases"]:
            if case["state"] != sel.DEFINED:
                continue
            if case["design"] == "E5-S":
                split.append({"case_id": case["case_id"], "cell": key, "q_split": case["q_split"], "k_r": case["k_r"]})
            else:
                ident.append({"case_id": case["case_id"], "cell": key, "q_id": case["q_id"],
                              "functional_equals_identity": case["functional_equals_identity"]})
    split.sort(key=lambda r: (-r["q_split"], r["case_id"].encode()))
    ident.sort(key=lambda r: (-r["q_id"], r["case_id"].encode()))
    result = {
        "E5-S": {
            "rule": "max q_split among DEFINED E5-S cases across all eight cells; exact ties by case ID (UTF-8 bytes)",
            "arms": ["functional", "native", "random"],
            "identity_reference_row": "only if an E5-I identity arm exists for that exact source (E5-I and E5-S sources are disjoint by construction, so none)",
            "item_order": "held-out items ranked by source exact effect (fixed at render time from the source vector only)",
            "choice": split[0] if split else None, "runner_up": split[1] if len(split) > 1 else None, "candidates": split,
        },
        "E5-I": {
            "rule": "max q_id among DEFINED E5-I cases across all eight cells; exact ties by case ID (UTF-8 bytes)",
            "choice": ident[0] if ident else None, "runner_up": ident[1] if len(ident) > 1 else None, "candidates": ident,
        },
    }
    for name, design in (("fig_e5s_qual", "E5-S"), ("fig_e5i_qual", "E5-I")):
        if PROFILE["role"] == "SENSITIVITY":
            continue
        write_immutable_json(root / QUAL_DIR / f"{name}.selection.json", {
            "figure": name,
            "source": f"{OUT}/selection.json (qualitative_exemplars)",
            **result[design],
        })
    return result


def seal(root: Path) -> None:
    cells = {}
    for edge_id, lens, level in all_cells():
        path = root / OUT / "selection" / f"{label(edge_id, lens, level)}.json"
        if not path.is_file():
            raise RuntimeError(f"E5IS_SEAL_MISSING_CELL:{path}")
        document = json.loads(path.read_text())
        meta = document["native_selector"]["model_dtype"]
        dtypes = [meta["base"][0], meta["sft"][0]] if level == "weight" else [meta[0]]
        if level == "activation":
            with np.load(root / document["native_selector"]["source_feature_cache"]["path"], allow_pickle=False) as archive:
                dtypes.append(json.loads(str(archive["metadata"].item()))["producer_runtime"]["model_dtype"])
        if document.get("model_dtype") != MODEL_DTYPE or any(d != MODEL_DTYPE for d in dtypes):
            raise RuntimeError(f"INVALID_REGISTERED_DTYPE_MISMATCH:{path}")
        cells[cell_key(edge_id, lens, level)] = {
            "model_dtype_verified": {"cell": document["model_dtype"], "selector_forwards": dtypes},
            "path": str(path.relative_to(root)),
            "kappa_star": document["kappa_star"],
            "identity_state": document["identity_selection"]["state"],
            "split_state": document["split_selection"]["state"],
            "case_states": {c["case_id"]: c["state"] for c in document["cases"]},
            "typed_unavailable_slots": document["typed_unavailable_slots"],
            "native_scores_npz": document["native_selector"]["scores_npz"],
        }
    summary = {
        "schema": "e5-is-l1-tv-minimal-selection-summary/v1",
        "profile": dict(PROFILE),
        "design_rules": ("R12: E5-I q_id-quartile stratified top-1 per quartile; E5-S adds singleton identity arm (B_eval also min over C_id)" if PROFILE["design"] == "r12" else "spec 2026-09-23 original rules (superseded by R12)"),
        "designs": {
            "E5-I": {"arms": list(sel.IDENTITY_ARMS), "cases_per_cell": sel.CASES_PER_DESIGN, "common_amount": "min(B_r, M1 of the four frozen singleton targets)"},
            "E5-S": {"arms": list(sel.SPLIT_ARMS_R12 if PROFILE["design"] == "r12" else sel.SPLIT_ARMS), "cases_per_cell": sel.CASES_PER_DESIGN, "support": "Functional 95%-flow prefix; native/random top-k_r", "common_amount": "min(B_r95, C_F, C_native, C_random)", "allocation": "TARGET_MASS_PROPORTIONAL_EQUAL_FRACTIONAL_DOSE_PER_ARM"},
        },
        "native_selector_by_level": {"weight": "native weight-slice signed cosine", "activation": "centered linear CKA"},
        "model_dtype": MODEL_DTYPE,
        "primary_metric": "normalized_squared_l2",
        "diagnostic_metrics": ["normalized_l1", "signed_role_tv", "signed_cosine"],
        "prohibited": ["COMPARATOR_POT_SOLVES", "RANK_ORDERED_CAPACITY_FILL", "PER_TARGET_FUNCTIONAL_FLOW_DOSES_AT_EVALUATION", "MINIMUM_FROBENIUS_CANONICALIZATION", "UNEQUAL_ARM_SUBSETS", "E5W_E5A_SELECTION_OR_OUTCOME_REUSE"],
        "cells": cells,
    }
    summary["qualitative_exemplars"] = qualitative_exemplars(root, cells)
    path = root / OUT / "selection.json"
    write_immutable_json(path, summary)
    print("WROTE", path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("cell")
    one.add_argument("--edge-id", choices=EDGES, required=True)
    one.add_argument("--lens", choices=LENSES, required=True)
    one.add_argument("--level", choices=LEVELS, required=True)
    one.add_argument("--device", default="cuda:0")
    one.add_argument("--dry-run", action="store_true")
    sub.add_parser("seal")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="r12")
    args = parser.parse_args(argv)
    set_profile(args.profile)
    root = args.root.resolve()
    if args.command == "cell":
        run_cell(root, args.edge_id, args.lens, args.level, device=args.device, dry_run=args.dry_run)
    else:
        seal(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
