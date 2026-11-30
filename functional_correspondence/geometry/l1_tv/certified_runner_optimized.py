"""Opt-in optimized execution around the certified runner.

It runs :func:`certified_runner.run_certified_l1_tv_transport` with the
optimized exact separator and takes the representative-independent direct
readouts from a precomputed all-kappa direct-grid sidecar.  The wrapper
changes only process-local globals while holding a lock, so the certified
runner's own source and cache semantics are untouched.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from functional_correspondence.geometry.l1_tv import certified_runner as frozen
from functional_correspondence.geometry.l1_tv.amount_role_cost import E4_KAPPAS
from functional_correspondence.geometry.l1_tv.direct_grid_optimized import (
    CUDA_DIRECT_GRID_VERSION,
)
from functional_correspondence.geometry.l1_tv.separation_optimized import (
    OPTIMIZED_VERSION,
    OptimizedCudaTVWorkspace,
    separate_complete_tv_cuda_optimized,
)


V4_SIDECAR_SCHEMA = "l1-tv-e4-direct-grid-sidecar/v2"
V4_CONFIG = {"source_block": 512, "target_block": 32768, "exact_batch": 65536}
V3_BRANCH_PARENTS = {
    0.1: None, 0.2: 0.1, 0.3: 0.1, 0.4: 0.2, 0.5: 0.3,
    0.6: 0.4, 0.7: 0.5, 0.8: 0.6, 0.9: 0.7,
}
_PATCH_LOCK = threading.RLock()


class _FrozenRunnerV4Workspace(OptimizedCudaTVWorkspace):
    """Compatibility boundary for the certified runner's workspace API."""

    def validate(self, source: Any, target: Any, *, device: str, screen_dtype: str,
                 source_block: int, target_block: int, exact_batch: int | None = None) -> None:
        super().validate(
            source, target, device=device, screen_dtype=screen_dtype,
            source_block=source_block, target_block=target_block,
            exact_batch=V4_CONFIG["exact_batch"] if exact_batch is None else exact_batch,
        )


def _regular_file(path: Path) -> None:
    info = os.lstat(path)
    if not path.is_file() or os.path.islink(path) or info.st_nlink != 1:
        raise RuntimeError("L1_TV_V4_UNSAFE_ARTIFACT_PATH")


def _atomic_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            np.savez(stream, **arrays)
            stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path); temporary = ""
    finally:
        if temporary:
            Path(temporary).unlink(missing_ok=True)


def _atomic_json(path: Path, value: Mapping[str, object]) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False); stream.write("\n")
            stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path); temporary = ""
    finally:
        if temporary:
            Path(temporary).unlink(missing_ok=True)


def _load_sidecar(path: Path, problem: frozen.L1TVCertifiedTransportInput, kappa: float) -> dict[str, object]:
    arrays_path = path.with_suffix(".npz")
    try:
        _regular_file(path); _regular_file(arrays_path)
        document = json.loads(path.read_text())
        if not isinstance(document, dict) or document.get("schema") != V4_SIDECAR_SCHEMA:
            raise ValueError
        if document.get("status") not in {"EXACT_COMPLETE_CARTESIAN_DIRECT_GRID_CUDA", "NO_DEFINED_ROLE_PAIRS_CUDA"}:
            raise ValueError
        if document.get("producer") != {"direct_grid": CUDA_DIRECT_GRID_VERSION, "optimized_separator": OPTIMIZED_VERSION}:
            raise ValueError
        points = document["points"]
        if not isinstance(points, list) or len(points) != len(E4_KAPPAS): raise ValueError
        if {value.get("kappa") for value in points if isinstance(value, dict)} != set(E4_KAPPAS): raise ValueError
        if any(not isinstance(value, dict) or set(value) != {"kappa", "source_no_partner_mass", "target_no_partner_mass", "eligible_pairs"} for value in points): raise ValueError
        if tuple(value["kappa"] for value in points) != E4_KAPPAS: raise ValueError
        point = next(value for value in points if value["kappa"] == kappa)
        with np.load(arrays_path, allow_pickle=False) as archive:
            masks = [(archive[f"source_has_{value:.1f}"], archive[f"target_has_{value:.1f}"]) for value in E4_KAPPAS]
        for left_mask, right_mask in masks:
            if left_mask.dtype != np.bool_ or right_mask.dtype != np.bool_ or not left_mask.flags.c_contiguous or not right_mask.flags.c_contiguous or left_mask.shape != problem.source_mass.shape or right_mask.shape != problem.target_mass.shape:
                raise ValueError
        if any(np.any(masks[index][0] & ~masks[index + 1][0]) or np.any(masks[index][1] & ~masks[index + 1][1]) for index in range(len(masks) - 1)): raise ValueError
        left, right = masks[E4_KAPPAS.index(kappa)]
        counts = [int(value["eligible_pairs"]) for value in points]
        defined_pairs = int(np.count_nonzero(problem.source.defined)) * int(np.count_nonzero(problem.target.defined))
        if any(type(value["eligible_pairs"]) is not int or value["eligible_pairs"] < 0 or value["eligible_pairs"] > defined_pairs for value in points) or counts != sorted(counts): raise ValueError
        if any(count > int(np.count_nonzero(left_mask & problem.source.defined)) * int(np.count_nonzero(right_mask & problem.target.defined)) for count, (left_mask, right_mask) in zip(counts, masks, strict=True)):
            raise ValueError
        if int(point["eligible_pairs"]) > int(np.count_nonzero(problem.source.defined)) * int(np.count_nonzero(problem.target.defined)):
            raise ValueError
        no_defined = document["status"] == "NO_DEFINED_ROLE_PAIRS_CUDA"
        if no_defined != (defined_pairs == 0): raise ValueError
        if no_defined and (any(counts) or any(np.any(left_mask) or np.any(right_mask) for left_mask, right_mask in masks)):
            raise ValueError
        source_mass = float(problem.source_mass[~left].sum()); target_mass = float(problem.target_mass[~right].sum())
        if any(type(value[name]) not in {int, float} or isinstance(value[name], bool) or not np.isfinite(float(value[name])) for value in points for name in ("source_no_partner_mass", "target_no_partner_mass")): raise ValueError
        if float(point["source_no_partner_mass"]) != source_mass or float(point["target_no_partner_mass"]) != target_mass: raise ValueError
    except (OSError, KeyError, StopIteration, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError("L1_TV_V4_DIRECT_GRID_SIDECAR_INVALID") from exc
    return {"claim_scope": "REPRESENTATIVE_INDEPENDENT_FROM_M_K_KAPPA", "source_no_partner_mass": source_mass,
            "target_no_partner_mass": target_mass, "eligible_pairs": int(point["eligible_pairs"])}


def run_certified_l1_tv_transport_v4(
    problem: frozen.L1TVCertifiedTransportInput, *, options: frozen.L1TVCertifiedRunnerOptions,
    output_dir: Path, sidecar: Path, warm_start: Path | None = None,
    workspace: OptimizedCudaTVWorkspace | None = None,
) -> frozen.PinnedCoupling:
    """Run the optimized path via the certified runner after full sidecar validation."""
    if {"source_block": options.source_block, "target_block": options.target_block, "exact_batch": options.exact_batch} != V4_CONFIG:
        raise RuntimeError("L1_TV_V4_ENGINEERING_CONFIG_MISMATCH")
    side = _load_sidecar(sidecar, problem, options.kappa)
    cuda = workspace or _FrozenRunnerV4Workspace.create(problem.source, problem.target, device=f"cuda:{options.gpu}", screen_dtype=options.screen_dtype, **V4_CONFIG)
    cuda.validate(problem.source, problem.target, device=f"cuda:{options.gpu}", screen_dtype=options.screen_dtype, **V4_CONFIG)
    def direct(_problem: object, _options: object, _workspace: object) -> dict[str, object]: return side
    if os.environ.get("L1_TV_V4_ISOLATED_WORKER") != "1":
        raise RuntimeError("L1_TV_V4_SUBPROCESS_ISOLATION_REQUIRED")
    if warm_start is not None and V3_BRANCH_PARENTS.get(float(options.kappa)) != options.warm_start_parent_kappa:
        raise RuntimeError("L1_TV_V4_WARM_START_TOPOLOGY_MISMATCH")
    with _PATCH_LOCK:
        previous_separator, previous_workspace, previous_direct = frozen.separate_complete_tv_cuda, frozen.CudaTVWorkspace, frozen._direct_role_incompatibility
        try:
            frozen.separate_complete_tv_cuda = separate_complete_tv_cuda_optimized
            frozen.CudaTVWorkspace = _FrozenRunnerV4Workspace
            frozen._direct_role_incompatibility = direct
            return frozen.run_certified_l1_tv_transport(problem, options=options, output_dir=output_dir, warm_start=warm_start, workspace=cuda)
        finally:
            frozen.separate_complete_tv_cuda, frozen.CudaTVWorkspace, frozen._direct_role_incompatibility = previous_separator, previous_workspace, previous_direct
