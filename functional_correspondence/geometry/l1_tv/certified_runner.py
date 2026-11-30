"""Reusable certified full-Cartesian L1-TV transport runner.

The working edge set is deliberately only an execution device.  Every round
uses :func:`separate_complete_tv_cuda` over the complete defined Cartesian
product and the final acceptance decision is the existing exact global-LP-gap
certificate.  The first accepted feasible primal is immutably pinned; nothing
in this module claims that that primal is the unique optimum.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np

from functional_correspondence.correspondence import global_lp_gap as gap
from functional_correspondence.geometry.l1_tv.kept_coupling import KEPT_PAYLOAD, KEPT_WORKING_SET
from functional_correspondence.geometry.l1_tv.amount_role_cost import (
    REPRESENTATIVE_SCOPE,
    normalize_endpoint_mass,
)
from functional_correspondence.geometry.l1_tv.separation import (
    CUDA_VERSION,
    CudaTVWorkspace,
    CompactL1TVFactors,
    separate_complete_tv_cuda,
)
from functional_correspondence.correspondence.pinned_coupling import (
    PinnedCoupling,
    certificate_path,
    load_pinned_coupling,
    pin_certified_coupling,
)


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = ""
    finally:
        if temporary:
            Path(temporary).unlink(missing_ok=True)


def _atomic_npz(path: Path, **arrays: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            np.savez(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = ""
    finally:
        if temporary:
            Path(temporary).unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class L1TVCertifiedRunnerOptions:
    """Engineering choices recorded with every result, never a scientific filter."""

    kappa: float
    gpu: int
    cupdlpx_call_seconds: float = 600.0
    cupdlpx_working_tolerance: float = 1e-10
    maximum_outer_rounds: int | None = 12
    cell_wall_seconds: float | None = 72000.0
    maximum_added_per_source: int = 16
    source_block: int = 128
    target_block: int = 8192
    exact_batch: int = 65536
    screen_dtype: Literal["float32", "float64"] = "float32"
    # Defaults are the settings of the section 2 couplings.  Other callers must state
    # their own settings explicitly rather than inheriting an ambient
    # ``E4_ACCEPT_SCALED_GAP`` setting.
    global_gap_tolerance: Literal["1e-5", "1e-6"] = "1e-5"
    solver_policy: Literal["e4_cupdlpx_only", "d1_cupdlpx_then_pot"] = "e4_cupdlpx_only"
    pot_initial_iteration_budget: int | None = None
    # A branch scheduler must name the pinned parent rung it proposes from.
    # This is absent for the cold .1 root and is recorded with every child
    # representative; it is not a new optimization criterion.
    warm_start_parent_kappa: float | None = None


@dataclass(frozen=True, slots=True)
class L1TVCertifiedTransportInput:
    """Normalized factors and masses for one endpoint pairing."""

    source: CompactL1TVFactors
    target: CompactL1TVFactors
    source_mass: np.ndarray
    target_mass: np.ndarray


def signed_factors_and_mass(
    item_by_atom_effects: np.ndarray,
) -> tuple[CompactL1TVFactors, np.ndarray]:
    """One shared L1 amount/role reduction for the section 2 couplings and other callers."""

    factors = CompactL1TVFactors.from_signed_effects(item_by_atom_effects)
    return factors, normalize_endpoint_mass(factors.totals / item_by_atom_effects.shape[0])


def nonnegative_factors_and_mass(
    item_by_atom_values: np.ndarray,
) -> tuple[CompactL1TVFactors, np.ndarray]:
    """Representation geometry with the same amount normalizer as the functional couplings."""

    factors = CompactL1TVFactors.from_nonnegative(item_by_atom_values)
    return factors, normalize_endpoint_mass(factors.totals / item_by_atom_values.shape[0])


def _validate_input(
    problem: L1TVCertifiedTransportInput,
    options: L1TVCertifiedRunnerOptions,
) -> None:
    source, target = problem.source, problem.target
    if (
        source.kind != target.kind
        or source.profiles.shape[1] != target.profiles.shape[1]
        or problem.source_mass.shape != (source.profiles.shape[0],)
        or problem.target_mass.shape != (target.profiles.shape[0],)
        or not np.all(np.isfinite(problem.source_mass))
        or not np.all(np.isfinite(problem.target_mass))
        or np.any(problem.source_mass < 0)
        or np.any(problem.target_mass < 0)
        or not (0.0 < options.kappa < 1.0)
        or min(
            options.cupdlpx_call_seconds,
            options.cupdlpx_working_tolerance,
            options.maximum_added_per_source,
            options.source_block,
            options.target_block,
            options.exact_batch,
        )
        <= 0
        or (options.cell_wall_seconds is not None and options.cell_wall_seconds <= 0)
        or (options.maximum_outer_rounds is not None and options.maximum_outer_rounds <= 0)
    ):
        raise ValueError("INVALID_L1_TV_CERTIFIED_TRANSPORT_INPUT")
    source_total = abs(float(np.sum(problem.source_mass)) - 1.0)
    target_total = abs(float(np.sum(problem.target_mass)) - 1.0)
    if source_total > 1e-12 or target_total > 1e-12:
        raise ValueError("L1_TV_ENDPOINT_MASS_NOT_NORMALIZED")
    if gap.TOLERANCE != options.global_gap_tolerance:
        raise ValueError("L1_TV_GLOBAL_GAP_TOLERANCE_PROCESS_MISMATCH")
    if options.solver_policy == "e4_cupdlpx_only":
        if (
            options.cupdlpx_call_seconds != 600.0
            or options.cupdlpx_working_tolerance != 1e-10
            or options.maximum_outer_rounds != 12
            or options.cell_wall_seconds != 72000.0
            or options.global_gap_tolerance != "1e-5"
            or options.pot_initial_iteration_budget is not None
        ):
            raise ValueError("L1_TV_FROZEN_E4_EXECUTION_POLICY_MISMATCH")
    elif options.solver_policy == "d1_cupdlpx_then_pot":
        if (
            options.cupdlpx_call_seconds != 300.0
            or options.cupdlpx_working_tolerance != 1e-6
            or options.global_gap_tolerance != "1e-6"
            or options.pot_initial_iteration_budget != 1_000_000
            or options.maximum_outer_rounds is not None
            or options.cell_wall_seconds is not None
        ):
            raise ValueError("L1_TV_FROZEN_D1_EXECUTION_POLICY_MISMATCH")
    else:
        raise ValueError("L1_TV_UNKNOWN_SOLVER_POLICY")


def _load_existing_if_pinned(
    payload: Path,
    *,
    kappa: float,
    source_mass: np.ndarray,
    target_mass: np.ndarray,
    registered_tolerance: float,
) -> PinnedCoupling | None:
    if not payload.exists() and not certificate_path(payload).exists():
        return None
    pinned = load_pinned_coupling(
        payload,
        source_mass=source_mass,
        target_mass=target_mass,
        registered_tolerance=registered_tolerance,
    )
    certificate = pinned.record["certificate"]
    if (
        float(pinned.record.get("kappa", -1.0)) != float(kappa)
        or certificate.get("exact_tv_scanner") != CUDA_VERSION
        or certificate.get("policy_id") != gap.POLICY
    ):
        raise RuntimeError("L1_TV_PINNED_PAYLOAD_STATIC_IDENTITY_MISMATCH")
    return pinned


def _merge_edges(
    rows: np.ndarray,
    columns: np.ndarray,
    flow: np.ndarray,
    add_rows: np.ndarray,
    add_columns: np.ndarray,
    target_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact coordinate union; prior feasible flow is retained on old edges only."""

    old_keys = rows.astype(np.int64) * np.int64(target_count) + columns
    new_keys = add_rows.astype(np.int64) * np.int64(target_count) + add_columns
    keys = np.unique(np.concatenate((old_keys, new_keys)))
    next_rows, next_columns = np.divmod(keys, target_count)
    next_flow = np.zeros(keys.size, dtype=np.float64)
    if old_keys.size:
        positions = np.searchsorted(keys, old_keys)
        next_flow[positions] = flow
    return next_rows.astype(np.int64), next_columns.astype(np.int64), next_flow


def _working_costs(
    source: CompactL1TVFactors, target: CompactL1TVFactors, rows: np.ndarray, columns: np.ndarray
) -> np.ndarray:
    if not len(rows):
        return np.empty(0, dtype=np.float64)
    costs = source.exact_costs(target, rows, columns, batch_size=65536)
    if np.any(costs >= 1.0):
        raise RuntimeError("L1_TV_WORKING_EDGE_OUTSIDE_DEFINED_ROLE_UNIVERSE")
    return costs


def _save_working(
    path: Path,
    *,
    rows: np.ndarray,
    columns: np.ndarray,
    flow: np.ndarray,
    f: np.ndarray,
    g: np.ndarray,
    round_index: int,
    kappa: float,
) -> None:
    _atomic_npz(
        path,
        kappa=np.asarray(kappa, dtype=np.float64),
        rows=rows.astype(np.int64, copy=False),
        columns=columns.astype(np.int64, copy=False),
        flow=flow.astype(np.float64, copy=False),
        f=f.astype(np.float64, copy=False),
        g=g.astype(np.float64, copy=False),
        round_index=np.asarray(round_index, dtype=np.int64),
    )


def _load_working(
    path: Path,
    *,
    kappa: float,
    source_count: int,
    target_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    with np.load(path, allow_pickle=False) as archive:
        if "kappa" not in archive.files or float(archive["kappa"]) != float(kappa):
            raise RuntimeError("L1_TV_WORKING_STATE_IDENTITY_MISMATCH")
        rows = np.asarray(archive["rows"], dtype=np.int64)
        columns = np.asarray(archive["columns"], dtype=np.int64)
        flow = np.asarray(archive["flow"], dtype=np.float64)
        f = np.asarray(archive["f"], dtype=np.float64)
        g = np.asarray(archive["g"], dtype=np.float64)
        round_index = int(archive["round_index"])
    keys = rows * np.int64(target_count) + columns
    if (
        rows.ndim != 1
        or rows.shape != columns.shape
        or rows.shape != flow.shape
        or f.shape != (source_count,)
        or g.shape != (target_count,)
        or np.any(rows < 0)
        or np.any(rows >= source_count)
        or np.any(columns < 0)
        or np.any(columns >= target_count)
        or np.unique(keys).size != keys.size
        or not all(np.isfinite(item).all() for item in (flow, f, g))
        or np.any(flow < 0)
        or np.any(f < 0)
        or np.any(g < 0)
    ):
        raise RuntimeError("L1_TV_RUNNING_CELL_WORKING_SET_INVALID")
    return rows, columns, flow, f, g, round_index


def _seed_working_set(
    problem: L1TVCertifiedTransportInput,
    options: L1TVCertifiedRunnerOptions,
    workspace: CudaTVWorkspace,
) -> tuple[np.ndarray, np.ndarray]:
    """Complete-universe cold seed: top exact positive-benefit edges per row."""

    scan = separate_complete_tv_cuda(
        problem.source,
        problem.target,
        np.zeros(len(problem.source_mass)),
        np.zeros(len(problem.target_mass)),
        kappa=options.kappa,
        working_rows=np.empty(0, dtype=np.int64),
        working_columns=np.empty(0, dtype=np.int64),
        source_block=options.source_block,
        target_block=options.target_block,
        exact_batch=options.exact_batch,
        device=f"cuda:{options.gpu}",
        maximum_added_per_source=options.maximum_added_per_source,
        screen_dtype=options.screen_dtype,
        workspace=workspace,
    )
    gap.check_coverage(scan, len(problem.source_mass), len(problem.target_mass), 0)
    return scan.rows.astype(np.int64, copy=False), scan.columns.astype(np.int64, copy=False)


def _cupdlpx_solver(options: L1TVCertifiedRunnerOptions, out: Path):
    # Kept as a local import: image-model callers can import this runner
    # without importing a script module until they actually execute a solve.
    from experiments.method.solve_lp_cupdlpx import RemoteCUPDLPx

    out.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(
        cupdlpx_time_limit=options.cupdlpx_call_seconds,
        cupdlpx_working_tolerance=options.cupdlpx_working_tolerance,
        local_gpu_index=options.gpu,
    )
    return RemoteCUPDLPx(args, out)


def _pot_flow_vector(
    rows: np.ndarray,
    columns: np.ndarray,
    source_count: int,
    target_count: int,
    returned_rows: object,
    returned_columns: object,
    returned_values: object,
) -> np.ndarray:
    """Align POT's sparse augmented result to the registered real-edge order."""

    returned_rows = np.asarray(returned_rows, dtype=np.uint64)
    returned_columns = np.asarray(returned_columns, dtype=np.uint64)
    returned_values = np.asarray(returned_values, dtype=np.float64)
    real_mask = (returned_rows < source_count) & (returned_columns < target_count)
    returned_rows, returned_columns, returned_values = (
        returned_rows[real_mask],
        returned_columns[real_mask],
        returned_values[real_mask],
    )
    keys = rows.astype(np.uint64) * np.uint64(target_count) + columns.astype(np.uint64)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    got_keys = returned_rows * np.uint64(target_count) + returned_columns
    locations = np.searchsorted(sorted_keys, got_keys)
    valid = locations < len(sorted_keys)
    valid[valid] &= sorted_keys[locations[valid]] == got_keys[valid]
    if not np.all(valid):
        raise RuntimeError("D1_POT_RETURNED_UNREGISTERED_REAL_EDGE")
    flow = np.zeros(len(rows), dtype=np.float64)
    flow[order[locations]] = returned_values
    return flow


def _pot_sparse_partial_fallback(
    source_mass: np.ndarray,
    target_mass: np.ndarray,
    rows: np.ndarray,
    columns: np.ndarray,
    costs: np.ndarray,
    *,
    kappa: float,
    initial_budget: int,
    on_restart: Callable[[np.ndarray, np.ndarray], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """The image-model no-HiGHS dummy-balanced POT fallback with doubled restarts.

    It solves exactly the same real-edge capacity LP as cuPDLPx.  A POT
    iteration limit never becomes acceptance: the returned dual is persisted
    through ``on_restart`` and the identical problem restarts at twice the
    budget.  Global acceptance remains the outer complete-Cartesian LP gate.
    """

    try:
        from ot.lp.emd_wrap import check_result, emd_c_sparse
    except (ImportError, ModuleNotFoundError) as error:
        raise RuntimeError("D1_POT_SPARSE_BACKEND_UNAVAILABLE") from error
    n, m = len(source_mass), len(target_mass)
    dummy_source, dummy_target = n, m
    augmented_source = np.ascontiguousarray(np.concatenate((source_mass, [float(target_mass.sum())])))
    augmented_target = np.ascontiguousarray(np.concatenate((target_mass, [float(source_mass.sum())])))
    augmented_rows = np.ascontiguousarray(
        np.concatenate(
            (
                rows.astype(np.uint64),
                np.arange(n, dtype=np.uint64),
                np.full(m, dummy_source, dtype=np.uint64),
                np.asarray([dummy_source], dtype=np.uint64),
            )
        )
    )
    augmented_columns = np.ascontiguousarray(
        np.concatenate(
            (
                columns.astype(np.uint64),
                np.full(n, dummy_target, dtype=np.uint64),
                np.arange(m, dtype=np.uint64),
                np.asarray([dummy_target], dtype=np.uint64),
            )
        )
    )
    augmented_costs = np.ascontiguousarray(
        np.concatenate((costs, np.full(n + m, kappa / 2.0), np.asarray([0.0]))), dtype=np.float64
    )
    alpha_seed: np.ndarray | None = None
    beta_seed: np.ndarray | None = None
    budget = initial_budget
    attempts: list[dict[str, object]] = []
    while True:
        started = time.monotonic()
        result = emd_c_sparse(
            augmented_source,
            augmented_target,
            augmented_rows,
            augmented_columns,
            augmented_costs,
            max_iter=budget,
            alpha_init=alpha_seed,
            beta_init=beta_seed,
        )
        flow_rows, flow_columns, flow_values, _minimum, alpha_raw, beta_raw, result_code = result
        alpha_result = np.asarray(alpha_raw, dtype=np.float64)
        beta_result = np.asarray(beta_raw, dtype=np.float64)
        real = _pot_flow_vector(
            rows,
            columns,
            n,
            m,
            np.asarray(flow_rows, dtype=np.uint64),
            np.asarray(flow_columns, dtype=np.uint64),
            np.asarray(flow_values, dtype=np.float64),
        )
        if (
            alpha_result.shape != (n + 1,)
            or beta_result.shape != (m + 1,)
            or not np.all(np.isfinite(alpha_result))
            or not np.all(np.isfinite(beta_result))
        ):
            raise RuntimeError("D1_POT_SPARSE_FALLBACK_INVALID_PRIMAL_OR_DUAL")
        with np.errstate(over="ignore", invalid="ignore"):
            source_dual = kappa / 2.0 - alpha_result[:n] - beta_result[dummy_target]
            target_dual = kappa / 2.0 - alpha_result[dummy_source] - beta_result[:m]
            dual = np.concatenate(
                (np.maximum(source_dual, 0.0), np.maximum(target_dual, 0.0))
            )
        converted_duals_finite = bool(
            np.all(np.isfinite(source_dual)) and np.all(np.isfinite(target_dual))
        )
        attempts.append(
            {
                "iteration_budget": budget,
                "result_code": int(result_code),
                "seconds": time.monotonic() - started,
            }
        )
        if int(result_code) == 3:
            # POT exposes potentials at its iteration limit, but they are not
            # a resumable simplex basis and need not be a feasible packing
            # dual.  Persist exactly the outward-repaired packing bound and
            # convert that bound back into the canonical dummy-balanced seed
            # for the doubled-budget solve.  Reusing ``alpha_raw``/``beta_raw``
            # here caused reproducible invalid duals after a nominally optimal
            # retry on large components.
            if not converted_duals_finite or not np.all(np.isfinite(dual)):
                raise RuntimeError("D1_POT_SPARSE_FALLBACK_NONFINITE_RESTART_DUAL")
            source_dual, target_dual = gap.repair_working_dual(
                dual[:n], dual[n:], rows, columns, kappa - costs
            )
            dual = np.concatenate((source_dual, target_dual))
            if not np.all(np.isfinite(dual)):
                raise RuntimeError("D1_POT_SPARSE_FALLBACK_NONFINITE_RESTART_DUAL")
            with np.errstate(over="ignore", invalid="ignore"):
                alpha_seed = np.ascontiguousarray(
                    np.concatenate((kappa / 2.0 - source_dual, [0.0])), dtype=np.float64
                )
                beta_seed = np.ascontiguousarray(
                    np.concatenate((kappa / 2.0 - target_dual, [0.0])), dtype=np.float64
                )
            if not np.all(np.isfinite(alpha_seed)) or not np.all(np.isfinite(beta_seed)):
                raise RuntimeError("D1_POT_SPARSE_FALLBACK_NONFINITE_RESTART_DUAL")
            if not np.all(np.isfinite(real)):
                raise RuntimeError("D1_POT_SPARSE_FALLBACK_INVALID_PRIMAL_OR_DUAL")
            if on_restart is not None:
                on_restart(real, dual)
            budget *= 2
            continue
        if check_result(result_code) is not None:
            raise RuntimeError("D1_POT_SPARSE_FALLBACK_DID_NOT_TERMINATE_OPTIMALLY")
        if (
            not converted_duals_finite
            or not np.all(np.isfinite(real))
            or not np.all(np.isfinite(dual))
            or np.any(real < 0.0)
            or np.any(source_dual < -1e-6)
            or np.any(target_dual < -1e-6)
        ):
            raise RuntimeError("D1_POT_SPARSE_FALLBACK_INVALID_PRIMAL_OR_DUAL")
        return real, dual, {
            "working_solver_status": "D1_POT_SPARSE_DUMMY_BALANCED_OPTIMAL",
            "pot_attempts": attempts,
            "hiGHS_fallback": "DISABLED",
        }


def _direct_role_incompatibility(
    problem: L1TVCertifiedTransportInput,
    options: L1TVCertifiedRunnerOptions,
    workspace: CudaTVWorkspace,
) -> dict[str, float | int | str]:
    """Representative-independent N0/N1 from M, K, kappa only.

    The scan emits eligible pairs transiently to two boolean masks; it never
    introduces a second candidate universe or retains the full edge product.
    """

    source_has = np.zeros(len(problem.source_mass), dtype=bool)
    target_has = np.zeros(len(problem.target_mass), dtype=bool)

    def consume(rows: np.ndarray, columns: np.ndarray, _costs: np.ndarray) -> None:
        source_has[rows] = True
        target_has[columns] = True

    from functional_correspondence.geometry.l1_tv.separation import scan_complete_tv_cuda

    scan = scan_complete_tv_cuda(
        problem.source,
        problem.target,
        kappa=options.kappa,
        consumer=consume,
        source_block=options.source_block,
        target_block=options.target_block,
        exact_batch=options.exact_batch,
        device=f"cuda:{options.gpu}",
        screen_dtype=options.screen_dtype,
        workspace=workspace,
    )
    return {
        "claim_scope": "REPRESENTATIVE_INDEPENDENT_FROM_M_K_KAPPA",
        "source_no_partner_mass": float(problem.source_mass[~source_has].sum()),
        "target_no_partner_mass": float(problem.target_mass[~target_has].sum()),
        "eligible_pairs": int(scan.eligible_pairs),
    }


def _completed_post_pin_readout(
    output_dir: Path,
    *,
    kappa: float,
    warm_start_parent: dict[str, object] | None,
) -> bool:
    """True only when the post-pin direct diagnostics are durably complete."""

    try:
        readout = json.loads((output_dir / "readout.json").read_text(encoding="utf-8"))
        state = json.loads((output_dir / "state.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    direct = readout.get("representative_independent")
    return bool(
        readout.get("schema") == "l1-tv-e4-transport-readout/v1"
        and readout.get("claim_scope") == REPRESENTATIVE_SCOPE
        and readout.get("warm_start_parent") == warm_start_parent
        and isinstance(direct, dict)
        and direct.get("claim_scope") == "REPRESENTATIVE_INDEPENDENT_FROM_M_K_KAPPA"
        and state.get("schema") == "l1-tv-certified-transport-state/v1"
        and state.get("state") == "CERTIFIED_PINNED"
        and float(state.get("kappa", -1.0)) == float(kappa)
        and state.get("warm_start_parent") == warm_start_parent
    )


def _validate_current_rung_state(
    state_path: Path,
    *,
    kappa: float,
    warm_start_parent: dict[str, object] | None,
) -> None:
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError("L1_TV_RUNNING_CELL_STATE_INVALID") from error
    if (
        state.get("schema") != "l1-tv-certified-transport-state/v1"
        or state.get("state") not in {"RUNNING", "UNCERTIFIED_RESUMABLE"}
        or float(state.get("kappa", -1.0)) != float(kappa)
        or state.get("warm_start_parent") != warm_start_parent
    ):
        raise RuntimeError("L1_TV_RUNNING_CELL_STATE_INVALID")


def run_certified_l1_tv_transport(
    problem: L1TVCertifiedTransportInput,
    *,
    options: L1TVCertifiedRunnerOptions,
    output_dir: Path,
    warm_start: Path | None = None,
    workspace: CudaTVWorkspace | None = None,
) -> PinnedCoupling:
    """Certify and pin one L1-TV coupling on the complete Cartesian universe.

    ``warm_start`` may name a prior lower-kappa rung's durable working state:
    ``certified_working_set.npz`` of a certified rung, or ``kept_working_set.npz``
    of a rung that stopped within the policy without a certificate (its last
    repaired proposal, ``kept_coupling.py``).  The warm start only seeds the
    working graph; this rung's certificate is checked on the complete Cartesian
    universe either way.  A current incomplete state is resumed only from its own
    saved state, never reseeded; callers enforce the path-level donor policy.
    """

    _validate_input(problem, options)
    # The outward float32 Hellinger interval is qualified only for IEEE-style
    # highest-precision GEMM with TF32 disabled.  Set it here rather than
    # relying on a process-global launcher default, then let the scanner
    # independently verify that setting before every complete scan.
    if options.screen_dtype == "float32":
        import torch

        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = output_dir / "pinned_coupling.npz"
    warm_start_parent: dict[str, object] | None = None
    branch_bound = options.solver_policy == "e4_cupdlpx_only"
    if warm_start is None:
        if options.warm_start_parent_kappa is not None:
            raise RuntimeError("L1_TV_WARM_START_PARENT_WITHOUT_WORKING_STATE")
    else:
        parent_kappa = options.warm_start_parent_kappa
        if branch_bound and (
            parent_kappa is None
            or not np.isfinite(parent_kappa)
            or float(parent_kappa) >= float(options.kappa)
            or warm_start.name not in {"certified_working_set.npz", KEPT_WORKING_SET}
            or warm_start.parent.name != f"kappa-{float(parent_kappa):.1f}"
        ):
            raise RuntimeError("L1_TV_WARM_START_PARENT_KAPPA_MISMATCH")
        if branch_bound and warm_start.name == KEPT_WORKING_SET:
            if not (warm_start.is_file() and (warm_start.parent / KEPT_PAYLOAD).is_file()):
                raise RuntimeError("L1_TV_WARM_START_PARENT_NOT_KEPT")
            warm_start_parent = {"kappa": float(parent_kappa), "threshold_certified": False}
        elif branch_bound:
            parent = _load_existing_if_pinned(
                warm_start.parent / "pinned_coupling.npz",
                kappa=float(parent_kappa),
                source_mass=problem.source_mass,
                target_mass=problem.target_mass,
                registered_tolerance=float(options.global_gap_tolerance),
            )
            if parent is None or not warm_start.is_file():
                raise RuntimeError("L1_TV_WARM_START_PARENT_NOT_CERTIFIED")
            warm_start_parent = {"kappa": float(parent_kappa)}
    existing = _load_existing_if_pinned(
        payload,
        kappa=options.kappa,
        source_mass=problem.source_mass,
        target_mass=problem.target_mass,
        registered_tolerance=float(options.global_gap_tolerance),
    )
    device = f"cuda:{options.gpu}"
    if existing is not None and _completed_post_pin_readout(
        output_dir,
        kappa=options.kappa,
        warm_start_parent=warm_start_parent,
    ):
        return existing
    if workspace is None:
        workspace = CudaTVWorkspace.create(
            problem.source,
            problem.target,
            device=device,
            screen_dtype=options.screen_dtype,
            source_block=options.source_block,
            target_block=options.target_block,
        )
    else:
        workspace.validate(
            problem.source,
            problem.target,
            device=device,
            screen_dtype=options.screen_dtype,
            source_block=options.source_block,
            target_block=options.target_block,
        )

    # Pinning precedes the representative-independent N0/N1 scan so a process
    # interruption can leave a valid coupling without a completed rung.  A
    # cache/resume must finish that scan and state transition, never turn the
    # partial post-pin state into an apparently successful cache hit.
    if existing is not None:
        direct = _direct_role_incompatibility(problem, options, workspace)
        _atomic_json(
            output_dir / "readout.json",
            {
                "schema": "l1-tv-e4-transport-readout/v1",
                "claim_scope": REPRESENTATIVE_SCOPE,
                "transported_mass": float(np.sum(existing.coupling.values)),
                "representative_independent": direct,
                "warm_start_parent": warm_start_parent,
            },
        )
        _atomic_json(
            output_dir / "state.json",
            {
                "schema": "l1-tv-certified-transport-state/v1",
                "kappa": options.kappa,
                "state": "CERTIFIED_PINNED",
                "claim_scope": REPRESENTATIVE_SCOPE,
                "warm_start_parent": warm_start_parent,
            },
        )
        (output_dir / "running_working_set.npz").unlink(missing_ok=True)
        return existing

    running_path = output_dir / "running_working_set.npz"
    state_path = output_dir / "state.json"
    if running_path.exists():
        _validate_current_rung_state(
            state_path,
            kappa=options.kappa,
            warm_start_parent=warm_start_parent,
        )
        rows, columns, flow, f, g, start_round = _load_working(
            running_path,
            kappa=options.kappa,
            source_count=len(problem.source_mass),
            target_count=len(problem.target_mass),
        )
        resume_mode = "CURRENT_RUNG_RESUME_NO_RESEED"
    elif warm_start is not None:
        parent_state_kappa = (
            float(options.warm_start_parent_kappa)
            if branch_bound
            else float(json.loads((warm_start.parent / "state.json").read_text())["kappa"])
        )
        rows, columns, flow, f, g, _ = _load_working(
            warm_start,
            kappa=parent_state_kappa,
            source_count=len(problem.source_mass),
            target_count=len(problem.target_mass),
        )
        start_round = 0
        resume_mode = (
            "KEPT_LOWER_KAPPA_WARM_START" if warm_start.name == KEPT_WORKING_SET else "CERTIFIED_LOWER_KAPPA_WARM_START"
        )
    else:
        rows, columns = _seed_working_set(problem, options, workspace)
        flow = np.zeros(len(rows), dtype=np.float64)
        f = np.zeros(len(problem.source_mass), dtype=np.float64)
        g = np.zeros(len(problem.target_mass), dtype=np.float64)
        start_round = 0
        resume_mode = "COLD_COMPLETE_EXACT_ROW_WITNESS_SEED"
    _save_working(
        running_path,
        rows=rows,
        columns=columns,
        flow=flow,
        f=f,
        g=g,
        round_index=start_round,
        kappa=options.kappa,
    )
    _atomic_json(
        state_path,
        {
            "schema": "l1-tv-certified-transport-state/v1",
            "kappa": options.kappa,
            "state": "RUNNING",
            "resume_mode": resume_mode,
            "claim_scope": REPRESENTATIVE_SCOPE,
            "warm_start_parent": warm_start_parent,
            "engineering": asdict(options),
        },
    )
    started = time.monotonic()
    solver = _cupdlpx_solver(options, output_dir / "cupdlpx")
    final_report: dict[str, Any] | None = None
    n, m = len(problem.source_mass), len(problem.target_mass)

    round_index = start_round
    while True:
        if (
            options.cell_wall_seconds is not None
            and time.monotonic() - started >= options.cell_wall_seconds
        ):
            break
        costs = _working_costs(problem.source, problem.target, rows, columns)
        valid = (
            (costs < options.kappa) & problem.source.defined[rows] & problem.target.defined[columns]
        )
        if not np.all(valid):
            # Increasing-kappa path cannot invalidate a validated lower rung;
            # a current state containing an invalid edge is corrupt, not a
            # request to silently alter the working universe.
            raise RuntimeError("L1_TV_RUNNING_WORKING_EDGE_INVALID")
        benefit = options.kappa - costs
        if len(rows):
            native_flow, dual, diagnostic = solver(
                np.concatenate((problem.source_mass, problem.target_mass)),
                rows,
                columns,
                benefit,
                n,
                flow,
                np.concatenate((f, g)),
            )
            # cuPDLPx's independently audited inward repair is the saved
            # feasible primal.  Do not introduce an O(E log E) greedy
            # post-optimization pass over a potentially enormous working
            # graph; the complete global certificate is the sole gate.
            flow = gap.repair_primal(
                problem.source_mass,
                problem.target_mass,
                rows,
                columns,
                native_flow,
            )
            f, g = np.asarray(dual[:n], dtype=np.float64), np.asarray(dual[n:], dtype=np.float64)
        else:
            diagnostic = {"working_solver_status": "EMPTY_WORKING_GRAPH", "optimizer_seconds": 0.0}
            flow = np.empty(0, dtype=np.float64)
            f, g = np.zeros(n), np.zeros(m)
        scan_u, scan_v = gap.repair_working_dual(f, g, rows, columns, benefit)
        scan = separate_complete_tv_cuda(
            problem.source,
            problem.target,
            scan_u,
            scan_v,
            kappa=options.kappa,
            working_rows=rows,
            working_columns=columns,
            source_block=options.source_block,
            target_block=options.target_block,
            exact_batch=options.exact_batch,
            device=f"cuda:{options.gpu}",
            maximum_added_per_source=options.maximum_added_per_source,
            screen_dtype=options.screen_dtype,
            workspace=workspace,
        )
        gap.check_coverage(scan, n, m, len(rows))
        u, v = gap.global_dual_repair(
            scan_u, scan_v, scan, kappa=options.kappa, working_size=len(rows)
        )
        report = gap.certify(
            problem.source_mass,
            problem.target_mass,
            rows,
            columns,
            benefit,
            flow,
            u,
            v,
            scan=scan,
            scan_u=scan_u,
            scan_v=scan_v,
            kappa=options.kappa,
        )
        report.update(
            complete_exact_tv_coverage=True,
            exact_tv_scanner=CUDA_VERSION,
            scanner_status=scan.status,
            optimization_diagnostic=diagnostic,
            round_index=round_index,
            working_edges=int(len(rows)),
            support_nnz=int(np.count_nonzero(flow)),
            elapsed_seconds=time.monotonic() - started,
            engineering_working_set={
                "maximum_added_per_source": options.maximum_added_per_source,
                "source_block": options.source_block,
                "target_block": options.target_block,
                "exact_batch": options.exact_batch,
                "screen_dtype": options.screen_dtype,
                "all_omitted_edges_remain_in_complete_exact_global_bound": True,
            },
        )
        if not report["accepted"] and options.solver_policy == "d1_cupdlpx_then_pot":
            # The image-model POT fallback is deliberately invoked only after the
            # cuPDLPx proposal failed the same independent global LP gate.
            # POT receives the identical current working graph and no HiGHS
            # route exists in this branch.
            def persist_pot_restart(pot_flow: np.ndarray, pot_dual: np.ndarray) -> None:
                persisted = gap.repair_primal(
                    problem.source_mass, problem.target_mass, rows, columns, pot_flow
                )
                _save_working(
                    running_path,
                    rows=rows,
                    columns=columns,
                    flow=persisted,
                    f=np.asarray(pot_dual[:n], dtype=np.float64),
                    g=np.asarray(pot_dual[n:], dtype=np.float64),
                    round_index=round_index,
                    kappa=options.kappa,
                )

            pot_flow, pot_dual, pot_diagnostic = _pot_sparse_partial_fallback(
                problem.source_mass,
                problem.target_mass,
                rows,
                columns,
                costs,
                kappa=options.kappa,
                initial_budget=int(options.pot_initial_iteration_budget or 0),
                on_restart=persist_pot_restart,
            )
            flow = gap.repair_primal(
                problem.source_mass, problem.target_mass, rows, columns, pot_flow
            )
            f, g = np.asarray(pot_dual[:n], dtype=np.float64), np.asarray(pot_dual[n:], dtype=np.float64)
            scan_u, scan_v = gap.repair_working_dual(f, g, rows, columns, benefit)
            scan = separate_complete_tv_cuda(
                problem.source,
                problem.target,
                scan_u,
                scan_v,
                kappa=options.kappa,
                working_rows=rows,
                working_columns=columns,
                source_block=options.source_block,
                target_block=options.target_block,
                exact_batch=options.exact_batch,
                device=f"cuda:{options.gpu}",
                maximum_added_per_source=options.maximum_added_per_source,
                screen_dtype=options.screen_dtype,
                workspace=workspace,
            )
            gap.check_coverage(scan, n, m, len(rows))
            u, v = gap.global_dual_repair(
                scan_u, scan_v, scan, kappa=options.kappa, working_size=len(rows)
            )
            report = gap.certify(
                problem.source_mass,
                problem.target_mass,
                rows,
                columns,
                benefit,
                flow,
                u,
                v,
                scan=scan,
                scan_u=scan_u,
                scan_v=scan_v,
                kappa=options.kappa,
            )
            report.update(
                complete_exact_tv_coverage=True,
                exact_tv_scanner=CUDA_VERSION,
                scanner_status=scan.status,
                optimization_diagnostic=pot_diagnostic,
                round_index=round_index,
                working_edges=int(len(rows)),
                support_nnz=int(np.count_nonzero(flow)),
                elapsed_seconds=time.monotonic() - started,
                engineering_working_set={
                    "maximum_added_per_source": options.maximum_added_per_source,
                    "source_block": options.source_block,
                    "target_block": options.target_block,
                    "exact_batch": options.exact_batch,
                    "screen_dtype": options.screen_dtype,
                    "all_omitted_edges_remain_in_complete_exact_global_bound": True,
                },
            )
        evidence_path = output_dir / f"round-{round_index:02d}.json"
        _atomic_json(evidence_path, report)
        final_report = report
        if report["accepted"]:
            break
        # The working state is saved before a max-round stop too, so the last round's repaired
        # proposal is the one kept for an uncertified rung (kept_coupling.py).
        rows, columns, flow = _merge_edges(rows, columns, flow, scan.rows, scan.columns, m)
        _save_working(
            running_path,
            rows=rows,
            columns=columns,
            flow=flow,
            f=f,
            g=g,
            round_index=round_index + 1,
            kappa=options.kappa,
        )
        if (
            options.maximum_outer_rounds is not None
            and round_index + 1 >= options.maximum_outer_rounds
        ):
            break
        round_index += 1
    if final_report is None or not final_report.get("accepted"):
        _atomic_json(
            state_path,
            {
                "schema": "l1-tv-certified-transport-state/v1",
                "kappa": options.kappa,
                "state": "UNCERTIFIED_RESUMABLE",
                "resume_mode": "CURRENT_RUNG_RESUME_NO_RESEED",
                "last_report": final_report,
                "warm_start_parent": warm_start_parent,
            },
        )
        raise RuntimeError("L1_TV_CERTIFIED_TRANSPORT_UNCERTIFIED_RESUMABLE")

    solver_evidence = {
        "schema": "l1-tv-certified-transport-solver-evidence/v1",
        "cupdlpx_records": solver.records,
        "engineering": asdict(options),
        "claim_scope": REPRESENTATIVE_SCOPE,
        "warm_start_parent": warm_start_parent,
    }
    _atomic_json(output_dir / "solver_evidence.json", solver_evidence)
    pinned = pin_certified_coupling(
        payload,
        rows=rows[np.asarray(flow) > 0],
        columns=columns[np.asarray(flow) > 0],
        values=flow[np.asarray(flow) > 0],
        shape=(n, m),
        source_mass=problem.source_mass,
        target_mass=problem.target_mass,
        kappa=options.kappa,
        certificate=final_report,
        registered_tolerance=float(options.global_gap_tolerance),
    )
    # The complete working graph (not merely the positive sparse coupling) is
    # the warm proposal for the next higher kappa.  It is retained
    # after this rung is pinned; a running rung still has only
    # ``running_working_set.npz`` and is never reseeded.
    _save_working(
        output_dir / "certified_working_set.npz",
        rows=rows,
        columns=columns,
        flow=flow,
        f=f,
        g=g,
        round_index=int(final_report["round_index"]),
        kappa=options.kappa,
    )
    direct = _direct_role_incompatibility(problem, options, workspace)
    _atomic_json(
        output_dir / "readout.json",
        {
            "schema": "l1-tv-e4-transport-readout/v1",
            "claim_scope": REPRESENTATIVE_SCOPE,
            "transported_mass": float(np.sum(pinned.coupling.values)),
            "representative_independent": direct,
            "warm_start_parent": warm_start_parent,
        },
    )
    _atomic_json(
        state_path,
        {
            "schema": "l1-tv-certified-transport-state/v1",
            "kappa": options.kappa,
            "state": "CERTIFIED_PINNED",
            "claim_scope": REPRESENTATIVE_SCOPE,
            "warm_start_parent": warm_start_parent,
        },
    )
    running_path.unlink(missing_ok=True)
    return pinned
