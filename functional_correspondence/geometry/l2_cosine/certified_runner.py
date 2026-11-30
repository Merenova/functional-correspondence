"""Certified full-Cartesian partial coupling for the L2-cosine geometry.

The LP, its certificate and the pinned output are those of the L1-TV runner
(:mod:`functional_correspondence.geometry.l1_tv.certified_runner`): maximize
``sum_e (kappa - K_e) x_e`` over the eligible pairs ``K < kappa`` with row / column sums at
most the endpoint masses.  cuPDLPx proposes a primal and dual on a working edge set; every
round scans the complete Cartesian product with the exact cosine separator, repairs the dual
globally and checks the exact LP gap (:mod:`~functional_correspondence.correspondence.global_lp_gap`).
The first accepted primal is pinned (:mod:`~functional_correspondence.correspondence.pinned_coupling`
with this geometry's id); nothing here claims it is the unique optimum.
"""

from __future__ import annotations

import fcntl
import json
import os
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from functional_correspondence.correspondence import global_lp_gap as gap
from functional_correspondence.correspondence.pinned_coupling import (
    PinnedCoupling,
    certificate_path,
    load_pinned_coupling,
    pin_certified_coupling,
)
from functional_correspondence.geometry.l1_tv.certified_runner import (
    _atomic_json,
    _atomic_npz,
    _cupdlpx_solver,
    _merge_edges,
)
from functional_correspondence.geometry.l2_cosine.amount_role_cost import (
    AMOUNT_COLUMNS,
    GEOMETRY_ID,
    REPRESENTATIVE_SCOPE,
    ROLE_COLUMNS,
    CosineFactors,
    factors_and_mass,
)
from functional_correspondence.geometry.l2_cosine.separation import (
    CUDA_VERSION,
    CudaCosineWorkspace,
    scan_complete_cosine_cuda,
    separate_complete_cosine_cuda,
)

PINNED_SCHEMA = "l2-cosine-pinned-certified-primal/v1"
STATE_SCHEMA = "l2-cosine-certified-transport-state/v1"
READOUT_SCHEMA = "l2-cosine-e4-transport-readout/v1"


@dataclass(frozen=True, slots=True)
class L2CosineCertifiedRunnerOptions:
    """Engineering choices recorded with every result, never a scientific filter."""

    kappa: float
    gpu: int
    cupdlpx_call_seconds: float = 600.0
    cupdlpx_working_tolerance: float = 1e-10
    maximum_outer_rounds: int | None = 12
    cell_wall_seconds: float | None = 72000.0
    maximum_added_per_source: int = 16
    source_block: int = 512
    target_block: int = 16384
    exact_batch: int = 32768
    screen_dtype: Literal["float32", "float64"] = "float32"
    global_gap_tolerance: Literal["1e-5", "1e-6"] = "1e-5"
    # The certified lower-kappa rung whose working state seeds this one (None: cold seed).
    warm_start_parent_kappa: float | None = None


@dataclass(frozen=True, slots=True)
class L2CosineCertifiedTransportInput:
    """Role factors and normalized masses for one endpoint pairing."""

    source: CosineFactors
    target: CosineFactors
    source_mass: np.ndarray
    target_mass: np.ndarray


def signed_factors_and_mass(
    item_by_atom_effects: np.ndarray,
    *,
    amount_columns: tuple[int, int] = AMOUNT_COLUMNS,
    role_columns: tuple[int, int] = ROLE_COLUMNS,
) -> tuple[CosineFactors, np.ndarray]:
    """Squared sign-split roles (D_role) and L1 mass (all items, as L1-TV) of a 768-item effect bank."""

    return factors_and_mass(
        item_by_atom_effects, kind="signed", amount_columns=amount_columns, role_columns=role_columns
    )


def nonnegative_factors_and_mass(
    item_by_atom_values: np.ndarray,
    *,
    amount_columns: tuple[int, int] = AMOUNT_COLUMNS,
    role_columns: tuple[int, int] = ROLE_COLUMNS,
) -> tuple[CosineFactors, np.ndarray]:
    """Representation geometry: nonnegative energies as roles, the same amount normalizer."""

    return factors_and_mass(
        item_by_atom_values, kind="nonnegative", amount_columns=amount_columns, role_columns=role_columns
    )


def _validate_input(problem: L2CosineCertifiedTransportInput, options: L2CosineCertifiedRunnerOptions) -> None:
    source, target = problem.source, problem.target
    if (
        source.geometry_id != GEOMETRY_ID
        or target.geometry_id != GEOMETRY_ID
        or source.kind != target.kind
        or source.energy.shape[1] != target.energy.shape[1]
        or problem.source_mass.shape != (source.energy.shape[0],)
        or problem.target_mass.shape != (target.energy.shape[0],)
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
        raise ValueError("INVALID_L2_COSINE_CERTIFIED_TRANSPORT_INPUT")
    if abs(float(np.sum(problem.source_mass)) - 1.0) > 1e-12 or abs(float(np.sum(problem.target_mass)) - 1.0) > 1e-12:
        raise ValueError("L2_COSINE_ENDPOINT_MASS_NOT_NORMALIZED")
    if gap.TOLERANCE != options.global_gap_tolerance:
        raise ValueError("L2_COSINE_GLOBAL_GAP_TOLERANCE_PROCESS_MISMATCH")


def _save_working(path: Path, *, rows, columns, flow, f, g, round_index: int, kappa: float) -> None:
    _atomic_npz(
        path,
        geometry_id=np.asarray(GEOMETRY_ID),
        kappa=np.asarray(kappa, dtype=np.float64),
        rows=rows.astype(np.int64, copy=False),
        columns=columns.astype(np.int64, copy=False),
        flow=flow.astype(np.float64, copy=False),
        f=f.astype(np.float64, copy=False),
        g=g.astype(np.float64, copy=False),
        round_index=np.asarray(round_index, dtype=np.int64),
    )


def _load_working(path: Path, *, kappa: float, source_count: int, target_count: int):
    with np.load(path, allow_pickle=False) as archive:
        if (
            "geometry_id" not in archive.files
            or str(archive["geometry_id"]) != GEOMETRY_ID
            or float(archive["kappa"]) != float(kappa)
        ):
            raise RuntimeError("L2_COSINE_WORKING_STATE_IDENTITY_MISMATCH")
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
        raise RuntimeError("L2_COSINE_WORKING_SET_INVALID")
    return rows, columns, flow, f, g, round_index


def _load_existing_if_pinned(
    payload: Path, *, kappa: float, source_mass: np.ndarray, target_mass: np.ndarray, registered_tolerance: float
) -> PinnedCoupling | None:
    if not payload.exists() and not certificate_path(payload).exists():
        return None
    pinned = load_pinned_coupling(
        payload,
        source_mass=source_mass,
        target_mass=target_mass,
        registered_tolerance=registered_tolerance,
        geometry_id=GEOMETRY_ID,
        schema=PINNED_SCHEMA,
    )
    certificate = pinned.record["certificate"]
    if (
        float(pinned.record.get("kappa", -1.0)) != float(kappa)
        or certificate.get("exact_cosine_scanner") != CUDA_VERSION
        or certificate.get("policy_id") != gap.POLICY
    ):
        raise RuntimeError("L2_COSINE_PINNED_PAYLOAD_STATIC_IDENTITY_MISMATCH")
    return pinned


def _working_costs(source: CosineFactors, target: CosineFactors, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    if not len(rows):
        return np.empty(0, dtype=np.float64)
    return source.exact_costs(target, rows, columns, batch_size=65536)


def _seed_working_set(problem, options, workspace) -> tuple[np.ndarray, np.ndarray]:
    """Complete-universe cold seed: the largest exact benefits per source row."""

    scan = separate_complete_cosine_cuda(
        problem.source,
        problem.target,
        np.zeros(len(problem.source_mass)),
        np.zeros(len(problem.target_mass)),
        kappa=options.kappa,
        source_block=options.source_block,
        target_block=options.target_block,
        exact_batch=options.exact_batch,
        device=f"cuda:{options.gpu}",
        maximum_added_per_source=options.maximum_added_per_source,
        screen_dtype=options.screen_dtype,
        workspace=workspace,
    )
    gap.check_coverage(scan, len(problem.source_mass), len(problem.target_mass), 0)
    return scan.rows, scan.columns


def _direct_role_incompatibility(
    problem: L2CosineCertifiedTransportInput,
    options: L2CosineCertifiedRunnerOptions,
    workspace: CudaCosineWorkspace,
    coupling: Any,
) -> dict[str, float | int | str]:
    """Representative-independent N0 / N1 (mass with no eligible partner) from M, K, kappa.

    Checked against the pinned coupling: every coupled pair must be eligible here, so the
    transported mass T can never exceed ``1 - N0`` on either side.
    """

    source_has = np.zeros(len(problem.source_mass), dtype=bool)
    target_has = np.zeros(len(problem.target_mass), dtype=bool)

    def consume(rows: np.ndarray, columns: np.ndarray, _costs: np.ndarray) -> None:
        source_has[rows] = True
        target_has[columns] = True

    scan = scan_complete_cosine_cuda(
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
    source_none = float(problem.source_mass[~source_has].sum())
    target_none = float(problem.target_mass[~target_has].sum())
    transported = float(np.sum(coupling.values))
    tolerance = 1e-12
    if (
        not np.all(source_has[coupling.rows])
        or not np.all(target_has[coupling.columns])
        or transported > 1.0 - source_none + tolerance
        or transported > 1.0 - target_none + tolerance
    ):
        raise RuntimeError("L2_COSINE_READOUT_INCONSISTENT_WITH_PINNED_COUPLING")
    return {
        "claim_scope": "REPRESENTATIVE_INDEPENDENT_FROM_M_K_KAPPA",
        "source_no_partner_mass": source_none,
        "target_no_partner_mass": target_none,
        "eligible_pairs": int(scan.eligible_pairs),
        "scan_seconds": float(scan.seconds),
    }


def _write_readout(output_dir, problem, options, workspace, pinned, warm_start_parent) -> None:
    direct = _direct_role_incompatibility(problem, options, workspace, pinned.coupling)
    _atomic_json(
        output_dir / "readout.json",
        {
            "schema": READOUT_SCHEMA,
            "geometry_id": GEOMETRY_ID,
            "claim_scope": REPRESENTATIVE_SCOPE,
            "transported_mass": float(np.sum(pinned.coupling.values)),
            "representative_independent": direct,
            "warm_start_parent": warm_start_parent,
        },
    )
    _atomic_json(
        output_dir / "state.json",
        {
            "schema": STATE_SCHEMA,
            "geometry_id": GEOMETRY_ID,
            "kappa": options.kappa,
            "state": "CERTIFIED_PINNED",
            "claim_scope": REPRESENTATIVE_SCOPE,
            "warm_start_parent": warm_start_parent,
        },
    )


def _completed_readout(output_dir: Path, *, kappa: float, warm_start_parent) -> bool:
    try:
        readout = json.loads((output_dir / "readout.json").read_text(encoding="utf-8"))
        state = json.loads((output_dir / "state.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return bool(
        readout.get("schema") == READOUT_SCHEMA
        and readout.get("geometry_id") == GEOMETRY_ID
        and readout.get("warm_start_parent") == warm_start_parent
        and state.get("schema") == STATE_SCHEMA
        and state.get("geometry_id") == GEOMETRY_ID
        and state.get("state") == "CERTIFIED_PINNED"
        and float(state.get("kappa", -1.0)) == float(kappa)
        and state.get("warm_start_parent") == warm_start_parent
    )


def run_certified_l2_cosine_transport(
    problem: L2CosineCertifiedTransportInput,
    *,
    options: L2CosineCertifiedRunnerOptions,
    output_dir: Path,
    warm_start: Path | None = None,
    workspace: CudaCosineWorkspace | None = None,
) -> PinnedCoupling:
    """Certify and pin one L2-cosine coupling on the complete Cartesian universe.

    ``warm_start`` names the ``certified_working_set.npz`` of the certified lower rung
    ``options.warm_start_parent_kappa``; an unfinished rung resumes from its own saved state.
    """

    _validate_input(problem, options)
    if options.screen_dtype == "float32":
        import torch

        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = output_dir / "pinned_coupling.npz"
    tolerance = float(options.global_gap_tolerance)
    n, m = len(problem.source_mass), len(problem.target_mass)
    warm_start_parent: dict[str, object] | None = None
    if warm_start is None:
        if options.warm_start_parent_kappa is not None:
            raise RuntimeError("L2_COSINE_WARM_START_PARENT_WITHOUT_WORKING_STATE")
    else:
        parent_kappa = options.warm_start_parent_kappa
        if (
            parent_kappa is None
            or not np.isfinite(parent_kappa)
            or float(parent_kappa) >= float(options.kappa)
            or warm_start.name != "certified_working_set.npz"
            or warm_start.parent.name != f"kappa-{float(parent_kappa):.1f}"
        ):
            raise RuntimeError("L2_COSINE_WARM_START_PARENT_KAPPA_MISMATCH")
        parent = _load_existing_if_pinned(
            warm_start.parent / "pinned_coupling.npz",
            kappa=float(parent_kappa),
            source_mass=problem.source_mass,
            target_mass=problem.target_mass,
            registered_tolerance=tolerance,
        )
        if parent is None or not warm_start.is_file():
            raise RuntimeError("L2_COSINE_WARM_START_PARENT_NOT_CERTIFIED")
        warm_start_parent = {"kappa": float(parent_kappa)}
    existing = _load_existing_if_pinned(
        payload,
        kappa=options.kappa,
        source_mass=problem.source_mass,
        target_mass=problem.target_mass,
        registered_tolerance=tolerance,
    )
    if existing is not None and _completed_readout(output_dir, kappa=options.kappa, warm_start_parent=warm_start_parent):
        return existing
    device = f"cuda:{options.gpu}"
    blocks = dict(
        device=device,
        screen_dtype=options.screen_dtype,
        source_block=options.source_block,
        target_block=options.target_block,
    )
    if workspace is None:
        workspace = CudaCosineWorkspace.create(problem.source, problem.target, **blocks)
    else:
        workspace.validate(problem.source, problem.target, **blocks)
    if existing is not None:
        _write_readout(output_dir, problem, options, workspace, existing, warm_start_parent)
        (output_dir / "running_working_set.npz").unlink(missing_ok=True)
        return existing

    running_path = output_dir / "running_working_set.npz"
    state_path = output_dir / "state.json"
    seed_seconds = None
    if running_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if (
            state.get("schema") != STATE_SCHEMA
            or state.get("geometry_id") != GEOMETRY_ID
            or state.get("state") not in {"RUNNING", "UNCERTIFIED_RESUMABLE"}
            or float(state.get("kappa", -1.0)) != float(options.kappa)
            or state.get("warm_start_parent") != warm_start_parent
        ):
            raise RuntimeError("L2_COSINE_RUNNING_CELL_STATE_INVALID")
        rows, columns, flow, f, g, start_round = _load_working(
            running_path, kappa=options.kappa, source_count=n, target_count=m
        )
        resume_mode = "CURRENT_RUNG_RESUME_NO_RESEED"
    elif warm_start is not None:
        rows, columns, flow, f, g, _ = _load_working(
            warm_start, kappa=float(options.warm_start_parent_kappa), source_count=n, target_count=m
        )
        start_round = 0
        resume_mode = "CERTIFIED_LOWER_KAPPA_WARM_START"
    else:
        seed_tick = time.monotonic()
        rows, columns = _seed_working_set(problem, options, workspace)
        seed_seconds = time.monotonic() - seed_tick
        flow = np.zeros(len(rows), dtype=np.float64)
        f, g = np.zeros(n, dtype=np.float64), np.zeros(m, dtype=np.float64)
        start_round = 0
        resume_mode = "COLD_COMPLETE_EXACT_ROW_WITNESS_SEED"
    _save_working(running_path, rows=rows, columns=columns, flow=flow, f=f, g=g, round_index=start_round, kappa=options.kappa)
    _atomic_json(
        state_path,
        {
            "schema": STATE_SCHEMA,
            "geometry_id": GEOMETRY_ID,
            "kappa": options.kappa,
            "state": "RUNNING",
            "resume_mode": resume_mode,
            "seed_seconds": seed_seconds,
            "claim_scope": REPRESENTATIVE_SCOPE,
            "warm_start_parent": warm_start_parent,
            "engineering": asdict(options),
        },
    )
    started = time.monotonic()
    solver = _cupdlpx_solver(options, output_dir / "cupdlpx")
    final_report: dict[str, Any] | None = None
    round_index = start_round
    while True:
        if options.cell_wall_seconds is not None and time.monotonic() - started >= options.cell_wall_seconds:
            break
        round_tick = time.monotonic()
        costs = _working_costs(problem.source, problem.target, rows, columns)
        valid = (costs < options.kappa) & problem.source.defined[rows] & problem.target.defined[columns]
        if not np.all(valid):
            raise RuntimeError("L2_COSINE_RUNNING_WORKING_EDGE_INVALID")
        benefit = options.kappa - costs
        cost_seconds = time.monotonic() - round_tick
        lp_tick = time.monotonic()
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
            flow = gap.repair_primal(problem.source_mass, problem.target_mass, rows, columns, native_flow)
            f, g = np.asarray(dual[:n], dtype=np.float64), np.asarray(dual[n:], dtype=np.float64)
        else:
            diagnostic = {"working_solver_status": "EMPTY_WORKING_GRAPH", "optimizer_seconds": 0.0}
            flow = np.empty(0, dtype=np.float64)
            f, g = np.zeros(n), np.zeros(m)
        lp_seconds = time.monotonic() - lp_tick
        scan_u, scan_v = gap.repair_working_dual(f, g, rows, columns, benefit)
        scan = separate_complete_cosine_cuda(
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
            device=device,
            maximum_added_per_source=options.maximum_added_per_source,
            screen_dtype=options.screen_dtype,
            workspace=workspace,
        )
        certify_tick = time.monotonic()
        gap.check_coverage(scan, n, m, len(rows))
        u, v = gap.global_dual_repair(scan_u, scan_v, scan, kappa=options.kappa, working_size=len(rows))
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
            geometry_id=GEOMETRY_ID,
            complete_exact_cosine_coverage=True,
            exact_cosine_scanner=CUDA_VERSION,
            scanner_status=scan.status,
            optimization_diagnostic=diagnostic,
            round_index=round_index,
            working_edges=int(len(rows)),
            support_nnz=int(np.count_nonzero(flow)),
            elapsed_seconds=time.monotonic() - started,
            round_seconds={
                "working_costs": cost_seconds,
                "lp_call": lp_seconds,
                "scan": float(scan.seconds),
                "scan_exact_pairs": int(scan.exact_pairs_evaluated),
                "scan_violations": int(scan.violations),
                "certify": time.monotonic() - certify_tick,
            },
            engineering_working_set={
                "maximum_added_per_source": options.maximum_added_per_source,
                "source_block": options.source_block,
                "target_block": options.target_block,
                "exact_batch": options.exact_batch,
                "screen_dtype": options.screen_dtype,
                "all_omitted_edges_remain_in_complete_exact_global_bound": True,
            },
        )
        _atomic_json(output_dir / f"round-{round_index:02d}.json", report)
        final_report = report
        if report["accepted"]:
            break
        if options.maximum_outer_rounds is not None and round_index + 1 >= options.maximum_outer_rounds:
            break
        rows, columns, flow = _merge_edges(rows, columns, flow, scan.rows, scan.columns, m)
        _save_working(running_path, rows=rows, columns=columns, flow=flow, f=f, g=g, round_index=round_index + 1, kappa=options.kappa)
        round_index += 1
    if final_report is None or not final_report.get("accepted"):
        _atomic_json(
            state_path,
            {
                "schema": STATE_SCHEMA,
                "geometry_id": GEOMETRY_ID,
                "kappa": options.kappa,
                "state": "UNCERTIFIED_RESUMABLE",
                "resume_mode": "CURRENT_RUNG_RESUME_NO_RESEED",
                "last_report": final_report,
                "warm_start_parent": warm_start_parent,
            },
        )
        raise RuntimeError("L2_COSINE_CERTIFIED_TRANSPORT_UNCERTIFIED_RESUMABLE")

    _atomic_json(
        output_dir / "solver_evidence.json",
        {
            "schema": "l2-cosine-certified-transport-solver-evidence/v1",
            "geometry_id": GEOMETRY_ID,
            "cupdlpx_records": solver.records,
            "engineering": asdict(options),
            "claim_scope": REPRESENTATIVE_SCOPE,
            "warm_start_parent": warm_start_parent,
        },
    )
    positive = np.asarray(flow) > 0
    pinned = pin_certified_coupling(
        payload,
        rows=rows[positive],
        columns=columns[positive],
        values=flow[positive],
        shape=(n, m),
        source_mass=problem.source_mass,
        target_mass=problem.target_mass,
        kappa=options.kappa,
        certificate=final_report,
        registered_tolerance=tolerance,
        geometry_id=GEOMETRY_ID,
        schema=PINNED_SCHEMA,
    )
    # The complete working graph is the warm proposal for the next higher kappa.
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
    _write_readout(output_dir, problem, options, workspace, pinned, warm_start_parent)
    running_path.unlink(missing_ok=True)
    return pinned


def _check_bank_columns(bank: Path, amount_columns: tuple[int, int], role_columns: tuple[int, int]) -> None:
    """With a bank ``metadata.json`` present, the role columns must be its D_role items and the
    amount columns its D_mass items (or D_mass and D_role together)."""

    path = bank.parent / "metadata.json"
    if not path.is_file():
        return
    document = json.loads(path.read_text(encoding="utf-8"))
    identity = document.get("identity", {})
    if "mass_item_ids" not in identity or "role_item_ids" not in identity:
        return
    mass, role = len(identity["mass_item_ids"]), len(identity["role_item_ids"])
    if (
        document.get("ordered_axis") != "D_mass_THEN_D_role"
        or tuple(role_columns) != (mass, mass + role)
        or tuple(amount_columns) not in {(0, mass), (0, mass + role)}
    ):
        raise ValueError("L2_COSINE_BANK_COLUMNS_DO_NOT_MATCH_ITS_D_MASS_D_ROLE_AXIS")


def run_certified_kappa_path(
    *,
    policy_path: Path,
    source: Path,
    target: Path,
    kind: Literal["signed", "nonnegative"],
    layout: Literal["atom-by-item", "item-by-atom"],
    gpu: int,
    output: Path,
    rungs: Sequence[tuple[float, float | None]],
    screen_dtype: Literal["float32", "float64"],
    lane: str,
    cell_id: str | None = None,
) -> list[dict[str, object]]:
    """Fit the rungs ``(kappa, parent kappa or None)`` in order into ``output/kappa-<k>/``.

    The entry point of ``experiments/method/fit_activation_couplings*.py`` when the policy
    names this geometry.  One GPU workspace serves every rung; one lane lock per ``lane``.
    """

    from functional_correspondence.geometry.l2_cosine.execution import load_l2_cosine_execution_policy

    policy = load_l2_cosine_execution_policy(policy_path)
    for kappa, parent in rungs:
        if float(kappa) not in policy.kappa_grid or (
            parent is not None
            and (
                float(parent) not in policy.kappa_grid
                or not 0.0 < float(kappa) - float(parent) <= policy.maximum_warm_delta_kappa + 1e-15
            )
        ):
            raise ValueError("L2_COSINE_KAPPA_PATH_INVALID")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = os.open(output / f".l2-cosine-lane-{lane}.lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        os.close(lock)
        raise RuntimeError("L2_COSINE_DUPLICATE_LANE") from error
    try:
        for bank in (source, target):
            _check_bank_columns(bank, policy.amount_columns, policy.role_columns)
        source_values = np.load(source, mmap_mode="r", allow_pickle=False)
        target_values = np.load(target, mmap_mode="r", allow_pickle=False)
        if layout == "atom-by-item":
            source_values, target_values = source_values.T, target_values.T
        columns = dict(amount_columns=policy.amount_columns, role_columns=policy.role_columns)
        construct = signed_factors_and_mass if kind == "signed" else nonnegative_factors_and_mass
        tick = time.monotonic()
        source_factors, source_mass = construct(source_values, **columns)
        target_factors, target_mass = construct(target_values, **columns)
        problem = L2CosineCertifiedTransportInput(source_factors, target_factors, source_mass, target_mass)
        if screen_dtype == "float32":
            import torch

            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
        workspace = CudaCosineWorkspace.create(
            source_factors,
            target_factors,
            device=f"cuda:{gpu}",
            screen_dtype=screen_dtype,
            source_block=policy.source_block,
            target_block=policy.target_block,
        )
        print(json.dumps({"event": "l2_cosine_geometry_loaded", "seconds": time.monotonic() - tick,
                          "source_atoms": len(source_mass), "target_atoms": len(target_mass),
                          "undefined_roles": [int(np.count_nonzero(~source_factors.defined)),
                                              int(np.count_nonzero(~target_factors.defined))]}), flush=True)
        results = []
        for kappa, parent in rungs:
            options = L2CosineCertifiedRunnerOptions(
                kappa=float(kappa),
                gpu=gpu,
                cupdlpx_call_seconds=policy.cupdlpx_call_seconds,
                cupdlpx_working_tolerance=policy.cupdlpx_working_tolerance,
                maximum_outer_rounds=policy.maximum_outer_rounds,
                cell_wall_seconds=policy.cell_wall_seconds,
                maximum_added_per_source=policy.maximum_added_per_source,
                source_block=policy.source_block,
                target_block=policy.target_block,
                exact_batch=policy.exact_batch,
                screen_dtype=screen_dtype,
                warm_start_parent_kappa=None if parent is None else float(parent),
            )
            warm = None if parent is None else output / f"kappa-{float(parent):.1f}" / "certified_working_set.npz"
            tick = time.monotonic()
            pinned = run_certified_l2_cosine_transport(
                problem, options=options, output_dir=output / f"kappa-{float(kappa):.1f}", warm_start=warm, workspace=workspace
            )
            readout = json.loads((output / f"kappa-{float(kappa):.1f}" / "readout.json").read_text(encoding="utf-8"))
            certificate = pinned.record["certificate"]
            result = {
                "event": "l2_cosine_rung_certified",
                "kappa": float(kappa),
                "warm_start_parent_kappa": parent,
                "seconds": time.monotonic() - tick,
                "transported_mass": readout["transported_mass"],
                "support": int(pinned.coupling.values.size),
                "LB": certificate["LB"],
                "UB": certificate["UB"],
                "scaled_global_LP_gap": certificate["scaled_global_LP_gap"],
                **{key: readout["representative_independent"][key] for key in (
                    "eligible_pairs", "source_no_partner_mass", "target_no_partner_mass")},
            }
            print(json.dumps(result), flush=True)
            results.append(result)
        (output / f"path-{lane}.json").write_text(
            json.dumps(
                {
                    "schema": "l2-cosine-certified-transport-path/v1",
                    "geometry_id": GEOMETRY_ID,
                    "claim_scope": REPRESENTATIVE_SCOPE,
                    "cell_id": cell_id,
                    "rungs": [[float(kappa), parent] for kappa, parent in rungs],
                    "amount_columns": list(policy.amount_columns),
                    "role_columns": list(policy.role_columns),
                    "engineering_working_set": {
                        "maximum_added_per_source": policy.maximum_added_per_source,
                        "source_block": policy.source_block,
                        "target_block": policy.target_block,
                        "exact_batch": policy.exact_batch,
                        "screen_dtype": screen_dtype,
                    },
                },
                sort_keys=True,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return results
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        os.close(lock)
