from __future__ import annotations

import hashlib
import math
import os
import sys
import threading
import time
from collections.abc import Callable, Collection, Mapping

# NumPy and SciPy expose dynamic solver result types at this boundary.
# pyright: reportAny=false, reportArgumentType=false, reportMissingImports=false
# pyright: reportUnknownArgumentType=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, cast

import numpy as np
import yaml
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import qr
from scipy.optimize import Bounds, LinearConstraint, linprog, minimize
from scipy.sparse import coo_matrix, csr_matrix, diags, eye, vstack
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, lsmr

from pipeline.transport.solver import TransportSolverSettings

_SOLVER_TOLERANCE = 1e-9
# Network-simplex pivot counts scale with the spanning tree over NODES, not with
# arc count, so a flat ceiling is simultaneously too generous on small components
# and too tight on large ones.  Measured convergence upper bounds: <=4.3
# pivots/node at 937,559 nodes, <=10 at 1,621,273, <=17 at 919,552.  16 leaves
# headroom above every observation; the floor keeps small components from being
# capped below the flat value's effective reach, and the ceiling bounds the worst
# case for a component that will not converge at all.
_POT_PIVOTS_PER_NODE = 16
_POT_MIN_ITERATIONS = 1_000_000
_POT_ITERATION_CEILING = 64_000_000


def _pot_iteration_ceiling(source_count: int, target_count: int) -> int:
    """Return the pivot ceiling for one component, scaled to its node count."""

    nodes = int(source_count) + int(target_count)
    if nodes <= 0:
        return _POT_MIN_ITERATIONS
    scaled = _POT_PIVOTS_PER_NODE * nodes
    return int(min(max(scaled, _POT_MIN_ITERATIONS), _POT_ITERATION_CEILING))
_OSQP_OPERATIONAL_CONTINUATION_ROUNDS = 100


@dataclass(frozen=True, slots=True)
class _ActiveSetRepairCandidate:
    candidate: NDArray[np.float64] | None
    dual: NDArray[np.float64] | None
    iterations: int
    free_variables: int
    active_constraints: int
    negative_count: int | None
    lsmr_stop: int
    normr: float | None
    normar: float | None
    conda: float | None


def _active_set_repair_candidate(
    candidate: NDArray[np.float64],
    dual: NDArray[np.float64],
    *,
    constraints: csr_matrix,
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    quadratic_diagonal: NDArray[np.float64],
    identity_variable_count: int,
    equality_row: int,
    tolerance: float,
    max_iterations: int,
) -> _ActiveSetRepairCandidate:
    """Generate one exact-boundary KKT candidate from an OSQP activity guess.

    This is strictly a candidate generator.  It selects no new thresholds or
    active-set iterations; callers must still independently certify the full
    original QP before publishing anything.
    """

    variable_count = identity_variable_count
    if (
        candidate.shape != (variable_count,)
        or dual.shape != (constraints.shape[0],)
        or quadratic_diagonal.shape != (variable_count,)
        or equality_row != constraints.shape[0] - 1
        or max_iterations < 1
        or not np.all(np.isfinite(candidate))
        or not np.all(np.isfinite(dual))
    ):
        return _ActiveSetRepairCandidate(None, None, 0, 0, 0, None, -1, None, None, None)
    activity = np.asarray(constraints @ candidate, dtype=np.float64)
    if activity.shape != lower.shape or lower.shape != upper.shape:
        return _ActiveSetRepairCandidate(None, None, 0, 0, 0, None, -1, None, None, None)
    projected = np.minimum(np.maximum(activity, lower), upper)
    lower_active = np.zeros(variable_count, dtype=np.bool_)
    lower_active[:] = (projected[:variable_count] - lower[:variable_count]) < (
        -dual[:variable_count]
    )
    free = ~lower_active
    if not np.any(free):
        return _ActiveSetRepairCandidate(None, None, 0, 0, 0, None, -1, None, None, None)
    capacity_rows = np.arange(variable_count, equality_row, dtype=np.int64)
    finite_capacity_upper = np.isfinite(upper[capacity_rows])
    capacity_rows = capacity_rows[finite_capacity_upper]
    upper_active = capacity_rows[
        (upper[capacity_rows] - projected[capacity_rows]) < dual[capacity_rows]
    ]
    active_rows = np.concatenate((upper_active, np.asarray([equality_row], dtype=np.int64)))
    reduced = constraints[active_rows][:, free].tocsr()
    rhs = upper[active_rows]
    if not np.all(np.isfinite(rhs)):
        return _ActiveSetRepairCandidate(None, None, 0, 0, 0, None, -1, None, None, None)
    free_count = int(np.count_nonzero(free))
    active_count = int(active_rows.size)
    diagonal = quadratic_diagonal[free]
    if not np.all(np.isfinite(diagonal)) or np.any(diagonal <= 0.0):
        return _ActiveSetRepairCandidate(
            None, None, 0, free_count, active_count, None, -1, None, None, None
        )

    def matvec(values: NDArray[np.float64]) -> NDArray[np.float64]:
        primal = values[:free_count]
        multiplier = values[free_count:]
        return np.concatenate((diagonal * primal + reduced.T @ multiplier, reduced @ primal))

    operator = LinearOperator(
        (free_count + active_count, free_count + active_count),
        matvec=matvec,
        rmatvec=matvec,
        dtype=np.float64,
    )
    x0 = np.concatenate((candidate[free], dual[active_rows]))
    solved = lsmr(
        operator,
        np.concatenate((np.zeros(free_count, dtype=np.float64), rhs)),
        atol=tolerance,
        btol=tolerance,
        conlim=0.0,
        maxiter=max_iterations,
        show=os.environ.get("MC_E4_OSQP_ATTEMPT_PROGRESS") == "1",
        x0=x0,
    )
    values = np.asarray(solved[0], dtype=np.float64)
    status = int(solved[1])
    iterations = int(solved[2])
    normr = float(solved[3])
    normar = float(solved[4])
    conda = float(solved[6])
    if values.shape != (free_count + active_count,) or not np.all(np.isfinite(values)):
        return _ActiveSetRepairCandidate(
            None, None, iterations, free_count, active_count, None, status, normr, normar, conda
        )
    repaired = np.zeros(variable_count, dtype=np.float64)
    repaired[free] = values[:free_count]
    negative_count = int(np.count_nonzero(repaired < 0.0))
    full_dual = np.zeros(constraints.shape[0], dtype=np.float64)
    full_dual[active_rows] = values[free_count:]
    stationarity_without_lower = quadratic_diagonal * repaired + constraints.T @ full_dual
    full_dual[np.flatnonzero(lower_active)] = -stationarity_without_lower[lower_active]
    if not np.all(np.isfinite(full_dual)):
        return _ActiveSetRepairCandidate(
            repaired,
            None,
            iterations,
            free_count,
            active_count,
            negative_count,
            status,
            normr,
            normar,
            conda,
        )
    return _ActiveSetRepairCandidate(
        repaired,
        full_dual,
        iterations,
        free_count,
        active_count,
        negative_count,
        status,
        normr,
        normar,
        conda,
    )


ComponentResultLevel = Literal[
    "CERTIFIED_STAGE1",
    "CERTIFIED_STAGE1_REPRESENTATIVE",
    "CERTIFIED_T_ONLY",
    "CERTIFIED_CANONICAL_COMPONENT",
    "OSQP_WARM_ITERATE",
]
ContentKey = tuple[tuple[tuple[int, ...], bytes], ...]
ComponentSignature = ContentKey
Stage2FaceParentIdentity = ContentKey
Stage2FaceIdentity = tuple[Stage2FaceParentIdentity, tuple[tuple[int, ...], bytes]]


def load_registered_transport_solver_settings(root: Path) -> TransportSolverSettings:
    """Load the single frozen production numerical contract used by every run."""

    try:
        document = yaml.safe_load((root / "configs/production.yaml").read_text(encoding="utf-8"))
        solver = document["solver"]
        if not isinstance(solver, dict):
            raise ValueError
        return TransportSolverSettings(**solver)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
        raise RuntimeError("BLOCKED_MISSING_FROZEN_TRANSPORT_SOLVER_SETTINGS") from error


def _mass_vector(values: ArrayLike, name: str) -> NDArray[np.float64]:
    mass = np.asarray(values, dtype=np.float64)
    if mass.ndim != 1 or mass.size == 0:
        raise ValueError(f"{name} mass must be a nonempty one-dimensional vector")
    if not np.all(np.isfinite(mass)):
        raise ValueError(f"{name} mass must be finite")
    if np.any(mass < 0.0):
        raise ValueError(f"{name} mass must be nonnegative")
    if abs(float(np.sum(mass)) - 1.0) > _SOLVER_TOLERANCE:
        raise ValueError(f"{name} mass must sum to one")
    return mass


@dataclass(frozen=True, slots=True)
class PartialCoupling:
    coupling: NDArray[np.float64]
    benefit: float
    stage1_benefit: float


@dataclass(frozen=True, slots=True)
class SparsePartialCoupling:
    """A certified sparse coupling restricted to positive candidate flows.

    ``component_result_levels`` distinguishes the historical canonical
    minimum-Frobenius output from the explicitly selected Stage-1
    representative.  Consumers must never infer that distinction from the
    numeric flow alone.
    """

    source_index: NDArray[np.uint32]
    target_index: NDArray[np.uint32]
    flow: NDArray[np.float64]
    benefit: float
    stage1_benefit: float
    component_diagnostics: tuple[SparseComponentDiagnostic, ...] = ()
    source_capacity_dual: NDArray[np.float64] = field(
        default_factory=lambda: np.empty(0, dtype=np.float64)
    )
    target_capacity_dual: NDArray[np.float64] = field(
        default_factory=lambda: np.empty(0, dtype=np.float64)
    )
    component_warm_starts: tuple[SparseComponentWarmStart, ...] = ()
    component_result_levels: tuple[ComponentResultLevel, ...] = ()


@dataclass(frozen=True, slots=True)
class CertifiedTransportedMass:
    """Numerically certified transported mass without a canonical coupling."""

    value: float
    lower_bound: float
    upper_bound: float
    component_signatures: tuple[ComponentSignature, ...]


@dataclass(frozen=True, slots=True)
class OSQPAttemptTelemetry:
    """Operational timing and status returned by one OSQP solve attempt."""

    solver_instance: int
    setup_time: float
    solve_time: float
    update_time: float
    polish_time: float
    iterations: int
    rho_updates: int
    status: str


@dataclass(frozen=True, slots=True)
class SparseComponentDiagnostic:
    """Operational diagnostics for one exact beneficial component solve."""

    source_count: int
    target_count: int
    edge_count: int
    canonical_status: str
    stage2_edge_count: int
    stage1_seconds: float
    stage2_seconds: float
    pot_result_code: int | None = None
    stage1_pot_seconds: float = 0.0
    stage1_highs_seconds: float = 0.0
    stage1_route: str = "POT_COLD"
    osqp_attempts: tuple[OSQPAttemptTelemetry, ...] = ()

    @property
    def osqp_attempt_count(self) -> int:
        return len(self.osqp_attempts)

    @property
    def osqp_setup_seconds(self) -> float:
        return float(sum(attempt.setup_time for attempt in self.osqp_attempts))

    @property
    def osqp_solve_seconds(self) -> float:
        return float(sum(attempt.solve_time for attempt in self.osqp_attempts))

    @property
    def osqp_update_seconds(self) -> float:
        return float(sum(attempt.update_time for attempt in self.osqp_attempts))

    @property
    def osqp_polish_seconds(self) -> float:
        return float(sum(attempt.polish_time for attempt in self.osqp_attempts))

    @property
    def osqp_iterations(self) -> int:
        return sum(attempt.iterations for attempt in self.osqp_attempts)

    @property
    def osqp_rho_updates(self) -> int:
        return sum(attempt.rho_updates for attempt in self.osqp_attempts)

    @property
    def osqp_last_status(self) -> str | None:
        return self.osqp_attempts[-1].status if self.osqp_attempts else None


@dataclass(frozen=True, slots=True)
class SparseComponentWarmStart:
    """Certified component-local state usable only by the next in-memory kappa solve."""

    source_nodes: NDArray[np.uint32]
    target_nodes: NDArray[np.uint32]
    source_capacity_dual: NDArray[np.float64]
    target_capacity_dual: NDArray[np.float64]
    prior_kappa: float
    component_signature: ComponentSignature


@dataclass(frozen=True, slots=True)
class OSQPCertificateMetrics:
    """Scale-normalized independent KKT certificate diagnostics."""

    primal: float
    stationarity: float
    dual_feasibility: float
    complementarity: float
    stage1_optimum_equality: float

    @property
    def passed(self) -> bool:
        return bool(
            self.primal <= 1.0
            and self.stationarity <= 1.0
            and self.dual_feasibility <= 1.0
            and self.complementarity <= 1.0
            and self.stage1_optimum_equality <= 1.0
        )


@dataclass(frozen=True, slots=True)
class Stage2FaceCheckpoint:
    """One independently certified, identity-bound Stage-2 face solution."""

    face_input_identity: Stage2FaceIdentity
    face_edges: NDArray[np.int64]
    canonical_flow: NDArray[np.float64]
    canonical_dual: NDArray[np.float64]
    osqp_attempts: tuple[OSQPAttemptTelemetry, ...]
    certificate_metrics: OSQPCertificateMetrics


@dataclass(frozen=True, slots=True)
class SparseComponentCheckpoint:
    """Identity-bound component state, distinguished by its consumer-safe level."""

    component_signature: ComponentSignature
    result_level: ComponentResultLevel
    source_nodes: NDArray[np.uint32]
    target_nodes: NDArray[np.uint32]
    stage1_flow: NDArray[np.float64]
    stage1_benefit: float
    source_capacity_dual: NDArray[np.float64]
    target_capacity_dual: NDArray[np.float64]
    retained: NDArray[np.bool_]
    diagnostic: SparseComponentDiagnostic
    certificate_metrics: OSQPCertificateMetrics | None
    canonical_flow: NDArray[np.float64] | None = None
    osqp_x: NDArray[np.float64] | None = None
    osqp_y: NDArray[np.float64] | None = None


@dataclass(frozen=True, slots=True)
class SparseStage1ComponentCapture:
    """One fresh component-local Stage-1 solve, for bounded operational capture only."""

    source_mass: NDArray[np.float64]
    target_mass: NDArray[np.float64]
    source_index: NDArray[np.uint32]
    target_index: NDArray[np.uint32]
    costs: NDArray[np.float64]
    kappa: float
    stage1_flow: NDArray[np.float64]
    stage1_benefit: float
    source_capacity_dual: NDArray[np.float64]
    target_capacity_dual: NDArray[np.float64]
    component_signature: ComponentSignature


@dataclass(frozen=True, slots=True)
class _SparseComponentStage1:
    """Private certified Stage-1 state before the canonical component solve."""

    flow: NDArray[np.float64]
    benefit: float
    source_capacity_dual: NDArray[np.float64]
    target_capacity_dual: NDArray[np.float64]
    retained: NDArray[np.bool_]
    diagnostic: SparseComponentDiagnostic
    certificate_metrics: OSQPCertificateMetrics | None
    canonical_flow: NDArray[np.float64] | None = None


def _directed_nonnegative_sum(values: NDArray[np.float64], *, upward: bool) -> float | None:
    """Bound a finite nonnegative reduction in the requested IEEE direction."""

    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        return None
    try:
        total = math.fsum(float(value) for value in values)
    except OverflowError:
        return None
    if not np.isfinite(total):
        return None
    if total == 0.0:
        return 0.0
    return float(np.nextafter(total, np.inf if upward else -np.inf))


def _directed_nonnegative_add(left: float, right: float, *, upward: bool) -> float | None:
    """Bound an addition of finite nonnegative objective terms."""

    if not np.isfinite(left) or not np.isfinite(right) or left < 0.0 or right < 0.0:
        return None
    total = left + right
    if not np.isfinite(total):
        return None
    if total == 0.0:
        return 0.0
    return float(np.nextafter(total, np.inf if upward else -np.inf))


def _directed_nonnegative_product(
    left: NDArray[np.float64], right: NDArray[np.float64], *, upward: bool
) -> NDArray[np.float64] | None:
    """Bound nonnegative products before they enter an outward reduction."""

    if (
        left.shape != right.shape
        or not np.all(np.isfinite(left))
        or not np.all(np.isfinite(right))
        or np.any(left < 0.0)
        or np.any(right < 0.0)
    ):
        return None
    product = left * right
    if not np.all(np.isfinite(product)):
        return None
    if np.any((left > 0.0) & (right > 0.0) & (product == 0.0)):
        return None
    result = np.nextafter(product, np.inf if upward else -np.inf)
    result[product == 0.0] = 0.0
    return result


def _directed_nonnegative_difference(upper: float, lower: float, *, upward: bool) -> float | None:
    """Bound an ordered subtraction without treating a negative result as zero."""

    if not np.isfinite(upper) or not np.isfinite(lower) or upper < lower:
        return None
    if lower == 0.0:
        return upper
    return float(np.nextafter(upper - lower, np.inf if upward else -np.inf))


def _component_transport_interval(
    capacity: NDArray[np.float64], *, minimum_dual: float, gap_upper: float
) -> tuple[float, float, float] | None:
    """Return a directed capacity/slack interval for one component side."""

    capacity_lower = _directed_nonnegative_sum(capacity, upward=False)
    capacity_upper = _directed_nonnegative_sum(capacity, upward=True)
    if (
        capacity_lower is None
        or capacity_upper is None
        or not np.isfinite(minimum_dual)
        or minimum_dual <= 0.0
        or not np.isfinite(gap_upper)
        or gap_upper < 0.0
    ):
        return None
    minimum_dual_lower = float(np.nextafter(minimum_dual, 0.0))
    if minimum_dual_lower <= 0.0:
        return None
    slack = gap_upper / minimum_dual_lower
    if gap_upper > 0.0 and slack == 0.0:
        return None
    slack_upper = 0.0 if slack == 0.0 else float(np.nextafter(slack, np.inf))
    lower = _directed_nonnegative_difference(capacity_lower, slack_upper, upward=False)
    if lower is None:
        return None
    width = _directed_nonnegative_difference(capacity_upper, lower, upward=True)
    if width is None:
        return None
    return lower, capacity_upper, width


def _repair_component_primal_flow(
    source_mass: NDArray[np.float64],
    target_mass: NDArray[np.float64],
    rows: NDArray[np.uint32],
    columns: NDArray[np.uint32],
    stage1_flow: NDArray[np.float64],
) -> NDArray[np.float64] | None:
    """Deterministically downscale a stage-one witness to proven feasibility."""

    flow = stage1_flow.copy()
    if (
        flow.shape != rows.shape
        or columns.shape != rows.shape
        or not np.all(np.isfinite(flow))
        or np.any(flow < 0.0)
        or not np.all(np.isfinite(source_mass))
        or not np.all(np.isfinite(target_mass))
        or np.any(source_mass < 0.0)
        or np.any(target_mass < 0.0)
        or np.any(rows >= source_mass.size)
        or np.any(columns >= target_mass.size)
    ):
        return None
    source_order = np.argsort(rows, kind="stable")
    target_order = np.argsort(columns, kind="stable")

    def endpoint_uses(
        endpoint: NDArray[np.uint32], order: NDArray[np.int64], size: int
    ) -> NDArray[np.float64] | None:
        uses = np.zeros(size, dtype=np.float64)
        sorted_endpoint = endpoint[order]
        starts = np.r_[0, np.flatnonzero(np.diff(sorted_endpoint)) + 1]
        stops = np.r_[starts[1:], order.size]
        for start, stop in zip(starts, stops, strict=True):
            bound = _directed_nonnegative_sum(flow[order[start:stop]], upward=True)
            if bound is None:
                return None
            uses[int(sorted_endpoint[start])] = bound
        return uses

    source_capacity_lower = np.nextafter(source_mass, -np.inf)
    target_capacity_lower = np.nextafter(target_mass, -np.inf)
    source_capacity_lower[source_mass == 0.0] = 0.0
    target_capacity_lower[target_mass == 0.0] = 0.0
    for _ in range(16):
        source_use = endpoint_uses(rows, source_order, source_mass.size)
        target_use = endpoint_uses(columns, target_order, target_mass.size)
        if source_use is None or target_use is None:
            return None
        source_over = source_use > source_capacity_lower
        target_over = target_use > target_capacity_lower
        if not np.any(source_over) and not np.any(target_over):
            return flow
        source_scale = np.ones(source_mass.shape, dtype=np.float64)
        target_scale = np.ones(target_mass.shape, dtype=np.float64)
        source_scale[source_over] = np.nextafter(
            source_capacity_lower[source_over] / source_use[source_over], 0.0
        )
        target_scale[target_over] = np.nextafter(
            target_capacity_lower[target_over] / target_use[target_over], 0.0
        )
        flow = np.nextafter(flow * source_scale[rows.astype(np.int64)], 0.0)
        flow = np.nextafter(flow * target_scale[columns.astype(np.int64)], 0.0)
        if not np.all(np.isfinite(flow)) or np.any(flow < 0.0):
            return None
    return None


def _certified_component_transported_mass(
    source_mass: NDArray[np.float64],
    target_mass: NDArray[np.float64],
    rows: NDArray[np.uint32],
    columns: NDArray[np.uint32],
    costs: NDArray[np.float64],
    *,
    kappa: float,
    checkpoint: SparseComponentCheckpoint,
    solver_settings: TransportSolverSettings,
) -> tuple[float, float, float] | None:
    """Certify one component's T from uniqueness or a dual-feasible packing."""

    if checkpoint.diagnostic.canonical_status == "CERTIFIED_UNIQUE":
        value = float(np.sum(checkpoint.stage1_flow, dtype=np.float64))
        return value, value, value

    source_dual = checkpoint.source_capacity_dual
    target_dual = checkpoint.target_capacity_dual
    benefit = kappa - costs
    if (
        benefit.shape != checkpoint.stage1_flow.shape
        or source_dual.shape != source_mass.shape
        or target_dual.shape != target_mass.shape
        or not np.all(np.isfinite(benefit))
        or np.any(benefit < 0.0)
    ):
        return None

    repaired_flow = _repair_component_primal_flow(
        source_mass, target_mass, rows, columns, checkpoint.stage1_flow
    )
    if repaired_flow is None:
        return None
    if (
        not np.all(np.isfinite(source_dual))
        or not np.all(np.isfinite(target_dual))
        or np.any(source_dual < 0.0)
        or np.any(target_dual < 0.0)
    ):
        return None

    def repair_dual() -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        repaired_source = source_dual.copy()
        repaired_target = target_dual.copy()
        required = np.nextafter(benefit, np.inf)
        for _ in range(16):
            lower_sum = np.nextafter(
                repaired_source[rows.astype(np.int64)] + repaired_target[columns.astype(np.int64)],
                -np.inf,
            )
            if not np.any(lower_sum < required):
                return repaired_source, repaired_target
            repaired_source = np.nextafter(repaired_source, np.inf)
            repaired_target = np.nextafter(repaired_target, np.inf)
        return None

    repaired_dual = repair_dual()
    if repaired_dual is None:
        return None
    source_dual, target_dual = repaired_dual
    primal_terms = _directed_nonnegative_product(benefit, repaired_flow, upward=False)
    source_dual_terms = _directed_nonnegative_product(source_mass, source_dual, upward=True)
    target_dual_terms = _directed_nonnegative_product(target_mass, target_dual, upward=True)
    if primal_terms is None or source_dual_terms is None or target_dual_terms is None:
        return None
    primal_lower = _directed_nonnegative_sum(primal_terms, upward=False)
    source_dual_upper = _directed_nonnegative_sum(source_dual_terms, upward=True)
    target_dual_upper = _directed_nonnegative_sum(target_dual_terms, upward=True)
    if primal_lower is None or source_dual_upper is None or target_dual_upper is None:
        return None
    dual_upper = _directed_nonnegative_add(source_dual_upper, target_dual_upper, upward=True)
    if (
        not np.isfinite(primal_lower)
        or dual_upper is None
        or not np.isfinite(dual_upper)
        or dual_upper < primal_lower
    ):
        return None
    gap_upper = _directed_nonnegative_difference(dual_upper, primal_lower, upward=True)
    if gap_upper is None:
        return None
    intervals: list[tuple[float, float, float]] = []
    for capacity, dual in ((source_mass, source_dual), (target_mass, target_dual)):
        minimum_dual = float(np.min(dual))
        interval = _component_transport_interval(
            capacity, minimum_dual=minimum_dual, gap_upper=gap_upper
        )
        if interval is not None:
            lower, upper, width = interval
            intervals.append((width, lower, upper))
    if not intervals:
        return None
    width, lower, upper = min(intervals, key=lambda interval: interval[0])
    envelope_terms = _directed_nonnegative_product(
        np.asarray([solver_settings.primary_tolerance]),
        np.asarray([max(abs(lower), abs(upper))]),
        upward=False,
    )
    if envelope_terms is None:
        return None
    relative_envelope = _directed_nonnegative_sum(envelope_terms, upward=False)
    if relative_envelope is None:
        return None
    envelope_lower = _directed_nonnegative_add(
        solver_settings.primary_tolerance, relative_envelope, upward=False
    )
    if envelope_lower is None or width > envelope_lower:
        return None
    return upper, lower, upper


def _stage1_representative_certificate_passes(
    *,
    source_mass: NDArray[np.float64],
    target_mass: NDArray[np.float64],
    rows: NDArray[np.uint32],
    columns: NDArray[np.uint32],
    costs: NDArray[np.float64],
    kappa: float,
    checkpoint: SparseComponentCheckpoint,
    solver_settings: TransportSolverSettings,
) -> bool:
    """Independently re-check one Stage-1 optimal primal representative.

    This certifies the registered linear program only: feasibility, dual
    feasibility, and primal--dual equality.  It intentionally introduces no
    secondary objective or tie-break.  The caller may therefore safely pin
    this particular certified Stage-1 primal, including from a resumable
    Stage-1 checkpoint, without invoking Stage 2.
    """

    flow = np.asarray(checkpoint.stage1_flow, dtype=np.float64)
    source_dual = np.asarray(checkpoint.source_capacity_dual, dtype=np.float64)
    target_dual = np.asarray(checkpoint.target_capacity_dual, dtype=np.float64)
    benefit = np.asarray(kappa - costs, dtype=np.float64)
    if (
        flow.shape != rows.shape
        or columns.shape != rows.shape
        or benefit.shape != rows.shape
        or source_dual.shape != source_mass.shape
        or target_dual.shape != target_mass.shape
        or not np.all(np.isfinite(flow))
        or not np.all(np.isfinite(source_dual))
        or not np.all(np.isfinite(target_dual))
        or not np.all(np.isfinite(benefit))
        or np.any(flow < 0.0)
        or np.any(source_dual < 0.0)
        or np.any(target_dual < 0.0)
        or np.any(benefit < 0.0)
    ):
        return False
    source_use = np.zeros(source_mass.size, dtype=np.float64)
    target_use = np.zeros(target_mass.size, dtype=np.float64)
    np.add.at(source_use, rows.astype(np.int64), flow)
    np.add.at(target_use, columns.astype(np.int64), flow)
    primal = float(benefit @ flow)
    dual = float(source_mass @ source_dual + target_mass @ target_dual)
    tolerance = float(solver_settings.primary_tolerance)
    scale = max(1.0, abs(primal), abs(dual), abs(checkpoint.stage1_benefit))
    slack = source_dual[rows.astype(np.int64)] + target_dual[columns.astype(np.int64)] - benefit
    return bool(
        np.all(source_use <= source_mass + tolerance * (1.0 + np.abs(source_mass)))
        and np.all(target_use <= target_mass + tolerance * (1.0 + np.abs(target_mass)))
        and np.all(slack >= -tolerance * (1.0 + np.abs(benefit)))
        and abs(primal - dual) <= tolerance * scale
        and abs(primal - checkpoint.stage1_benefit) <= tolerance * scale
    )


def _scaled_residual(
    residual: float, reference_scale: float, *, epsilon_abs: float, epsilon_rel: float
) -> float:
    return float(residual / (epsilon_abs + epsilon_rel * reference_scale))


def _osqp_certificate_metrics(
    *,
    candidate: NDArray[np.float64],
    dual: NDArray[np.float64],
    constraints: object,
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    quadratic_diagonal: NDArray[np.float64],
    identity_variable_count: int,
    stage1_equality_row: int,
    epsilon_abs: float,
    epsilon_rel: float,
) -> OSQPCertificateMetrics:
    """Return independent abs+rel primal/dual/KKT residual ratios.

    A ratio at most one satisfies the registered scale-aware certificate.
    The Stage-1 optimum equality is separated from the remaining primal
    constraints so a failed canonicalization identifies that boundary directly.
    """

    activity = np.asarray(constraints @ candidate, dtype=np.float64)
    row_count = int(activity.size)
    ordinary_rows = np.ones(row_count, dtype=np.bool_)
    ordinary_rows[stage1_equality_row] = False
    finite_lower = np.isfinite(lower) & ordinary_rows
    finite_upper = np.isfinite(upper) & ordinary_rows
    lower_violation = np.max(lower[finite_lower] - activity[finite_lower], initial=0.0)
    upper_violation = np.max(activity[finite_upper] - upper[finite_upper], initial=0.0)
    primal_residual = max(float(lower_violation), float(upper_violation), 0.0)
    primal_scale = max(
        float(np.max(np.abs(activity[ordinary_rows]), initial=0.0)),
        float(np.max(np.abs(lower[finite_lower]), initial=0.0)),
        float(np.max(np.abs(upper[finite_upper]), initial=0.0)),
    )

    stage1_value = float(activity[stage1_equality_row])
    stage1_target = float(lower[stage1_equality_row])
    stage1_residual = abs(stage1_value - stage1_target)
    stage1_scale = max(abs(stage1_value), abs(stage1_target))

    quadratic_term = quadratic_diagonal * candidate
    dual_term = np.asarray(constraints.T @ dual, dtype=np.float64)
    stationarity_residual = float(np.max(np.abs(quadratic_term + dual_term), initial=0.0))
    stationarity_scale = max(
        float(np.max(np.abs(quadratic_term), initial=0.0)),
        float(np.max(np.abs(dual_term), initial=0.0)),
    )

    finite_lower_all = np.isfinite(lower)
    finite_upper_all = np.isfinite(upper)
    lower_only = finite_lower_all & ~finite_upper_all
    upper_only = ~finite_lower_all & finite_upper_all
    lower_dual = dual[lower_only]
    upper_dual = dual[upper_only]
    dual_feasibility_residual = max(
        float(np.max(lower_dual, initial=0.0)),
        float(np.max(-upper_dual, initial=0.0)),
        0.0,
    )
    inequality_dual = np.concatenate((lower_dual, upper_dual))
    dual_feasibility_scale = float(np.max(np.abs(inequality_dual), initial=0.0))
    lower_gap = activity[lower_only] - lower[lower_only]
    upper_gap = upper[upper_only] - activity[upper_only]
    complementarity_residual = float(
        np.abs(lower_gap) @ np.abs(lower_dual) + np.abs(upper_gap) @ np.abs(upper_dual)
    )
    complementarity_scale = float(
        np.abs(lower_dual) @ (np.abs(activity[lower_only]) + np.abs(lower[lower_only]))
        + np.abs(upper_dual) @ (np.abs(activity[upper_only]) + np.abs(upper[upper_only]))
    )

    return OSQPCertificateMetrics(
        primal=_scaled_residual(
            primal_residual,
            primal_scale,
            epsilon_abs=epsilon_abs,
            epsilon_rel=epsilon_rel,
        ),
        stationarity=_scaled_residual(
            stationarity_residual,
            stationarity_scale,
            epsilon_abs=epsilon_abs,
            epsilon_rel=epsilon_rel,
        ),
        dual_feasibility=_scaled_residual(
            dual_feasibility_residual,
            dual_feasibility_scale,
            epsilon_abs=epsilon_abs,
            epsilon_rel=epsilon_rel,
        ),
        complementarity=_scaled_residual(
            complementarity_residual,
            complementarity_scale,
            epsilon_abs=epsilon_abs,
            epsilon_rel=epsilon_rel,
        ),
        stage1_optimum_equality=_scaled_residual(
            stage1_residual,
            stage1_scale,
            epsilon_abs=epsilon_abs,
            epsilon_rel=epsilon_rel,
        ),
    )


def _highs_certificate_metrics(
    *,
    candidate: NDArray[np.float64],
    capacity_use: NDArray[np.float64],
    capacities: NDArray[np.float64],
    benefit: NDArray[np.float64],
    source_target_dual: NDArray[np.float64],
    reduced_cost: NDArray[np.float64],
    stationarity: NDArray[np.float64],
    reported_minimum: float,
    epsilon_abs: float,
    epsilon_rel: float,
) -> OSQPCertificateMetrics:
    """Return the registered abs+rel certificate ratios for the Stage-1 LP."""

    primal_residual = max(
        float(np.max(-candidate, initial=0.0)),
        float(np.max(capacity_use - capacities, initial=0.0)),
        0.0,
    )
    primal_scale = max(
        float(np.max(np.abs(candidate), initial=0.0)),
        float(np.max(np.abs(capacity_use), initial=0.0)),
        float(np.max(np.abs(capacities), initial=0.0)),
    )

    dual_activity = stationarity + benefit + reduced_cost
    stationarity_residual = float(np.max(np.abs(stationarity), initial=0.0))
    stationarity_scale = max(
        float(np.max(np.abs(benefit), initial=0.0)),
        float(np.max(np.abs(dual_activity), initial=0.0)),
        float(np.max(np.abs(reduced_cost), initial=0.0)),
    )

    dual_feasibility_residual = max(
        float(np.max(-source_target_dual, initial=0.0)),
        float(np.max(-reduced_cost, initial=0.0)),
        0.0,
    )
    dual_feasibility_scale = max(
        float(np.max(np.abs(source_target_dual), initial=0.0)),
        float(np.max(np.abs(reduced_cost), initial=0.0)),
    )

    capacity_slack = capacities - capacity_use
    complementarity_residual = float(
        np.abs(capacity_slack) @ np.abs(source_target_dual)
        + np.abs(candidate) @ np.abs(reduced_cost)
    )
    complementarity_scale = float(
        (np.abs(capacities) + np.abs(capacity_use)) @ np.abs(source_target_dual)
        + np.abs(candidate) @ np.abs(reduced_cost)
    )

    primal_value = float(benefit @ candidate)
    dual_value = float(capacities @ source_target_dual)
    objective_residual = max(
        abs(primal_value - dual_value),
        abs(primal_value + reported_minimum),
    )
    objective_scale = max(abs(primal_value), abs(dual_value), abs(reported_minimum))

    return OSQPCertificateMetrics(
        primal=_scaled_residual(
            primal_residual,
            primal_scale,
            epsilon_abs=epsilon_abs,
            epsilon_rel=epsilon_rel,
        ),
        stationarity=_scaled_residual(
            stationarity_residual,
            stationarity_scale,
            epsilon_abs=epsilon_abs,
            epsilon_rel=epsilon_rel,
        ),
        dual_feasibility=_scaled_residual(
            dual_feasibility_residual,
            dual_feasibility_scale,
            epsilon_abs=epsilon_abs,
            epsilon_rel=epsilon_rel,
        ),
        complementarity=_scaled_residual(
            complementarity_residual,
            complementarity_scale,
            epsilon_abs=epsilon_abs,
            epsilon_rel=epsilon_rel,
        ),
        stage1_optimum_equality=_scaled_residual(
            objective_residual,
            objective_scale,
            epsilon_abs=epsilon_abs,
            epsilon_rel=epsilon_rel,
        ),
    )


def _format_osqp_certificate(metrics: OSQPCertificateMetrics) -> str:
    return (
        "normalized_residuals("
        f"primal={metrics.primal:.17g},"
        f"stationarity={metrics.stationarity:.17g},"
        f"dual_feasibility={metrics.dual_feasibility:.17g},"
        f"complementarity={metrics.complementarity:.17g}"
        "); "
        f"stage1_optimum_equality={metrics.stage1_optimum_equality:.17g}"
    )


def solve_partial_coupling(
    source_mass: ArrayLike,
    target_mass: ArrayLike,
    cost: ArrayLike,
    *,
    kappa: float,
) -> PartialCoupling:
    """Solve benefit first, then choose the minimum-Frobenius optimal coupling."""

    source = _mass_vector(source_mass, "source")
    target = _mass_vector(target_mass, "target")
    costs = np.asarray(cost, dtype=np.float64)
    if costs.ndim != 2 or costs.shape != (source.size, target.size):
        raise ValueError("cost shape must match source-by-target atom counts")
    if not np.all(np.isfinite(costs)):
        raise ValueError("costs must be finite")
    if np.any(costs < -_SOLVER_TOLERANCE) or np.any(costs > 1.0 + _SOLVER_TOLERANCE):
        raise ValueError("costs must lie in [0, 1]")
    if not np.isfinite(kappa) or not 0.0 < kappa < 1.0:
        raise ValueError("kappa must lie strictly between zero and one")
    costs = np.clip(costs, 0.0, 1.0)
    source_count, target_count = costs.shape
    eligible = np.flatnonzero(costs.ravel() < kappa)
    if eligible.size == 0:
        return PartialCoupling(np.zeros(costs.shape), 0.0, 0.0)
    variable_count = int(eligible.size)

    rows = eligible // target_count
    columns = eligible % target_count
    capacity_matrix = np.zeros((source_count + target_count, variable_count))
    variable_indices = np.arange(variable_count)
    capacity_matrix[rows, variable_indices] = 1.0
    capacity_matrix[source_count + columns, variable_indices] = 1.0
    capacities = np.concatenate((source, target))
    unit_benefit = kappa - costs.ravel()[eligible]
    smallest_benefit = float(np.min(unit_benefit))
    largest_benefit = float(np.max(unit_benefit))
    # A positive scalar leaves the LP and its optimal face unchanged.  The
    # geometric scale balances both ends of the finite-float coefficient range.
    objective_scale = np.sqrt(smallest_benefit) * np.sqrt(largest_benefit)
    scaled_benefit = unit_benefit / objective_scale
    face_roundoff = 4.0 * float(np.spacing(max(1.0, float(np.max(np.abs(scaled_benefit))))))

    primary = linprog(
        -scaled_benefit,
        A_ub=capacity_matrix,
        b_ub=capacities,
        bounds=(0.0, None),
        method="highs",
        options={
            "primal_feasibility_tolerance": _SOLVER_TOLERANCE,
            "dual_feasibility_tolerance": _SOLVER_TOLERANCE,
            "ipm_optimality_tolerance": _SOLVER_TOLERANCE,
        },
    )
    if not primary.success:
        raise RuntimeError(f"stage-1 transport solve failed: {primary.message}")
    primary_solution = np.asarray(primary.x, dtype=np.float64)
    stage1_scaled_benefit = float(scaled_benefit @ primary_solution)
    stage1_benefit = objective_scale * stage1_scaled_benefit

    capacity_dual = -np.asarray(primary.ineqlin.marginals, dtype=np.float64)
    reduced_cost = np.asarray(primary.lower.marginals, dtype=np.float64)
    stationarity = -scaled_benefit + capacity_matrix.T @ capacity_dual - reduced_cost
    if (
        np.any(capacity_dual < -face_roundoff)
        or np.any(reduced_cost < -face_roundoff)
        or np.max(np.abs(stationarity), initial=0.0) > _SOLVER_TOLERANCE
        or abs(float(capacities @ capacity_dual) - stage1_scaled_benefit) > _SOLVER_TOLERANCE
    ):
        raise RuntimeError("stage-1 transport solve lacks a valid optimal-face certificate")

    # Complementary slackness describes the stage-1 face without enlarging it
    # by an objective tolerance: positive duals fix capacities at equality, and
    # positive reduced costs fix flows at zero.  Four coefficient-scale ULPs
    # cover the two dual additions and subtraction used to form a reduced cost;
    # this is machine roundoff, not a scientific objective tolerance.
    active_capacity = capacity_dual > 0.0
    free_flow = reduced_cost <= face_roundoff
    solution = np.zeros(variable_count)

    def frobenius_objective(flow: NDArray[np.float64]) -> float:
        return 0.5 * float(flow @ flow)

    def frobenius_gradient(flow: NDArray[np.float64]) -> NDArray[np.float64]:
        return flow

    if np.any(free_flow):
        free_capacity_matrix = capacity_matrix[:, free_flow]
        constraints: list[LinearConstraint] = []
        equality_basis = np.empty((0, int(np.count_nonzero(free_flow))))
        if np.any(active_capacity):
            active_rows = np.flatnonzero(active_capacity)
            active_matrix = free_capacity_matrix[active_rows]
            active_rank = int(np.linalg.matrix_rank(active_matrix))
            row_pivots = np.asarray(
                qr(active_matrix.T, mode="economic", pivoting=True)[-1],
                dtype=np.int64,
            )
            independent_rows = active_rows[np.sort(row_pivots[:active_rank])]
            equality_basis = free_capacity_matrix[independent_rows]
            # Incidence equalities can contain exact graph redundancies.  SLSQP
            # receives a full-row-rank basis; every omitted equality is checked
            # against the returned solution below.
            constraints.append(
                LinearConstraint(
                    equality_basis,
                    capacities[independent_rows],
                    capacities[independent_rows],
                )
            )
        if np.any(~active_capacity):
            inactive_rows = np.flatnonzero(~active_capacity)
            equality_rank = int(np.linalg.matrix_rank(equality_basis))
            # An inactive capacity already in the equality row span has a fixed
            # left-hand side and is therefore redundant on this face.
            constrained_rows = np.asarray(
                [
                    row
                    for row in inactive_rows
                    if np.linalg.matrix_rank(np.vstack((equality_basis, free_capacity_matrix[row])))
                    > equality_rank
                ],
                dtype=np.int64,
            )
            if constrained_rows.size:
                constraints.append(
                    LinearConstraint(
                        free_capacity_matrix[constrained_rows],
                        -np.inf,
                        capacities[constrained_rows],
                    )
                )
        secondary = minimize(
            frobenius_objective,
            0.5 * primary_solution[free_flow],
            jac=frobenius_gradient,
            bounds=Bounds(0.0, np.inf),
            constraints=tuple(constraints),
            method="SLSQP",
            options={"ftol": _SOLVER_TOLERANCE, "maxiter": 1_000},
        )
        if not secondary.success:
            raise RuntimeError(f"stage-2 canonical solve failed: {secondary.message}")
        solution[free_flow] = np.asarray(secondary.x, dtype=np.float64)

    achieved_scaled_benefit = float(scaled_benefit @ solution)
    achieved_benefit = float(unit_benefit @ solution)
    capacity_use = capacity_matrix @ solution
    if (
        abs(achieved_scaled_benefit - stage1_scaled_benefit) > _SOLVER_TOLERANCE
        or np.any(
            np.abs(capacity_use[active_capacity] - capacities[active_capacity]) > _SOLVER_TOLERANCE
        )
        or np.any(solution[~free_flow] > _SOLVER_TOLERANCE)
    ):
        raise RuntimeError("minimum-Frobenius solution left the stage-1 optimal face")
    coupling = np.zeros(costs.shape)
    coupling.ravel()[eligible] = solution
    if (
        np.any(coupling < -_SOLVER_TOLERANCE)
        or np.any(capacity_use[:source_count] - source > _SOLVER_TOLERANCE)
        or np.any(capacity_use[source_count:] - target > _SOLVER_TOLERANCE)
    ):
        raise RuntimeError("canonical coupling violates a transport capacity")
    return PartialCoupling(
        coupling,
        achieved_benefit,
        stage1_benefit,
    )


def _component_edge_indices(
    rows: NDArray[np.uint32],
    columns: NDArray[np.uint32],
    source_count: int,
    target_count: int,
) -> tuple[NDArray[np.int32], ...]:
    """Return beneficial bipartite edge indices grouped by exact connected component."""

    edge_count = int(rows.size)
    if edge_count == 0:
        return ()
    graph_rows = np.concatenate((rows.astype(np.int64), source_count + columns.astype(np.int64)))
    graph_columns = np.concatenate((source_count + columns.astype(np.int64), rows.astype(np.int64)))
    graph = coo_matrix(
        (np.ones(2 * edge_count, dtype=np.int8), (graph_rows, graph_columns)),
        shape=(source_count + target_count, source_count + target_count),
    ).tocsr()
    _count, labels = connected_components(graph, directed=False, return_labels=True)
    edge_labels = labels[rows.astype(np.int64)]
    component_order = np.argsort(edge_labels, kind="stable")
    ordered_labels = edge_labels[component_order]
    split_points = np.nonzero(ordered_labels[1:] != ordered_labels[:-1])[0] + 1
    return tuple(
        component.astype(np.int32, copy=False)
        for component in np.split(component_order, split_points)
    )


def _is_row_major_sorted(
    rows: NDArray[np.uint32], columns: NDArray[np.uint32]
) -> bool:
    """Return whether edges are already ordered by (row, column)."""

    if rows.size < 2:
        return True
    row_steps = np.diff(rows.astype(np.int64))
    if np.any(row_steps < 0):
        return False
    within_row = row_steps == 0
    if not np.any(within_row):
        return True
    return bool(np.all(np.diff(columns.astype(np.int64))[within_row] >= 0))


def _component_signature(
    source_nodes: NDArray[np.uint32],
    target_nodes: NDArray[np.uint32],
    rows: NDArray[np.uint32],
    columns: NDArray[np.uint32],
    costs: NDArray[np.float64],
) -> ComponentSignature:
    """Return the exact canonical edge-and-cost content of one component."""

    # ``np.lexsort`` has no run detection, so it pays a full sort even when the
    # input is already ordered -- measured 11.92 s versus 0.09 s on 52M
    # already-sorted pairs.  Every caller supplies (row, column)-sorted edges:
    # ``CandidateGraph.from_csr`` enforces strictly increasing columns within
    # rows, the ``costs < kappa`` mask preserves order, and
    # ``_component_edge_indices`` groups with a stable argsort.  Verify that
    # cheaply and skip the sort when it holds; the content is identical
    # either way.
    if _is_row_major_sorted(rows, columns):
        order = slice(None)
    else:
        order = np.lexsort((columns, rows))
    content = []
    for values, dtype in (
        (source_nodes, np.uint32),
        (target_nodes, np.uint32),
        (rows[order], np.uint32),
        (columns[order], np.uint32),
        (costs[order], np.float64),
    ):
        array = np.ascontiguousarray(np.asarray(values, dtype=dtype))
        content.append((tuple(int(size) for size in array.shape), array.tobytes()))
    return tuple(content)


def _component_order_key(signature: ComponentSignature) -> str:
    """Deterministic sort order of one component: the sha256 of its content."""

    digest = hashlib.sha256()
    for shape, data in signature:
        digest.update(np.asarray(shape, dtype=np.int64).tobytes())
        digest.update(data)
    return digest.hexdigest()


def _expanded_component_warm_start(
    previous: SparsePartialCoupling,
    *,
    source_nodes: NDArray[np.uint32],
    target_nodes: NDArray[np.uint32],
    current_rows: NDArray[np.uint32],
    current_columns: NDArray[np.uint32],
    current_costs: NDArray[np.float64],
    kappa: float,
) -> SparseComponentWarmStart | None:
    """Map prior component duals into a larger current component, if feasible.

    The returned values are current packing duals.  Converting them back to
    POT's dummy-balanced coordinates therefore preserves every shared-node
    potential while the ``delta_kappa / 2`` shift makes the packing duals
    current.  This is operational state only: POT's ordinary candidate
    certificate still decides whether any resulting solve is usable.
    """

    if (
        not previous.component_warm_starts
        or source_nodes.ndim != 1
        or target_nodes.ndim != 1
        or current_rows.ndim != 1
        or current_columns.ndim != 1
        or current_costs.ndim != 1
        or current_rows.shape != current_columns.shape
        or current_rows.shape != current_costs.shape
        or not np.isfinite(kappa)
        or source_nodes.size == 0
        or target_nodes.size == 0
        or not np.all(np.isfinite(current_costs))
    ):
        return None

    current_source_locations = np.searchsorted(source_nodes, current_rows)
    current_target_locations = np.searchsorted(target_nodes, current_columns)
    if (
        np.any(current_source_locations >= source_nodes.size)
        or np.any(current_target_locations >= target_nodes.size)
        or not np.array_equal(source_nodes[current_source_locations], current_rows)
        or not np.array_equal(target_nodes[current_target_locations], current_columns)
    ):
        return None

    source_dual = np.zeros(source_nodes.size, dtype=np.float64)
    target_dual = np.zeros(target_nodes.size, dtype=np.float64)
    assigned_source = np.zeros(source_nodes.size, dtype=np.bool_)
    assigned_target = np.zeros(target_nodes.size, dtype=np.bool_)
    mapped = False
    mapped_prior_kappa: float | None = None
    for record in previous.component_warm_starts:
        source_locations = np.searchsorted(source_nodes, record.source_nodes)
        target_locations = np.searchsorted(target_nodes, record.target_nodes)
        contained = bool(
            source_locations.size
            and target_locations.size
            and np.all(source_locations < source_nodes.size)
            and np.all(target_locations < target_nodes.size)
            and np.array_equal(source_nodes[source_locations], record.source_nodes)
            and np.array_equal(target_nodes[target_locations], record.target_nodes)
        )
        if not contained:
            if np.any(np.isin(record.source_nodes, source_nodes)) or np.any(
                np.isin(record.target_nodes, target_nodes)
            ):
                return None
            continue
        delta_kappa = kappa - record.prior_kappa
        if (
            record.source_capacity_dual.shape != record.source_nodes.shape
            or record.target_capacity_dual.shape != record.target_nodes.shape
            or not np.isfinite(record.prior_kappa)
            or delta_kappa <= 0.0
            or not np.all(np.isfinite(record.source_capacity_dual))
            or not np.all(np.isfinite(record.target_capacity_dual))
            or np.any(record.source_capacity_dual < 0.0)
            or np.any(record.target_capacity_dual < 0.0)
            or np.any(assigned_source[source_locations])
            or np.any(assigned_target[target_locations])
        ):
            return None
        if mapped_prior_kappa is not None and record.prior_kappa != mapped_prior_kappa:
            return None
        shifted_source = record.source_capacity_dual + delta_kappa / 2.0
        shifted_target = record.target_capacity_dual + delta_kappa / 2.0
        if not np.all(np.isfinite(shifted_source)) or not np.all(np.isfinite(shifted_target)):
            return None
        source_dual[source_locations] = shifted_source
        target_dual[target_locations] = shifted_target
        assigned_source[source_locations] = True
        assigned_target[target_locations] = True
        mapped = True
        mapped_prior_kappa = record.prior_kappa
    if not mapped:
        return None

    # New nodes start at zero.  Raise only target packing duals, in canonical
    # edge order, until every current real edge has a finite feasible dual.
    edge_order = np.lexsort((current_columns, current_rows))
    for edge_index in edge_order:
        source_index = int(current_source_locations[edge_index])
        target_index = int(current_target_locations[edge_index])
        required = float(current_costs[edge_index])
        benefit = kappa - required
        if not np.isfinite(benefit):
            return None
        target_lower_bound = np.nextafter(benefit - source_dual[source_index], np.inf)
        if not np.isfinite(target_lower_bound):
            return None
        if target_lower_bound > target_dual[target_index]:
            target_dual[target_index] = target_lower_bound
    edge_source_dual = source_dual[current_source_locations]
    edge_target_dual = target_dual[current_target_locations]
    benefit = kappa - current_costs
    if (
        not np.all(np.isfinite(source_dual))
        or not np.all(np.isfinite(target_dual))
        or np.any(source_dual < 0.0)
        or np.any(target_dual < 0.0)
        or np.any(edge_source_dual + edge_target_dual < benefit)
    ):
        return None
    return SparseComponentWarmStart(
        source_nodes.copy(),
        target_nodes.copy(),
        source_dual,
        target_dual,
        kappa,
        _component_signature(
            source_nodes, target_nodes, current_rows, current_columns, current_costs
        ),
    )


def _edge_flow_vector(
    edge_sources: NDArray[np.uint64],
    edge_targets: NDArray[np.uint64],
    target_count: int,
    flow_sources: NDArray[np.uint64],
    flow_targets: NDArray[np.uint64],
    flow_values: NDArray[np.float64],
    *,
    edge_order: NDArray[np.int64] | None = None,
    sorted_edge_keys: NDArray[np.uint64] | None = None,
) -> NDArray[np.float64]:
    """Align POT's sparse nonzero flow with the registered augmented edge ordering."""

    if edge_order is None or sorted_edge_keys is None:
        keys = edge_sources * np.uint64(target_count) + edge_targets
        edge_order = np.argsort(keys, kind="stable")
        sorted_edge_keys = keys[edge_order]
    flow_keys = flow_sources * np.uint64(target_count) + flow_targets
    locations = np.searchsorted(sorted_edge_keys, flow_keys)
    if np.any(locations >= sorted_edge_keys.size) or np.any(
        sorted_edge_keys[locations] != flow_keys
    ):
        raise RuntimeError("POT returned flow outside the registered sparse component graph")
    result = np.zeros(edge_sources.size, dtype=np.float64)
    result[edge_order[locations]] = flow_values
    return result


def _pot_stage1_candidate_certificate_passes(
    *,
    certificate_tolerance: float = _SOLVER_TOLERANCE,
    augmented_source_mass: NDArray[np.float64],
    augmented_target_mass: NDArray[np.float64],
    augmented_sources: NDArray[np.uint64],
    augmented_targets: NDArray[np.uint64],
    augmented_costs: NDArray[np.float64],
    flow_sources: object,
    flow_targets: object,
    flow_values: object,
    minimum_cost: object,
    alpha: object,
    beta: object,
    edge_order: NDArray[np.int64] | None = None,
    sorted_edge_keys: NDArray[np.uint64] | None = None,
) -> bool:
    """Apply the normal Stage-1 certificate without trusting backend status."""

    try:
        candidate_sources = np.asarray(flow_sources, dtype=np.uint64)
        candidate_targets = np.asarray(flow_targets, dtype=np.uint64)
        candidate_values = np.asarray(flow_values, dtype=np.float64)
        candidate_alpha = np.asarray(alpha, dtype=np.float64)
        candidate_beta = np.asarray(beta, dtype=np.float64)
        if not (
            np.all(np.isfinite(candidate_values))
            and np.all(np.isfinite(candidate_alpha))
            and np.all(np.isfinite(candidate_beta))
        ):
            return False
        augmented_flow = _edge_flow_vector(
            augmented_sources,
            augmented_targets,
            int(augmented_target_mass.size),
            candidate_sources,
            candidate_targets,
            candidate_values,
            edge_order=edge_order,
            sorted_edge_keys=sorted_edge_keys,
        )
        source_use = np.zeros(augmented_source_mass.size, dtype=np.float64)
        target_use = np.zeros(augmented_target_mass.size, dtype=np.float64)
        np.add.at(source_use, candidate_sources.astype(np.int64), candidate_values)
        np.add.at(target_use, candidate_targets.astype(np.int64), candidate_values)
        primal_cost = float(augmented_costs @ augmented_flow)
        reduced_cost = (
            augmented_costs - candidate_alpha[augmented_sources] - candidate_beta[augmented_targets]
        )
        dual_cost = float(
            augmented_source_mass @ candidate_alpha + augmented_target_mass @ candidate_beta
        )
        # Same seven residual checks the final Stage-1 certificate applies, and
        # they must use the same envelope: a candidate accepted at the registered
        # tolerance on the cold route must not be rejected here on the warm or
        # MAX_ITER route, or the component takes an unnecessary HiGHS fallback.
        # The support selector below keeps _SOLVER_TOLERANCE: widening it would
        # admit fewer edges to the complementary-slackness test.
        return not (
            np.any(candidate_values < -certificate_tolerance)
            or np.max(np.abs(source_use - augmented_source_mass), initial=0.0)
            > certificate_tolerance
            or np.max(np.abs(target_use - augmented_target_mass), initial=0.0)
            > certificate_tolerance
            or abs(primal_cost - float(minimum_cost)) > certificate_tolerance
            or abs(dual_cost - float(minimum_cost)) > certificate_tolerance
            or np.min(reduced_cost, initial=0.0) < -certificate_tolerance
            or np.max(np.abs(reduced_cost[augmented_flow > _SOLVER_TOLERANCE]), initial=0.0)
            > certificate_tolerance
        )
    except (IndexError, RuntimeError, TypeError, ValueError):
        return False


def _real_coupling_unique(
    *,
    real_edge_count: int,
    source_count: int,
    target_count: int,
    augmented_sources: NDArray[np.uint64],
    augmented_targets: NDArray[np.uint64],
    augmented_flow: NDArray[np.float64],
    reduced_cost: NDArray[np.float64],
) -> str:
    """Classify real-flow uniqueness, ignoring dummy-only optimal circulations."""

    zero = np.abs(reduced_cost) <= _SOLVER_TOLERANCE
    source_nodes = augmented_sources.astype(np.int64)
    target_nodes = source_count + 1 + augmented_targets.astype(np.int64)
    forward = np.flatnonzero(zero)
    reverse = np.flatnonzero(zero & (augmented_flow > 0.0))
    residual_rows = np.concatenate((source_nodes[forward], target_nodes[reverse]))
    residual_columns = np.concatenate((target_nodes[forward], source_nodes[reverse]))
    node_count = source_count + target_count + 2
    residual = coo_matrix(
        (
            np.ones(residual_rows.size, dtype=np.int8),
            (residual_rows, residual_columns),
        ),
        shape=(node_count, node_count),
    ).tocsr()
    _count, labels = connected_components(residual, directed=True, connection="strong")
    label_sizes = np.bincount(labels, minlength=int(labels.max(initial=-1)) + 1)
    for edge in range(real_edge_count):
        source_node = int(source_nodes[edge])
        target_node = int(target_nodes[edge])
        label = int(labels[source_node])
        # A simple bipartite transport graph has no distinct two-edge cycle;
        # source/target reverse arcs on the same edge do not change real flow.
        if zero[edge] and labels[target_node] == label and label_sizes[label] >= 4:
            component_edges = np.flatnonzero(
                (labels[source_nodes] == label) & (labels[target_nodes] == label)
            )
            if np.all(reduced_cost[component_edges] == 0.0):
                return "NON_UNIQUE"
            return "UNIQUENESS_UNCERTAIN"
    return "CERTIFIED_UNIQUE"


def _solve_osqp_attempt(
    solver: object,
    *,
    solver_instance: int,
    attempts: list[OSQPAttemptTelemetry],
    on_attempt: Callable[[OSQPAttemptTelemetry, object], None] | None = None,
) -> object:
    """Solve once and retain the operational data for this attempt."""

    result = solver.solve(raise_error=False)
    info = result.info
    first_attempt_for_solver = not any(
        attempt.solver_instance == solver_instance for attempt in attempts
    )
    attempt = OSQPAttemptTelemetry(
        solver_instance=solver_instance,
        setup_time=float(getattr(info, "setup_time", 0.0)) if first_attempt_for_solver else 0.0,
        solve_time=float(getattr(info, "solve_time", 0.0)),
        update_time=float(getattr(info, "update_time", 0.0)),
        polish_time=float(getattr(info, "polish_time", 0.0)),
        iterations=int(getattr(info, "iter", 0)),
        rho_updates=int(getattr(info, "rho_updates", 0)),
        status=str(getattr(info, "status", "")),
    )
    attempts.append(attempt)
    if on_attempt is not None:
        on_attempt(attempt, result)
    return result


def _retained_face_split_is_eligible(
    source_mass: NDArray[np.float64],
    target_mass: NDArray[np.float64],
    rows: NDArray[np.uint32],
    columns: NDArray[np.uint32],
    benefit: NDArray[np.float64],
    stage1_flow: NDArray[np.float64],
    retained: NDArray[np.bool_],
    face_components: tuple[NDArray[np.int64], ...],
) -> bool:
    """Require the Stage-1 seed to witness every split face QP exactly."""

    support = np.flatnonzero(retained)
    support_flow = stage1_flow[support]
    if not np.all(np.isfinite(support_flow)) or np.any(support_flow < 0.0):
        return False
    source_use = np.zeros(source_mass.size, dtype=np.float64)
    target_use = np.zeros(target_mass.size, dtype=np.float64)
    np.add.at(source_use, rows[support].astype(np.int64), support_flow)
    np.add.at(target_use, columns[support].astype(np.int64), support_flow)
    if np.any(source_use > source_mass) or np.any(target_use > target_mass):
        return False
    return all(
        np.isfinite(float(benefit[face_edges] @ stage1_flow[face_edges]))
        for face_edges in face_components
    )


def _stage2_face_parent_identity(
    source_mass: NDArray[np.float64],
    target_mass: NDArray[np.float64],
    rows: NDArray[np.uint32],
    columns: NDArray[np.uint32],
    benefit: NDArray[np.float64],
    stage1_flow: NDArray[np.float64],
    stage1_benefit: float,
    retained: NDArray[np.bool_],
) -> Stage2FaceParentIdentity:
    """Collect all full-component Stage-2 inputs once before face checkpoint lookup."""

    content = []
    for values, dtype in (
        (source_mass, np.float64),
        (target_mass, np.float64),
        (rows, np.uint32),
        (columns, np.uint32),
        (benefit, np.float64),
        (stage1_flow, np.float64),
        (np.asarray([stage1_benefit]), np.float64),
        (retained, np.bool_),
    ):
        array = np.ascontiguousarray(np.asarray(values, dtype=dtype))
        content.append((tuple(int(size) for size in array.shape), array.tobytes()))
    return tuple(content)


def _stage2_face_input_identity(
    parent_identity: Stage2FaceParentIdentity, face_edges: NDArray[np.int64]
) -> Stage2FaceIdentity:
    """Key one exact face mapping of a Stage-2 component for checkpoint lookup."""

    edges = np.ascontiguousarray(np.asarray(face_edges, dtype=np.int64))
    return (parent_identity, (tuple(int(size) for size in edges.shape), edges.tobytes()))


def _stage2_face_checkpoint_is_well_formed(
    checkpoint: Stage2FaceCheckpoint,
    *,
    face_input_identity: Stage2FaceIdentity,
    face_edges: NDArray[np.int64],
) -> bool:
    """Reject any checkpoint that cannot be independently re-certified."""

    if (
        checkpoint.face_input_identity != face_input_identity
        or not np.array_equal(checkpoint.face_edges, face_edges)
        or checkpoint.canonical_flow.shape != face_edges.shape
        or checkpoint.canonical_dual.ndim != 1
        or not np.all(np.isfinite(checkpoint.canonical_flow))
        or np.any(checkpoint.canonical_flow < 0.0)
        or not checkpoint.certificate_metrics.passed
    ):
        return False
    return all(
        np.isfinite(attempt.setup_time)
        and np.isfinite(attempt.solve_time)
        and np.isfinite(attempt.update_time)
        and np.isfinite(attempt.polish_time)
        and attempt.setup_time >= 0.0
        and attempt.solve_time >= 0.0
        and attempt.update_time >= 0.0
        and attempt.polish_time >= 0.0
        and attempt.iterations >= 0
        and attempt.rho_updates >= 0
        for attempt in checkpoint.osqp_attempts
    )


def _retained_optimal_face_components(
    rows: NDArray[np.uint32],
    columns: NDArray[np.uint32],
    retained: NDArray[np.bool_],
    *,
    source_count: int,
    target_count: int,
) -> tuple[NDArray[np.int64], ...]:
    """Partition one conservative Stage-2 support into independent face pieces."""

    support = np.flatnonzero(retained).astype(np.int64, copy=False)
    if support.size == 0:
        return ()
    support_rows = rows[support].astype(np.int64)
    support_columns = columns[support].astype(np.int64)
    graph_rows = np.concatenate((support_rows, source_count + support_columns))
    graph_columns = np.concatenate((source_count + support_columns, support_rows))
    graph = coo_matrix(
        (
            np.ones(graph_rows.size, dtype=np.int8),
            (graph_rows, graph_columns),
        ),
        shape=(source_count + target_count, source_count + target_count),
    ).tocsr()
    _count, labels = connected_components(graph, directed=False, return_labels=True)
    edge_labels = labels[support_rows]
    component_order = np.argsort(edge_labels, kind="stable")
    ordered_labels = edge_labels[component_order]
    split_points = np.nonzero(ordered_labels[1:] != ordered_labels[:-1])[0] + 1
    return tuple(
        component.astype(np.int64, copy=False)
        for component in np.split(support[component_order], split_points)
    )


def _canonicalize_component_osqp(
    source_mass: NDArray[np.float64],
    target_mass: NDArray[np.float64],
    rows: NDArray[np.uint32],
    columns: NDArray[np.uint32],
    benefit: NDArray[np.float64],
    stage1_flow: NDArray[np.float64],
    stage1_benefit: float,
    retained: NDArray[np.bool_],
    settings: TransportSolverSettings,
    *,
    stage2_face_checkpoint_loader: Callable[[Stage2FaceIdentity], Stage2FaceCheckpoint | None]
    | None = None,
    on_stage2_face_checkpoint: Callable[[Stage2FaceCheckpoint], None] | None = None,
    stage2_warm_iterate_loader: Callable[
        [Stage2FaceIdentity], tuple[NDArray[np.float64], NDArray[np.float64]] | None
    ]
    | None = None,
    on_stage2_warm_iterate: Callable[
        [Stage2FaceIdentity, NDArray[np.float64], NDArray[np.float64]], None
    ]
    | None = None,
) -> tuple[NDArray[np.float64], tuple[OSQPAttemptTelemetry, ...], OSQPCertificateMetrics]:
    """Canonicalize the exact retained face, splitting only disconnected support."""

    face_components = _retained_optimal_face_components(
        rows,
        columns,
        retained,
        source_count=source_mass.size,
        target_count=target_mass.size,
    )
    if not face_components:
        raise RuntimeError("Stage-2 optimal-face support is empty")
    parent_identity = (
        _stage2_face_parent_identity(
            source_mass,
            target_mass,
            rows,
            columns,
            benefit,
            stage1_flow,
            stage1_benefit,
            retained,
        )
        if len(face_components) > 1
        or stage2_warm_iterate_loader is not None
        or on_stage2_warm_iterate is not None
        else ()
    )

    def warm_arguments(face_identity: Stage2FaceIdentity) -> dict[str, object]:
        # These callbacks cannot reach the certified-face early return. Bind
        # hints to the complete parent QP and the exact ordered face edge map.
        arguments: dict[str, object] = {}
        if stage2_warm_iterate_loader is not None:
            arguments["warm_iterate"] = stage2_warm_iterate_loader(face_identity)
        if on_stage2_warm_iterate is not None:
            arguments["on_warm_iterate"] = lambda x, y: on_stage2_warm_iterate(face_identity, x, y)
        return arguments

    if (
        len(face_components) == 1
        or np.any(stage1_flow[~retained] != 0.0)
        or not _retained_face_split_is_eligible(
            source_mass,
            target_mass,
            rows,
            columns,
            benefit,
            stage1_flow,
            retained,
            face_components,
        )
    ):
        solution, attempts, metrics, _dual = _canonicalize_retained_face_component_osqp(
            source_mass,
            target_mass,
            rows,
            columns,
            benefit,
            stage1_flow,
            stage1_benefit,
            retained,
            settings,
            **(
                warm_arguments(
                    _stage2_face_input_identity(parent_identity, np.flatnonzero(retained))
                )
                if stage2_warm_iterate_loader is not None or on_stage2_warm_iterate is not None
                else {}
            ),
        )
        return solution, attempts, metrics

    solution = np.zeros(rows.size, dtype=np.float64)
    attempts: list[OSQPAttemptTelemetry] = []
    component_metrics: list[OSQPCertificateMetrics] = []
    next_solver_instance = 0
    for face_edges in face_components:
        source_nodes = np.unique(rows[face_edges])
        target_nodes = np.unique(columns[face_edges])
        local_rows = np.searchsorted(source_nodes, rows[face_edges]).astype(np.uint32)
        local_columns = np.searchsorted(target_nodes, columns[face_edges]).astype(np.uint32)
        face_identity = _stage2_face_input_identity(parent_identity, face_edges)
        checkpoint = (
            None
            if stage2_face_checkpoint_loader is None
            else stage2_face_checkpoint_loader(face_identity)
        )
        if checkpoint is not None and not _stage2_face_checkpoint_is_well_formed(
            checkpoint,
            face_input_identity=face_identity,
            face_edges=face_edges,
        ):
            raise ValueError("INVALID_E4_STAGE2_FACE_CHECKPOINT")
        face_arguments = (
            np.ascontiguousarray(source_mass[source_nodes.astype(np.int64)], dtype=np.float64),
            np.ascontiguousarray(target_mass[target_nodes.astype(np.int64)], dtype=np.float64),
            local_rows,
            local_columns,
            np.ascontiguousarray(benefit[face_edges], dtype=np.float64),
            np.ascontiguousarray(stage1_flow[face_edges], dtype=np.float64),
            float(benefit[face_edges] @ stage1_flow[face_edges]),
            np.ones(face_edges.size, dtype=np.bool_),
            settings,
        )
        if checkpoint is None:
            face_flow, solved_attempts, face_metrics, face_dual = (
                _canonicalize_retained_face_component_osqp(
                    *face_arguments, **warm_arguments(face_identity)
                )
            )
        else:
            face_flow, solved_attempts, face_metrics, face_dual = (
                _canonicalize_retained_face_component_osqp(
                    *face_arguments,
                    cached_flow=checkpoint.canonical_flow,
                    cached_dual=checkpoint.canonical_dual,
                )
            )
        face_attempts = solved_attempts if checkpoint is None else checkpoint.osqp_attempts
        if checkpoint is None and on_stage2_face_checkpoint is not None:
            on_stage2_face_checkpoint(
                Stage2FaceCheckpoint(
                    face_identity,
                    face_edges.copy(),
                    face_flow.copy(),
                    face_dual.copy(),
                    face_attempts,
                    face_metrics,
                )
            )
        solution[face_edges] = face_flow
        attempts.extend(
            replace(attempt, solver_instance=attempt.solver_instance + next_solver_instance)
            for attempt in face_attempts
        )
        next_solver_instance += (
            max((attempt.solver_instance for attempt in face_attempts), default=-1) + 1
        )
        component_metrics.append(face_metrics)
    return (
        solution,
        tuple(attempts),
        OSQPCertificateMetrics(
            max(item.primal for item in component_metrics),
            max(item.stationarity for item in component_metrics),
            max(item.dual_feasibility for item in component_metrics),
            max(item.complementarity for item in component_metrics),
            max(item.stage1_optimum_equality for item in component_metrics),
        ),
    )


def _canonicalize_retained_face_component_osqp(
    source_mass: NDArray[np.float64],
    target_mass: NDArray[np.float64],
    rows: NDArray[np.uint32],
    columns: NDArray[np.uint32],
    benefit: NDArray[np.float64],
    stage1_flow: NDArray[np.float64],
    stage1_benefit: float,
    retained: NDArray[np.bool_],
    settings: TransportSolverSettings,
    *,
    cached_flow: NDArray[np.float64] | None = None,
    cached_dual: NDArray[np.float64] | None = None,
    warm_iterate: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
    on_warm_iterate: Callable[[NDArray[np.float64], NDArray[np.float64]], None] | None = None,
) -> tuple[
    NDArray[np.float64],
    tuple[OSQPAttemptTelemetry, ...],
    OSQPCertificateMetrics,
    NDArray[np.float64],
]:
    """Minimize real-flow Frobenius norm on the conservatively retained optimal face."""

    try:
        import osqp
    except ModuleNotFoundError as error:
        raise RuntimeError("OSQP canonical transport backend is unavailable") from error
    support = np.flatnonzero(retained)
    if support.size == 0:
        raise RuntimeError("Stage-2 optimal-face support is empty")
    local_rows = rows[support].astype(np.int64)
    local_columns = columns[support].astype(np.int64)
    real_variable_count = int(support.size)
    variable_count = real_variable_count
    incidence_rows = np.concatenate((local_rows, source_mass.size + local_columns))
    incidence_columns = np.concatenate(
        (
            np.arange(real_variable_count, dtype=np.int64),
            np.arange(real_variable_count, dtype=np.int64),
        )
    )
    real_incidence = csr_matrix(
        (
            np.ones(2 * real_variable_count, dtype=np.float64),
            (incidence_rows, incidence_columns),
        ),
        shape=(source_mass.size + target_mass.size, real_variable_count),
    )
    benefit_scale = float(np.max(benefit[support]))
    if not np.isfinite(benefit_scale) or benefit_scale <= 0.0:
        raise RuntimeError("OSQP_NOT_CONVERGED_OR_INVALID: invalid optimal-face benefit")
    scaled_benefit = benefit[support] / benefit_scale
    scaled_optimum = stage1_benefit / benefit_scale
    benefit_row = csr_matrix(scaled_benefit.reshape(1, -1))
    constraints = vstack(
        (eye(variable_count, format="csr"), real_incidence, benefit_row), format="csc"
    )
    capacities = np.concatenate((source_mass, target_mass))
    lower = np.concatenate(
        (
            np.zeros(variable_count, dtype=np.float64),
            np.full(capacities.size, -np.inf, dtype=np.float64),
            np.asarray([scaled_optimum], dtype=np.float64),
        )
    )
    upper = np.concatenate(
        (
            np.full(variable_count, np.inf, dtype=np.float64),
            capacities,
            np.asarray([scaled_optimum], dtype=np.float64),
        )
    )
    quadratic_diagonal = np.full(real_variable_count, 2.0, dtype=np.float64)
    quadratic = diags(quadratic_diagonal, format="csc")
    # Atomwise masses in the full image-model activation inventory are O(1e-3) or
    # smaller.  Solve the exactly equivalent QP in coordinates x / scale so
    # the capacity and fixed-benefit rows are O(1).  Multiplying the
    # objective by the positive constant scale**-2 preserves its unique
    # minimum-Frobenius representative.  Certificates below are always
    # evaluated after mapping both primal and dual variables back to the
    # registered original coordinates.
    coordinate_scale = float(np.max(capacities, initial=0.0))
    if not np.isfinite(coordinate_scale) or coordinate_scale <= 0.0:
        raise RuntimeError("OSQP_NOT_CONVERGED_OR_INVALID: invalid component capacity scale")
    solver_lower = lower / coordinate_scale
    solver_upper = upper / coordinate_scale
    stage1_seed = np.asarray(stage1_flow[support], dtype=np.float64) / coordinate_scale

    def warm_dual(result: object) -> NDArray[np.float64]:
        value = getattr(result, "y", None)
        if value is None:
            return np.zeros(constraints.shape[0], dtype=np.float64)
        candidate = np.asarray(value, dtype=np.float64)
        if candidate.shape != (constraints.shape[0],) or not np.all(np.isfinite(candidate)):
            return np.zeros(constraints.shape[0], dtype=np.float64)
        return candidate

    def certificate_metrics_for_vectors(
        candidate: NDArray[np.float64], dual: NDArray[np.float64]
    ) -> OSQPCertificateMetrics | None:
        if (
            candidate.shape != (variable_count,)
            or dual.shape != (constraints.shape[0],)
            or not np.all(np.isfinite(candidate))
            or not np.all(np.isfinite(dual))
        ):
            return None
        return _osqp_certificate_metrics(
            candidate=candidate,
            dual=dual,
            constraints=constraints,
            lower=lower,
            upper=upper,
            quadratic_diagonal=quadratic_diagonal,
            identity_variable_count=variable_count,
            stage1_equality_row=constraints.shape[0] - 1,
            epsilon_abs=settings.osqp_certificate_tolerance,
            epsilon_rel=settings.osqp_certificate_tolerance,
        )

    def certificate_metrics(result: object) -> OSQPCertificateMetrics | None:
        if result.x is None or result.y is None:
            return None
        candidate = coordinate_scale * np.asarray(result.x, dtype=np.float64)
        dual = coordinate_scale * np.asarray(result.y, dtype=np.float64)
        return certificate_metrics_for_vectors(candidate, dual)

    def independently_certified(result: object) -> bool:
        metrics = certificate_metrics(result)
        return metrics is not None and metrics.passed

    def publication_metrics(result: object) -> OSQPCertificateMetrics | None:
        metrics = certificate_metrics(result)
        if metrics is None or not metrics.passed:
            return metrics
        candidate = coordinate_scale * np.asarray(result.x, dtype=np.float64)
        if not np.any(candidate < 0.0):
            return metrics
        # Many individually tolerable negative entries can accumulate a large
        # objective error when clamped. Check the exact representation that
        # will be published before ending the existing diagnostic iterations.
        return certificate_metrics_for_vectors(
            np.maximum(candidate, 0.0),
            coordinate_scale * np.asarray(result.y, dtype=np.float64),
        )

    def independently_publishable(result: object) -> bool:
        metrics = publication_metrics(result)
        return metrics is not None and metrics.passed

    def active_set_repair(
        candidate: NDArray[np.float64], dual: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], OSQPCertificateMetrics] | None:
        repaired = _active_set_repair_candidate(
            candidate,
            dual,
            constraints=constraints.tocsr(),
            lower=lower,
            upper=upper,
            quadratic_diagonal=quadratic_diagonal,
            identity_variable_count=variable_count,
            equality_row=constraints.shape[0] - 1,
            tolerance=settings.canonical_tolerance,
            max_iterations=settings.active_set_repair_iterations,
        )
        diagnostic = (
            f"iterations={repaired.iterations} free_variables={repaired.free_variables} "
            f"active_constraints={repaired.active_constraints} "
            f"negative_count={repaired.negative_count} lsmr_stop={repaired.lsmr_stop} "
            f"normr={repaired.normr} normar={repaired.normar} conda={repaired.conda}"
        )
        if repaired.candidate is None:
            print(
                f"stage2_active_set_repair {diagnostic} "
                "certificate=unavailable outcome=REJECTED",
                file=sys.stderr,
                flush=True,
            )
            return None
        raw_candidate = repaired.candidate
        clipped_candidate = np.maximum(raw_candidate, 0.0)
        combinations = (
            ("raw_repaired_dual", raw_candidate, repaired.dual),
            ("clipped_repaired_dual", clipped_candidate, repaired.dual),
            ("raw_input_dual", raw_candidate, dual),
            ("clipped_input_dual", clipped_candidate, dual),
        )
        saw_negative_primal = False
        last_metrics: OSQPCertificateMetrics | None = None
        for label, repaired_candidate, repaired_dual in combinations:
            if repaired_dual is None:
                continue
            if np.any(repaired_candidate < 0.0):
                saw_negative_primal = True
                continue
            metrics = certificate_metrics_for_vectors(repaired_candidate, repaired_dual)
            last_metrics = metrics
            if metrics is None or not metrics.passed:
                continue
            print(
                f"stage2_active_set_repair {diagnostic} candidate={label} certificate=PASS",
                file=sys.stderr,
                flush=True,
            )
            return repaired_candidate, repaired_dual, metrics
        certificate = (
            "unavailable" if last_metrics is None else _format_osqp_certificate(last_metrics)
        )
        outcome = "REJECTED_NEGATIVE_PRIMAL" if saw_negative_primal else "REJECTED"
        print(
            f"stage2_active_set_repair {diagnostic} "
            f"certificate={certificate} outcome={outcome}",
            file=sys.stderr,
            flush=True,
        )
        return None

    def repaired_solution(
        candidate: NDArray[np.float64], dual: NDArray[np.float64]
    ) -> (
        tuple[
            NDArray[np.float64],
            tuple[OSQPAttemptTelemetry, ...],
            OSQPCertificateMetrics,
            NDArray[np.float64],
        ]
        | None
    ):
        repaired = active_set_repair(candidate, dual)
        if repaired is None:
            return None
        repaired_candidate, repaired_dual, metrics = repaired
        solution = np.zeros(rows.size, dtype=np.float64)
        solution[support] = repaired_candidate
        return solution, tuple(attempts), metrics, repaired_dual

    def certificate_failure(
        stage: str, result: object, *, publication: bool = False
    ) -> RuntimeError:
        metrics = publication_metrics(result) if publication else certificate_metrics(result)
        detail = (
            "certificate_metrics=unavailable"
            if metrics is None
            else _format_osqp_certificate(metrics)
        )
        return RuntimeError(
            f"OSQP_NOT_CONVERGED_OR_INVALID: {stage} {result.info.status}; {detail}"
        )

    def report_attempt(attempt: OSQPAttemptTelemetry, result: object) -> None:
        # Persist before any later continuation can fail. This is an unverified
        # original-coordinate hint, never a completed canonical face. Do not
        # save OSQP infeasibility-certificate sentinels as primal/dual iterates.
        if on_warm_iterate is not None and "infeasible" not in str(result.info.status).lower():
            x, y = getattr(result, "x", None), getattr(result, "y", None)
            if x is not None and y is not None:
                x = coordinate_scale * np.asarray(x, dtype=np.float64)
                y = coordinate_scale * np.asarray(y, dtype=np.float64)
                if (
                    x.shape == (variable_count,)
                    and y.shape == (constraints.shape[0],)
                    and np.all(np.isfinite(x))
                    and np.all(np.isfinite(y))
                ):
                    on_warm_iterate(x, y)
        if os.environ.get("MC_E4_OSQP_ATTEMPT_PROGRESS") != "1":
            return
        metrics = certificate_metrics(result)
        certificate = "unavailable" if metrics is None else _format_osqp_certificate(metrics)
        published_metrics = publication_metrics(result)
        publication_certificate = (
            "unavailable"
            if published_metrics is None
            else _format_osqp_certificate(published_metrics)
        )
        duration = (
            attempt.setup_time + attempt.solve_time + attempt.update_time + attempt.polish_time
        )
        print(
            "stage2_osqp_attempt "
            f"solver_instance={attempt.solver_instance} seconds={duration:.9g} "
            f"iterations={attempt.iterations} rho_updates={attempt.rho_updates} "
            f"status={attempt.status} certificate={certificate} "
            f"publication_certificate={publication_certificate}",
            file=sys.stderr,
            flush=True,
        )

    if cached_flow is not None or cached_dual is not None:
        if cached_flow is None or cached_dual is None:
            raise ValueError("INVALID_E4_STAGE2_FACE_CHECKPOINT")
        candidate = np.asarray(cached_flow, dtype=np.float64)
        dual = np.asarray(cached_dual, dtype=np.float64)
        cached_metrics = certificate_metrics_for_vectors(candidate, dual)
        if cached_metrics is None or not cached_metrics.passed:
            raise ValueError("INVALID_E4_STAGE2_FACE_CHECKPOINT")
        solution = np.zeros(rows.size, dtype=np.float64)
        solution[support] = candidate
        return solution, (), cached_metrics, dual.copy()

    attempts: list[OSQPAttemptTelemetry] = []
    solver_instance_count = 0

    def configured_solver(
        *, scaling: int, rho: float, max_iterations: int, check_interval: int
    ) -> tuple[object, int]:
        nonlocal solver_instance_count
        solver = osqp.OSQP()
        solver.setup(
            P=quadratic,
            q=np.zeros(variable_count, dtype=np.float64),
            A=constraints,
            l=solver_lower,
            u=solver_upper,
            eps_abs=settings.canonical_tolerance,
            eps_rel=settings.canonical_tolerance,
            eps_prim_inf=settings.osqp_primal_infeasibility_tolerance,
            eps_dual_inf=settings.osqp_dual_infeasibility_tolerance,
            max_iter=max_iterations,
            polishing=settings.osqp_polishing,
            adaptive_rho=settings.osqp_adaptive_rho,
            adaptive_rho_interval=settings.osqp_adaptive_rho_interval,
            adaptive_rho_tolerance=settings.osqp_adaptive_rho_tolerance,
            scaling=scaling,
            rho=rho,
            sigma=settings.osqp_sigma,
            alpha=settings.osqp_alpha,
            scaled_termination=False,
            check_termination=check_interval,
            warm_starting=True,
            verbose=False,
        )
        solver_instance = solver_instance_count
        solver_instance_count += 1
        return solver, solver_instance

    warm_x = warm_y = None
    repair_attempted = False
    if isinstance(warm_iterate, tuple) and len(warm_iterate) == 2:
        try:
            candidate_x = np.asarray(warm_iterate[0], dtype=np.float64) / coordinate_scale
            candidate_y = np.asarray(warm_iterate[1], dtype=np.float64) / coordinate_scale
            if (
                candidate_x.shape == (variable_count,)
                and candidate_y.shape == (constraints.shape[0],)
                and np.all(np.isfinite(candidate_x))
                and np.all(np.isfinite(candidate_y))
            ):
                warm_x, warm_y = candidate_x, candidate_y
        except (TypeError, ValueError):
            pass  # A damaged operational hint does not invalidate the inputs.
    if warm_x is not None:
        warm_candidate = coordinate_scale * warm_x
        warm_dual_candidate = coordinate_scale * warm_y
        warm_metrics = certificate_metrics_for_vectors(warm_candidate, warm_dual_candidate)
        if (
            not np.any(warm_candidate < 0.0)
            and warm_metrics is not None
            and warm_metrics.passed
        ):
            solution = np.zeros(rows.size, dtype=np.float64)
            solution[support] = warm_candidate
            return solution, tuple(attempts), warm_metrics, warm_dual_candidate
        if os.environ.get("MC_E4_ACTIVE_SET_REPAIR") == "1":
            repair_attempted = True
            repaired = repaired_solution(coordinate_scale * warm_x, coordinate_scale * warm_y)
            if repaired is not None:
                return repaired
        if os.environ.get("MC_E4_OSQP_ATTEMPT_PROGRESS") == "1":
            print(
                f"stage2_osqp_warm_resume variables={variable_count} "
                f"constraints={constraints.shape[0]} result_level=UNVERIFIED_HINT",
                file=sys.stderr,
                flush=True,
            )
    solver, solver_instance = configured_solver(
        scaling=settings.osqp_scaling,
        rho=settings.osqp_rho,
        max_iterations=settings.max_iterations,
        check_interval=settings.osqp_check_termination_interval,
    )
    if warm_x is None:
        solver.warm_start(x=stage1_seed)
    else:
        solver.warm_start(x=warm_x, y=warm_y)
    result = _solve_osqp_attempt(
        solver, solver_instance=solver_instance, attempts=attempts, on_attempt=report_attempt
    )
    if str(result.info.status).lower() != "solved" or result.x is None:
        fallback_status = str(result.info.status).lower()
        # OSQP may return a finite infeasibility certificate in ``y``.  It is
        # not an ADMM iterate for this feasible QP, and its finite ``x`` may
        # likewise be a sentinel rather than a usable primal iterate.
        fallback_seed = (
            stage1_seed
            if result.x is None or "infeasible" in fallback_status
            else np.asarray(result.x)
        )
        fallback_dual = (
            np.zeros(constraints.shape[0], dtype=np.float64)
            if "infeasible" in fallback_status
            else warm_dual(result)
        )
        solver, solver_instance = configured_solver(
            scaling=settings.osqp_fallback_scaling,
            rho=settings.osqp_fallback_rho,
            max_iterations=settings.max_iterations,
            check_interval=settings.osqp_check_termination_interval,
        )
        solver.warm_start(x=fallback_seed, y=fallback_dual)
        result = _solve_osqp_attempt(
            solver, solver_instance=solver_instance, attempts=attempts, on_attempt=report_attempt
        )
    if result.x is None:
        raise RuntimeError(f"OSQP_NOT_CONVERGED_OR_INVALID: {result.info.status}")
    fallback_candidate = np.asarray(result.x, dtype=np.float64)
    if fallback_candidate.shape != (variable_count,) or not np.all(np.isfinite(fallback_candidate)):
        raise RuntimeError(
            f"OSQP_NOT_CONVERGED_OR_INVALID: {result.info.status}; invalid returned iterate"
        )
    solver, solver_instance = configured_solver(
        scaling=settings.osqp_fallback_scaling,
        rho=settings.osqp_fallback_rho,
        max_iterations=settings.osqp_certification_iterations,
        check_interval=settings.osqp_certification_iterations,
    )
    certification_seed = fallback_candidate
    certification_dual = warm_dual(result)
    solver.warm_start(x=certification_seed, y=certification_dual)
    result = _solve_osqp_attempt(
        solver, solver_instance=solver_instance, attempts=attempts, on_attempt=report_attempt
    )
    if (
        os.environ.get("MC_E4_ACTIVE_SET_REPAIR") == "1"
        and not repair_attempted
        and not independently_publishable(result)
        and getattr(result, "x", None) is not None
        and getattr(result, "y", None) is not None
    ):
        repair_attempted = True
        repaired = repaired_solution(
            coordinate_scale * np.asarray(result.x, dtype=np.float64),
            coordinate_scale * np.asarray(result.y, dtype=np.float64),
        )
        if repaired is not None:
            return repaired
    for _ in range(_OSQP_OPERATIONAL_CONTINUATION_ROUNDS - 1):
        if independently_certified(result):
            break
        result = _solve_osqp_attempt(
            solver, solver_instance=solver_instance, attempts=attempts, on_attempt=report_attempt
        )
    restart_candidate = getattr(result, "x", None)
    if (
        not independently_certified(result)
        and restart_candidate is not None
        and np.asarray(restart_candidate).shape == (variable_count,)
        and np.all(np.isfinite(restart_candidate))
    ):
        # Preserve the primal candidate but discard a stalled ADMM dual state.
        # The restarted solver, QP, settings, and independent certificate are
        # identical to the preceding certification pass.
        solver, solver_instance = configured_solver(
            scaling=settings.osqp_fallback_scaling,
            rho=settings.osqp_fallback_rho,
            max_iterations=settings.osqp_certification_iterations,
            check_interval=settings.osqp_certification_iterations,
        )
        solver.warm_start(
            x=np.asarray(restart_candidate, dtype=np.float64),
            y=np.zeros(constraints.shape[0], dtype=np.float64),
        )
        result = _solve_osqp_attempt(
            solver, solver_instance=solver_instance, attempts=attempts, on_attempt=report_attempt
        )
        for _ in range(_OSQP_OPERATIONAL_CONTINUATION_ROUNDS - 1):
            if independently_certified(result):
                break
            result = _solve_osqp_attempt(
                solver,
                solver_instance=solver_instance,
                attempts=attempts,
                on_attempt=report_attempt,
            )
    if not independently_certified(result):
        # A long accelerator trajectory can degrade the otherwise feasible
        # Stage-1 optimum before canonicalization.  Retry the identical QP from
        # that original primal and a clean dual; acceptance still requires the
        # same independent scale-aware KKT certificate.
        solver, solver_instance = configured_solver(
            scaling=settings.osqp_fallback_scaling,
            rho=settings.osqp_fallback_rho,
            max_iterations=settings.osqp_certification_iterations,
            check_interval=settings.osqp_certification_iterations,
        )
        solver.warm_start(
            x=stage1_seed,
            y=np.zeros(constraints.shape[0], dtype=np.float64),
        )
        result = _solve_osqp_attempt(
            solver, solver_instance=solver_instance, attempts=attempts, on_attempt=report_attempt
        )
        for _ in range(_OSQP_OPERATIONAL_CONTINUATION_ROUNDS - 1):
            if independently_certified(result):
                break
            result = _solve_osqp_attempt(
                solver,
                solver_instance=solver_instance,
                attempts=attempts,
                on_attempt=report_attempt,
            )
    if not independently_certified(result):
        raise certificate_failure("certification", result)
    solver, solver_instance = configured_solver(
        scaling=settings.osqp_fallback_scaling,
        rho=settings.osqp_fallback_rho,
        max_iterations=settings.osqp_diagnostic_iterations,
        check_interval=settings.osqp_diagnostic_iterations,
    )
    diagnostic_seed = np.asarray(result.x, dtype=np.float64)
    diagnostic_dual = warm_dual(result)
    solver.warm_start(x=diagnostic_seed, y=diagnostic_dual)
    result = _solve_osqp_attempt(
        solver, solver_instance=solver_instance, attempts=attempts, on_attempt=report_attempt
    )
    for _ in range(_OSQP_OPERATIONAL_CONTINUATION_ROUNDS - 1):
        if independently_publishable(result):
            break
        result = _solve_osqp_attempt(
            solver, solver_instance=solver_instance, attempts=attempts, on_attempt=report_attempt
        )
    restart_candidate = getattr(result, "x", None)
    if (
        not independently_publishable(result)
        and restart_candidate is not None
        and np.asarray(restart_candidate).shape == (variable_count,)
        and np.all(np.isfinite(restart_candidate))
    ):
        # Diagnostic continuation can inherit a stalled ADMM dual or a primal
        # iterate that fails after nonnegative projection. Replay the identical
        # QP and settings from that primal with a clean dual before reporting an
        # execution failure; the independent certificate remains mandatory.
        solver, solver_instance = configured_solver(
            scaling=settings.osqp_fallback_scaling,
            rho=settings.osqp_fallback_rho,
            max_iterations=settings.osqp_diagnostic_iterations,
            check_interval=settings.osqp_diagnostic_iterations,
        )
        solver.warm_start(
            x=np.asarray(restart_candidate, dtype=np.float64),
            y=np.zeros(constraints.shape[0], dtype=np.float64),
        )
        result = _solve_osqp_attempt(
            solver, solver_instance=solver_instance, attempts=attempts, on_attempt=report_attempt
        )
        for _ in range(_OSQP_OPERATIONAL_CONTINUATION_ROUNDS - 1):
            if independently_publishable(result):
                break
            result = _solve_osqp_attempt(
                solver,
                solver_instance=solver_instance,
                attempts=attempts,
                on_attempt=report_attempt,
            )
    if not independently_publishable(result):
        raise certificate_failure("diagnostic", result, publication=True)
    final_metrics = certificate_metrics(result)
    if final_metrics is None or not final_metrics.passed:
        raise certificate_failure("canonical solution", result)
    canonical_candidate = coordinate_scale * np.asarray(result.x, dtype=np.float64)
    canonical_dual = coordinate_scale * np.asarray(result.y, dtype=np.float64)
    # OSQP may return entries just below zero while still satisfying the
    # registered scale-aware KKT envelope.  Persistent sparse couplings cannot
    # represent negative flow, so project those entries to the exact boundary
    # and independently re-certify the original QP before publishing them.
    if np.any(canonical_candidate < 0.0):
        canonical_candidate = np.maximum(canonical_candidate, 0.0)
        final_metrics = certificate_metrics_for_vectors(canonical_candidate, canonical_dual)
        if final_metrics is None or not final_metrics.passed:
            detail = (
                "certificate_metrics=unavailable"
                if final_metrics is None
                else _format_osqp_certificate(final_metrics)
            )
            raise RuntimeError(
                f"OSQP_NOT_CONVERGED_OR_INVALID: nonnegative-boundary projection; {detail}"
            )
    solution = np.zeros(rows.size, dtype=np.float64)
    solution[support] = canonical_candidate[:real_variable_count]
    return solution, tuple(attempts), final_metrics, canonical_dual


@dataclass(frozen=True, slots=True)
class _Stage1HighsSolve:
    """One prepared HiGHS Stage-1 solve for a single connected component."""

    incidence: csr_matrix
    capacities: NDArray[np.float64]
    scaled_benefit: NDArray[np.float64]
    objective_scale: float
    face_roundoff: float
    fallback: object
    seconds: float


def _run_stage1_highs(
    source_mass: NDArray[np.float64],
    target_mass: NDArray[np.float64],
    rows: NDArray[np.uint32],
    columns: NDArray[np.uint32],
    costs: NDArray[np.float64],
    *,
    kappa: float,
    source_count: int,
    target_count: int,
) -> _Stage1HighsSolve:
    """Solve one component as the identical real-benefit LP with HiGHS.

    Depends only on the registered component inputs, never on POT's result, so
    it may be started speculatively alongside the network simplex.
    """

    real_edge_count = int(rows.size)
    incidence_rows = np.concatenate(
        (rows.astype(np.int64), source_count + columns.astype(np.int64))
    )
    incidence_columns = np.concatenate(
        (
            np.arange(real_edge_count, dtype=np.int64),
            np.arange(real_edge_count, dtype=np.int64),
        )
    )
    incidence = csr_matrix(
        (
            np.ones(2 * real_edge_count, dtype=np.float64),
            (incidence_rows, incidence_columns),
        ),
        shape=(source_count + target_count, real_edge_count),
    )
    capacities = np.concatenate((source_mass, target_mass))
    benefit = kappa - costs
    smallest_benefit = float(np.min(benefit))
    largest_benefit = float(np.max(benefit))
    objective_scale = np.sqrt(smallest_benefit) * np.sqrt(largest_benefit)
    scaled_benefit = benefit / objective_scale
    face_roundoff = 4.0 * float(np.spacing(max(1.0, float(np.max(np.abs(scaled_benefit))))))
    started = time.monotonic()
    fallback = linprog(
        -scaled_benefit,
        A_ub=incidence,
        b_ub=capacities,
        bounds=(0.0, None),
        method="highs-ds",
        options={
            "primal_feasibility_tolerance": _SOLVER_TOLERANCE,
            "dual_feasibility_tolerance": _SOLVER_TOLERANCE,
            # Presolve cannot exploit this structure: every column carries
            # exactly two unit entries and an infinite upper bound, so no
            # implied-bound reasoning fires.  Measured on a 4M-column instance
            # it removed 534 of 4,000,000 columns while costing 20-25% of solve
            # time (94.7 s -> 75.0 s off, identical objective to 15 digits).
            "presolve": False,
        },
    )
    return _Stage1HighsSolve(
        incidence,
        capacities,
        scaled_benefit,
        float(objective_scale),
        face_roundoff,
        fallback,
        time.monotonic() - started,
    )


def _start_speculative_stage1_highs(
    source_mass: NDArray[np.float64],
    target_mass: NDArray[np.float64],
    rows: NDArray[np.uint32],
    columns: NDArray[np.uint32],
    costs: NDArray[np.float64],
    *,
    kappa: float,
    source_count: int,
    target_count: int,
) -> Callable[[], _Stage1HighsSolve]:
    """Begin the HiGHS solve now and return a blocking accessor for its result.

    The network simplex and HiGHS solve the same component from the same
    registered inputs, and today the fallback runs strictly *after* POT
    exhausts its ceiling, so a component that needs the fallback pays
    ``t_POT + t_HiGHS``.  Running them concurrently bounds that at
    ``max(t_POT, t_HiGHS)``.

    The *choice* stays deterministic: POT's result is always preferred when it
    certifies, and this accessor is consulted only on the existing fallback
    path.  Selecting whichever finished first would make the cached Stage-1
    flow depend on machine load and break byte-reproducibility of the component
    checkpoint payload.

    The worker is a daemon thread so an abandoned solve cannot hold the process
    open at exit; neither POT nor HiGHS supports cancellation, so an abandoned
    solve continues to occupy one core until the process ends.
    """

    box: dict[str, object] = {}

    def worker() -> None:
        try:
            box["value"] = _run_stage1_highs(
                source_mass,
                target_mass,
                rows,
                columns,
                costs,
                kappa=kappa,
                source_count=source_count,
                target_count=target_count,
            )
        except BaseException as error:  # re-raised on the consuming thread
            box["error"] = error

    thread = threading.Thread(target=worker, name="e4-stage1-highs", daemon=True)
    thread.start()

    def result() -> _Stage1HighsSolve:
        thread.join()
        error = box.get("error")
        if error is not None:
            raise cast(BaseException, error)
        return cast(_Stage1HighsSolve, box["value"])

    return result


def _solve_component_stage1(
    source_mass: NDArray[np.float64],
    target_mass: NDArray[np.float64],
    rows: NDArray[np.uint32],
    columns: NDArray[np.uint32],
    costs: NDArray[np.float64],
    *,
    kappa: float,
    solver_settings: TransportSolverSettings,
    warm_start: SparseComponentWarmStart | None = None,
) -> _SparseComponentStage1:
    """Solve and independently certify Stage 1 for one beneficial component."""

    try:
        from ot.lp.emd_wrap import check_result, emd_c_sparse
    except (ImportError, ModuleNotFoundError) as error:
        raise RuntimeError("POT sparse Stage-1 backend is unavailable") from error
    source_total = float(np.sum(source_mass, dtype=np.float64))
    target_total = float(np.sum(target_mass, dtype=np.float64))
    source_count = int(source_mass.size)
    target_count = int(target_mass.size)
    dummy_source = source_count
    dummy_target = target_count
    augmented_source_mass = np.ascontiguousarray(
        np.concatenate((source_mass, np.asarray([target_total], dtype=np.float64)))
    )
    augmented_target_mass = np.ascontiguousarray(
        np.concatenate((target_mass, np.asarray([source_total], dtype=np.float64)))
    )
    augmented_sources = np.ascontiguousarray(
        np.concatenate(
            (
                rows.astype(np.uint64),
                np.arange(source_count, dtype=np.uint64),
                np.full(target_count, dummy_source, dtype=np.uint64),
                np.asarray([dummy_source], dtype=np.uint64),
            )
        )
    )
    augmented_targets = np.ascontiguousarray(
        np.concatenate(
            (
                columns.astype(np.uint64),
                np.full(source_count, dummy_target, dtype=np.uint64),
                np.arange(target_count, dtype=np.uint64),
                np.asarray([dummy_target], dtype=np.uint64),
            )
        )
    )
    augmented_costs = np.ascontiguousarray(
        np.concatenate(
            (
                costs,
                np.full(source_count + target_count, kappa / 2.0, dtype=np.float64),
                np.asarray([0.0], dtype=np.float64),
            )
        ),
        dtype=np.float64,
    )
    augmented_keys = augmented_sources * np.uint64(target_count + 1) + augmented_targets
    augmented_order = np.argsort(augmented_keys, kind="stable")
    sorted_augmented_keys = augmented_keys[augmented_order]

    alpha_init: NDArray[np.float64] | None = None
    beta_init: NDArray[np.float64] | None = None
    if warm_start is not None and (
        warm_start.source_capacity_dual.shape == source_mass.shape
        and warm_start.target_capacity_dual.shape == target_mass.shape
        and np.isfinite(warm_start.prior_kappa)
        and np.all(np.isfinite(warm_start.source_capacity_dual))
        and np.all(np.isfinite(warm_start.target_capacity_dual))
    ):
        # This is the same feasible dummy-balanced dual, expressed in the
        # native augmented coordinates.  It is an operational seed only;
        # normal cold-equivalent certification remains mandatory.
        alpha_init = np.ascontiguousarray(
            np.concatenate((warm_start.prior_kappa / 2.0 - warm_start.source_capacity_dual, [0.0])),
            dtype=np.float64,
        )
        beta_init = np.ascontiguousarray(
            np.concatenate((warm_start.prior_kappa / 2.0 - warm_start.target_capacity_dual, [0.0])),
            dtype=np.float64,
        )

    def run_pot(
        alpha_seed: NDArray[np.float64] | None, beta_seed: NDArray[np.float64] | None
    ) -> tuple[object, float]:
        started = time.monotonic()
        result = emd_c_sparse(
            augmented_source_mass,
            augmented_target_mass,
            augmented_sources,
            augmented_targets,
            augmented_costs,
            max_iter=_pot_iteration_ceiling(source_count, target_count),
            alpha_init=alpha_seed,
            beta_init=beta_seed,
        )
        return result, time.monotonic() - started

    # Start the execution fallback concurrently.  It solves the same component
    # from the same registered inputs and does not depend on POT's result, so a
    # component that ends up needing it pays max(t_POT, t_HiGHS) instead of
    # t_POT + t_HiGHS.  POT remains the preferred estimator whenever it
    # certifies, so the selected solution never depends on which finished first.
    # Opt-in.  One worker is started per *fresh component* and a cell can hold
    # ~3,000 of them, each building O(E) incidence arrays; an abandoned worker on
    # the giant retains a ~70M-edge CSR for the remainder of the process.  The
    # daemon flag governs interpreter exit, not resource use, and there is no
    # concurrency or component-size bound yet.  With the raised POT ceiling the
    # fallback is rare, so speculation is requested explicitly, not paid for by
    # default.
    speculative_highs = (
        _start_speculative_stage1_highs(
            source_mass,
            target_mass,
            rows,
            columns,
            costs,
            kappa=kappa,
            source_count=source_count,
            target_count=target_count,
        )
        if os.environ.get("MC_E4_STAGE1_SPECULATIVE_HIGHS") == "1"
        else None
    )
    stage1_started = time.monotonic()
    result, pot_seconds = run_pot(alpha_init, beta_init)
    stage1_route = "POT_WARM" if alpha_init is not None else "POT_COLD"
    if alpha_init is not None:
        (
            warm_flow_sources,
            warm_flow_targets,
            warm_flow_values,
            warm_minimum_cost,
            warm_alpha,
            warm_beta,
            _warm_result_code,
        ) = result
        if not _pot_stage1_candidate_certificate_passes(
            certificate_tolerance=float(solver_settings.primary_tolerance),
            augmented_source_mass=augmented_source_mass,
            augmented_target_mass=augmented_target_mass,
            augmented_sources=augmented_sources,
            augmented_targets=augmented_targets,
            augmented_costs=augmented_costs,
            flow_sources=warm_flow_sources,
            flow_targets=warm_flow_targets,
            flow_values=warm_flow_values,
            minimum_cost=warm_minimum_cost,
            alpha=warm_alpha,
            beta=warm_beta,
            edge_order=augmented_order,
            sorted_edge_keys=sorted_augmented_keys,
        ):
            result, cold_seconds = run_pot(None, None)
            pot_seconds += cold_seconds
            stage1_route = "POT_WARM_COLD_RETRY"
    # Elapsed wall time is measured from ``stage1_started`` at each report site
    # below.  It must never be formed by adding backend durations: with
    # speculation enabled POT and HiGHS overlap, so ``pot_seconds +
    # stage1_highs_seconds`` exceeds the real elapsed interval and would
    # overstate the cost of the fallback path.  The per-backend durations are
    # retained separately in ``stage1_pot_seconds`` / ``stage1_highs_seconds``.
    stage1_seconds = time.monotonic() - stage1_started
    flow_sources, flow_targets, flow_values, minimum_cost, alpha, beta, result_code = result
    stage1_highs_seconds = 0.0
    is_max_iteration = int(result_code) == 3
    certified_max_iteration_candidate = (
        is_max_iteration
        and _pot_stage1_candidate_certificate_passes(
            certificate_tolerance=float(solver_settings.primary_tolerance),
            augmented_source_mass=augmented_source_mass,
            augmented_target_mass=augmented_target_mass,
            augmented_sources=augmented_sources,
            augmented_targets=augmented_targets,
            augmented_costs=augmented_costs,
            flow_sources=flow_sources,
            flow_targets=flow_targets,
            flow_values=flow_values,
            minimum_cost=minimum_cost,
            alpha=alpha,
            beta=beta,
            edge_order=augmented_order,
            sorted_edge_keys=sorted_augmented_keys,
        )
    )
    if is_max_iteration and not certified_max_iteration_candidate:
        # POT's sparse network simplex cannot resume after hitting its
        # operational iteration ceiling.  Re-solve only this connected
        # component as the identical real-benefit LP.  HiGHS is a certified
        # execution fallback, not a competing scientific estimator.
        real_edge_count = int(rows.size)
        prepared = (
            speculative_highs()
            if speculative_highs is not None
            else _run_stage1_highs(
                source_mass,
                target_mass,
                rows,
                columns,
                costs,
                kappa=kappa,
                source_count=source_count,
                target_count=target_count,
            )
        )
        incidence = prepared.incidence
        capacities = prepared.capacities
        scaled_benefit = prepared.scaled_benefit
        objective_scale = prepared.objective_scale
        face_roundoff = prepared.face_roundoff
        fallback = prepared.fallback
        stage1_highs_seconds = prepared.seconds
        if not fallback.success or fallback.x is None:
            raise RuntimeError(
                f"INVALID_STAGE1_CERTIFICATE: POT reached maximum iterations and "
                f"sparse HiGHS fallback failed: {fallback.message}"
            )
        stage1_flow = np.asarray(fallback.x, dtype=np.float64)
        source_target_dual_scaled = -np.asarray(fallback.ineqlin.marginals, dtype=np.float64)
        reduced_cost_scaled = np.asarray(fallback.lower.marginals, dtype=np.float64)
        stage1_scaled_benefit = float(scaled_benefit @ stage1_flow)
        stationarity = (
            -scaled_benefit
            + np.asarray(incidence.T @ source_target_dual_scaled, dtype=np.float64)
            - reduced_cost_scaled
        )
        capacity_use = np.asarray(incidence @ stage1_flow, dtype=np.float64)
        structurally_invalid = (
            stage1_flow.shape != (real_edge_count,)
            or not np.all(np.isfinite(stage1_flow))
            or not np.all(np.isfinite(capacity_use))
            or not np.all(np.isfinite(source_target_dual_scaled))
            or not np.all(np.isfinite(reduced_cost_scaled))
            or not np.all(np.isfinite(stationarity))
            or not np.isfinite(float(fallback.fun))
        )
        metrics = None
        if not structurally_invalid:
            metrics = _highs_certificate_metrics(
                candidate=stage1_flow,
                capacity_use=capacity_use,
                capacities=capacities,
                benefit=scaled_benefit,
                source_target_dual=source_target_dual_scaled,
                reduced_cost=reduced_cost_scaled,
                stationarity=stationarity,
                reported_minimum=float(fallback.fun),
                epsilon_abs=float(solver_settings.primary_tolerance),
                epsilon_rel=float(solver_settings.primary_tolerance),
            )
        if structurally_invalid or metrics is None or not metrics.passed:
            detail = (
                "certificate_metrics=unavailable"
                if metrics is None
                else _format_osqp_certificate(metrics)
            )
            raise RuntimeError(
                "INVALID_STAGE1_CERTIFICATE: sparse HiGHS fallback certificate failed "
                f"validation; {detail}"
            )
        stage1_benefit = objective_scale * stage1_scaled_benefit
        source_capacity_dual = np.maximum(
            objective_scale * source_target_dual_scaled[:source_count], 0.0
        )
        target_capacity_dual = np.maximum(
            objective_scale * source_target_dual_scaled[source_count:], 0.0
        )
        reduced_cost_scale = max(
            float(np.max(np.abs(scaled_benefit), initial=0.0)),
            float(
                np.max(
                    np.abs(stationarity + scaled_benefit + reduced_cost_scaled),
                    initial=0.0,
                )
            ),
            float(np.max(np.abs(reduced_cost_scaled), initial=0.0)),
        )
        reduced_cost_zero_tolerance = max(
            face_roundoff,
            _SOLVER_TOLERANCE + _SOLVER_TOLERANCE * reduced_cost_scale,
        )
        retained = reduced_cost_scaled <= reduced_cost_zero_tolerance
        return _SparseComponentStage1(
            stage1_flow,
            stage1_benefit,
            source_capacity_dual,
            target_capacity_dual,
            retained,
            SparseComponentDiagnostic(
                source_count,
                target_count,
                real_edge_count,
                "UNIQUENESS_UNCERTAIN",
                int(np.count_nonzero(retained)),
                time.monotonic() - stage1_started,
                0.0,
                int(result_code),
                pot_seconds,
                stage1_highs_seconds,
                "POT_MAX_ITER_HIGHS_SPECULATIVE"
                if speculative_highs is not None
                else "POT_MAX_ITER_HIGHS",
            ),
            metrics,
        )
    if not certified_max_iteration_candidate and check_result(result_code) is not None:
        raise RuntimeError("INVALID_STAGE1_CERTIFICATE: POT did not terminate optimally")
    flow_sources = np.asarray(flow_sources, dtype=np.uint64)
    flow_targets = np.asarray(flow_targets, dtype=np.uint64)
    flow_values = np.asarray(flow_values, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    augmented_flow = _edge_flow_vector(
        augmented_sources,
        augmented_targets,
        target_count + 1,
        flow_sources,
        flow_targets,
        flow_values,
        edge_order=augmented_order,
        sorted_edge_keys=sorted_augmented_keys,
    )
    source_use = np.zeros(source_count + 1, dtype=np.float64)
    target_use = np.zeros(target_count + 1, dtype=np.float64)
    np.add.at(source_use, flow_sources.astype(np.int64), flow_values)
    np.add.at(target_use, flow_targets.astype(np.int64), flow_values)
    primal_cost = float(augmented_costs @ augmented_flow)
    reduced_cost = augmented_costs - alpha[augmented_sources] - beta[augmented_targets]
    dual_cost = float(augmented_source_mass @ alpha + augmented_target_mass @ beta)
    # Registered Stage-1 envelope.  Both Stage-1 branches certify against the
    # same documented primary tolerance instead of the module's 1e-9 constant,
    # so the same LP is held to one standard by POT and by HiGHS.
    # The support selector below deliberately keeps _SOLVER_TOLERANCE: widening
    # it would admit FEWER edges to the complementary-slackness check.
    stage1_tolerance = float(solver_settings.primary_tolerance)
    if (
        np.any(flow_values < -stage1_tolerance)
        or np.max(np.abs(source_use - augmented_source_mass), initial=0.0) > stage1_tolerance
        or np.max(np.abs(target_use - augmented_target_mass), initial=0.0) > stage1_tolerance
        or abs(primal_cost - float(minimum_cost)) > stage1_tolerance
        or abs(dual_cost - float(minimum_cost)) > stage1_tolerance
        or np.min(reduced_cost, initial=0.0) < -stage1_tolerance
        or np.max(np.abs(reduced_cost[augmented_flow > _SOLVER_TOLERANCE]), initial=0.0)
        > stage1_tolerance
    ):
        raise RuntimeError("INVALID_STAGE1_CERTIFICATE: sparse POT certificate failed validation")
    real_edge_count = int(rows.size)
    stage1_flow = augmented_flow[:real_edge_count]
    benefit = kappa - costs
    stage1_benefit = (kappa / 2.0) * (source_total + target_total) - float(minimum_cost)
    if abs(float(benefit @ stage1_flow) - stage1_benefit) > _SOLVER_TOLERANCE:
        raise RuntimeError("INVALID_STAGE1_CERTIFICATE: dummy-balanced objective mismatch")
    source_capacity_dual = (kappa / 2.0) - alpha[:source_count] - beta[dummy_target]
    target_capacity_dual = (kappa / 2.0) - alpha[dummy_source] - beta[:target_count]
    benefit_slack = (
        source_capacity_dual[rows.astype(np.int64)]
        + target_capacity_dual[columns.astype(np.int64)]
        - benefit
    )
    if (
        np.min(source_capacity_dual, initial=0.0) < -_SOLVER_TOLERANCE
        or np.min(target_capacity_dual, initial=0.0) < -_SOLVER_TOLERANCE
        or np.max(np.abs(benefit_slack - reduced_cost[:real_edge_count]), initial=0.0)
        > _SOLVER_TOLERANCE
    ):
        raise RuntimeError("INVALID_STAGE1_CERTIFICATE: real capacity dual conversion failed")
    source_capacity_dual = np.maximum(source_capacity_dual, 0.0)
    target_capacity_dual = np.maximum(target_capacity_dual, 0.0)
    uniqueness = _real_coupling_unique(
        real_edge_count=real_edge_count,
        source_count=source_count,
        target_count=target_count,
        augmented_sources=augmented_sources,
        augmented_targets=augmented_targets,
        augmented_flow=augmented_flow,
        reduced_cost=reduced_cost,
    )
    if uniqueness == "CERTIFIED_UNIQUE":
        return _SparseComponentStage1(
            stage1_flow,
            stage1_benefit,
            source_capacity_dual,
            target_capacity_dual,
            np.zeros(real_edge_count, dtype=np.bool_),
            SparseComponentDiagnostic(
                source_count,
                target_count,
                real_edge_count,
                "CERTIFIED_UNIQUE",
                0,
                stage1_seconds,
                0.0,
                int(result_code),
                pot_seconds,
                stage1_highs_seconds,
                stage1_route,
            ),
            None,
            stage1_flow.copy(),
        )
    retained = reduced_cost[:real_edge_count] <= _SOLVER_TOLERANCE
    return _SparseComponentStage1(
        stage1_flow,
        stage1_benefit,
        source_capacity_dual,
        target_capacity_dual,
        retained,
        SparseComponentDiagnostic(
            source_count,
            target_count,
            real_edge_count,
            uniqueness,
            int(np.count_nonzero(retained)),
            stage1_seconds,
            0.0,
            int(result_code),
            pot_seconds,
            stage1_highs_seconds,
            stage1_route,
        ),
        None,
    )


def solve_sparse_partial_coupling(
    source_mass: ArrayLike,
    target_mass: ArrayLike,
    source_index: ArrayLike,
    target_index: ArrayLike,
    cost: ArrayLike,
    *,
    kappa: float,
    solver_settings: TransportSolverSettings | None = None,
    stage1_warm_start: SparsePartialCoupling | None = None,
    component_checkpoints: Mapping[ComponentSignature, SparseComponentCheckpoint] | None = None,
    on_component_checkpoint: Callable[[SparseComponentCheckpoint], None] | None = None,
    stage2_face_checkpoint_loader: Callable[
        [ComponentSignature, Stage2FaceIdentity], Stage2FaceCheckpoint | None
    ]
    | None = None,
    on_stage2_face_checkpoint: Callable[[ComponentSignature, Stage2FaceCheckpoint], None]
    | None = None,
    stage2_warm_iterate_loader: Callable[
        [ComponentSignature, Stage2FaceIdentity],
        tuple[NDArray[np.float64], NDArray[np.float64]] | None
    ]
    | None = None,
    on_stage2_warm_iterate: Callable[
        [ComponentSignature, Stage2FaceIdentity, NDArray[np.float64], NDArray[np.float64]], None
    ]
    | None = None,
    on_fresh_stage1_component: Callable[[SparseStage1ComponentCapture], None] | None = None,
    on_fresh_stage1_component_signature: Callable[[ComponentSignature], None] | None = None,
    capture_component_signatures: Collection[ComponentSignature] | None = None,
    result_requirement: Literal[
        "canonical", "qualification_t", "stage1_representative"
    ] = "canonical",
    _validated_candidate_graph: bool = False,
) -> SparsePartialCoupling | CertifiedTransportedMass:
    """Solve exact sparse partial OT by beneficial components, POT, then OSQP if needed."""

    settings = solver_settings or TransportSolverSettings()
    if result_requirement not in {"canonical", "qualification_t", "stage1_representative"}:
        raise ValueError("sparse transport result requirement is invalid")
    source = _mass_vector(source_mass, "source")
    target = _mass_vector(target_mass, "target")
    raw_rows = np.asarray(source_index)
    raw_columns = np.asarray(target_index)
    costs = np.asarray(cost, dtype=np.float64)
    if (
        raw_rows.ndim != 1
        or raw_columns.ndim != 1
        or costs.ndim != 1
        or raw_rows.shape != raw_columns.shape
        or raw_rows.shape != costs.shape
    ):
        raise ValueError("sparse candidate coordinates and costs must be aligned vectors")
    if not np.issubdtype(raw_rows.dtype, np.integer) or not np.issubdtype(
        raw_columns.dtype, np.integer
    ):
        raise ValueError("sparse candidate coordinates must be integer vectors")
    rows64 = np.asarray(raw_rows, dtype=np.int64)
    columns64 = np.asarray(raw_columns, dtype=np.int64)
    if (
        np.any(rows64 < 0)
        or np.any(rows64 >= source.size)
        or np.any(columns64 < 0)
        or np.any(columns64 >= target.size)
    ):
        raise ValueError("sparse candidate coordinates must lie in the atom inventories")
    if (
        not _validated_candidate_graph
        and rows64.size
        and np.unique(rows64 * np.int64(target.size) + columns64).size != rows64.size
    ):
        raise ValueError("sparse candidate coordinates must be unique")
    if not np.all(np.isfinite(costs)):
        raise ValueError("sparse candidate costs must be finite")
    if np.any(costs < -_SOLVER_TOLERANCE) or np.any(costs > 1.0 + _SOLVER_TOLERANCE):
        raise ValueError("sparse candidate costs must lie in [0, 1]")
    if not np.isfinite(kappa) or not 0.0 < kappa < 1.0:
        raise ValueError("kappa must lie strictly between zero and one")
    if source.size > np.iinfo(np.uint32).max or target.size > np.iinfo(np.uint32).max:
        raise ValueError("active sparse graph exceeds uint32 internal indexing")
    beneficial = (costs < kappa) & (source[rows64] > 0.0) & (target[columns64] > 0.0)
    rows = rows64[beneficial].astype(np.uint32, copy=False)
    columns = columns64[beneficial].astype(np.uint32, copy=False)
    costs = np.ascontiguousarray(np.clip(costs[beneficial], 0.0, 1.0), dtype=np.float64)
    if rows.size == 0:
        if result_requirement == "qualification_t":
            return CertifiedTransportedMass(0.0, 0.0, 0.0, ())
        return SparsePartialCoupling(
            np.empty(0, dtype=np.uint32),
            np.empty(0, dtype=np.uint32),
            np.empty(0, dtype=np.float64),
            0.0,
            0.0,
            (),
            np.zeros(source.size, dtype=np.float64),
            np.zeros(target.size, dtype=np.float64),
        )
    output_rows: list[NDArray[np.uint32]] = []
    output_columns: list[NDArray[np.uint32]] = []
    output_flow: list[NDArray[np.float64]] = []
    stage1_total = 0.0
    achieved_total = 0.0
    diagnostics: list[SparseComponentDiagnostic] = []
    source_capacity_dual = np.zeros(source.size, dtype=np.float64)
    target_capacity_dual = np.zeros(target.size, dtype=np.float64)
    component_edge_groups = _component_edge_indices(rows, columns, source.size, target.size)
    component_warm_starts: list[SparseComponentWarmStart] = []
    capture_component_index: int | None = None
    if on_fresh_stage1_component is not None:
        if capture_component_signatures is None:
            capture_component_index = max(
                range(len(component_edge_groups)),
                key=lambda index: int(component_edge_groups[index].size),
            )
        else:
            eligible = frozenset(capture_component_signatures)
            for index, edge_indices in enumerate(component_edge_groups):
                component_rows_global = rows[edge_indices]
                component_columns_global = columns[edge_indices]
                source_nodes = np.unique(component_rows_global)
                target_nodes = np.unique(component_columns_global)
                component_signature = _component_signature(
                    source_nodes,
                    target_nodes,
                    component_rows_global,
                    component_columns_global,
                    costs[edge_indices],
                )
                if component_signature not in eligible or (
                    capture_component_index is not None
                    and component_edge_groups[capture_component_index].size >= edge_indices.size
                ):
                    continue
                capture_component_index = index

    def matching_warm_start(
        source_nodes: NDArray[np.uint32],
        target_nodes: NDArray[np.uint32],
        component_rows: NDArray[np.uint32],
        component_columns: NDArray[np.uint32],
        component_cost: NDArray[np.float64],
    ) -> SparseComponentWarmStart | None:
        if stage1_warm_start is None:
            return None
        return _expanded_component_warm_start(
            stage1_warm_start,
            source_nodes=source_nodes,
            target_nodes=target_nodes,
            current_rows=component_rows,
            current_columns=component_columns,
            current_costs=component_cost,
            kappa=kappa,
        )

    def solve_component(
        edge_indices: NDArray[np.int32],
        component_index: int,
    ) -> tuple[
        NDArray[np.uint32],
        NDArray[np.uint32],
        NDArray[np.float64],
        float,
        SparseComponentDiagnostic,
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.uint32],
        NDArray[np.uint32],
        float,
        ComponentSignature,
        tuple[float, float, float],
    ]:
        component_rows_global = rows[edge_indices]
        component_columns_global = columns[edge_indices]
        source_nodes = np.unique(component_rows_global)
        target_nodes = np.unique(component_columns_global)
        local_rows = np.searchsorted(source_nodes, component_rows_global).astype(np.uint32)
        local_columns = np.searchsorted(target_nodes, component_columns_global).astype(np.uint32)
        component_cost = costs[edge_indices]
        component_signature = _component_signature(
            source_nodes,
            target_nodes,
            component_rows_global,
            component_columns_global,
            component_cost,
        )
        checkpoint = (
            component_checkpoints.get(component_signature)
            if component_checkpoints is not None
            else None
        )

        def flow_is_currently_feasible(flow: NDArray[np.float64]) -> bool:
            local_source_use = np.zeros(source_nodes.size, dtype=np.float64)
            local_target_use = np.zeros(target_nodes.size, dtype=np.float64)
            np.add.at(local_source_use, local_rows.astype(np.int64), flow)
            np.add.at(local_target_use, local_columns.astype(np.int64), flow)
            tolerance = max(settings.primary_tolerance, settings.canonical_tolerance)
            return bool(
                np.all(np.isfinite(flow))
                and not np.any(flow < -_SOLVER_TOLERANCE)
                and np.all(local_source_use <= source[source_nodes.astype(np.int64)] + tolerance)
                and np.all(local_target_use <= target[target_nodes.astype(np.int64)] + tolerance)
            )

        def benefit_matches_stage1(flow: NDArray[np.float64], benefit: float) -> bool:
            achieved = float((kappa - component_cost) @ flow)
            scale = max(1.0, abs(achieved), abs(benefit))
            tolerance = max(settings.primary_tolerance, settings.canonical_tolerance)
            return abs(achieved - benefit) <= tolerance * scale

        if checkpoint is not None and (
            checkpoint.result_level == "OSQP_WARM_ITERATE"
            or not np.array_equal(checkpoint.source_nodes, source_nodes)
            or not np.array_equal(checkpoint.target_nodes, target_nodes)
            or checkpoint.stage1_flow.shape != component_cost.shape
            or checkpoint.retained.shape != component_cost.shape
            or checkpoint.source_capacity_dual.shape != source_nodes.shape
            or checkpoint.target_capacity_dual.shape != target_nodes.shape
            or not np.isfinite(checkpoint.stage1_benefit)
            or not np.all(np.isfinite(checkpoint.stage1_flow))
            or not np.all(np.isfinite(checkpoint.source_capacity_dual))
            or not np.all(np.isfinite(checkpoint.target_capacity_dual))
            or not flow_is_currently_feasible(checkpoint.stage1_flow)
            or not benefit_matches_stage1(checkpoint.stage1_flow, checkpoint.stage1_benefit)
            or (
                checkpoint.result_level == "CERTIFIED_CANONICAL_COMPONENT"
                and (
                    checkpoint.canonical_flow is None
                    or (
                        checkpoint.diagnostic.canonical_status != "CERTIFIED_UNIQUE"
                        and (
                            checkpoint.certificate_metrics is None
                            or not checkpoint.certificate_metrics.passed
                        )
                    )
                    or not flow_is_currently_feasible(checkpoint.canonical_flow)
                    or not benefit_matches_stage1(
                        checkpoint.canonical_flow, checkpoint.stage1_benefit
                    )
                )
            )
        ):
            raise ValueError("INVALID_E4_COMPONENT_CHECKPOINT")
        if checkpoint is None:
            component_source_mass = np.ascontiguousarray(
                source[source_nodes.astype(np.int64)], dtype=np.float64
            )
            component_target_mass = np.ascontiguousarray(
                target[target_nodes.astype(np.int64)], dtype=np.float64
            )
            stage1 = _solve_component_stage1(
                component_source_mass,
                component_target_mass,
                local_rows,
                local_columns,
                component_cost,
                kappa=kappa,
                solver_settings=settings,
                warm_start=matching_warm_start(
                    source_nodes,
                    target_nodes,
                    component_rows_global,
                    component_columns_global,
                    component_cost,
                ),
            )
            if on_fresh_stage1_component_signature is not None:
                on_fresh_stage1_component_signature(component_signature)
            if on_fresh_stage1_component is not None and component_index == capture_component_index:
                on_fresh_stage1_component(
                    SparseStage1ComponentCapture(
                        component_source_mass.copy(),
                        component_target_mass.copy(),
                        local_rows.copy(),
                        local_columns.copy(),
                        component_cost.copy(),
                        float(kappa),
                        stage1.flow.copy(),
                        float(stage1.benefit),
                        stage1.source_capacity_dual.copy(),
                        stage1.target_capacity_dual.copy(),
                        component_signature,
                    )
                )
            checkpoint = SparseComponentCheckpoint(
                component_signature,
                (
                    "CERTIFIED_CANONICAL_COMPONENT"
                    if stage1.canonical_flow is not None and result_requirement == "canonical"
                    else "CERTIFIED_STAGE1"
                ),
                source_nodes.copy(),
                target_nodes.copy(),
                stage1.flow.copy(),
                stage1.benefit,
                stage1.source_capacity_dual.copy(),
                stage1.target_capacity_dual.copy(),
                stage1.retained.copy(),
                stage1.diagnostic,
                stage1.certificate_metrics,
                (
                    None
                    if stage1.canonical_flow is None or result_requirement == "qualification_t"
                    else stage1.canonical_flow.copy()
                ),
            )
            if on_component_checkpoint is not None:
                on_component_checkpoint(checkpoint)
        certified_transport = _certified_component_transported_mass(
            np.ascontiguousarray(source[source_nodes.astype(np.int64)], dtype=np.float64),
            np.ascontiguousarray(target[target_nodes.astype(np.int64)], dtype=np.float64),
            local_rows,
            local_columns,
            component_cost,
            kappa=kappa,
            checkpoint=checkpoint,
            solver_settings=settings,
        )
        if result_requirement == "qualification_t" and certified_transport is not None:
            if checkpoint.result_level == "CERTIFIED_STAGE1":
                checkpoint = replace(checkpoint, result_level="CERTIFIED_T_ONLY")
                if on_component_checkpoint is not None:
                    on_component_checkpoint(checkpoint)
            return (
                np.empty(0, dtype=np.uint32),
                np.empty(0, dtype=np.uint32),
                np.empty(0, dtype=np.float64),
                checkpoint.stage1_benefit,
                checkpoint.diagnostic,
                checkpoint.source_capacity_dual,
                checkpoint.target_capacity_dual,
                source_nodes,
                target_nodes,
                checkpoint.stage1_benefit,
                component_signature,
                certified_transport,
            )
        if result_requirement == "stage1_representative":
            if not _stage1_representative_certificate_passes(
                source_mass=np.ascontiguousarray(
                    source[source_nodes.astype(np.int64)], dtype=np.float64
                ),
                target_mass=np.ascontiguousarray(
                    target[target_nodes.astype(np.int64)], dtype=np.float64
                ),
                rows=local_rows,
                columns=local_columns,
                costs=component_cost,
                kappa=kappa,
                checkpoint=checkpoint,
                solver_settings=settings,
            ):
                raise RuntimeError("INVALID_STAGE1_REPRESENTATIVE_CERTIFICATE")
            solution = checkpoint.stage1_flow.copy()
            diagnostic = checkpoint.diagnostic
            # Do not relabel or rewrite the component checkpoint: it remains
            # reusable Stage-1 operational state.  The append-only, full-path
            # representative cache records this consumer's distinct semantics.
        elif checkpoint.result_level == "CERTIFIED_CANONICAL_COMPONENT":
            if (
                checkpoint.canonical_flow is None
                or checkpoint.canonical_flow.shape != component_cost.shape
            ):
                raise ValueError("INVALID_E4_COMPONENT_CHECKPOINT")
            solution = checkpoint.canonical_flow.copy()
            diagnostic = checkpoint.diagnostic
        elif (
            result_requirement != "stage1_representative"
            and checkpoint.diagnostic.canonical_status == "CERTIFIED_UNIQUE"
        ):
            solution = checkpoint.stage1_flow.copy()
            diagnostic = checkpoint.diagnostic
            checkpoint = replace(
                checkpoint,
                result_level="CERTIFIED_CANONICAL_COMPONENT",
                canonical_flow=solution.copy(),
            )
            if on_component_checkpoint is not None:
                on_component_checkpoint(checkpoint)
        elif result_requirement != "stage1_representative":
            stage2_started = time.monotonic()
            solution, attempts, certificate_metrics = _canonicalize_component_osqp(
                np.ascontiguousarray(source[source_nodes.astype(np.int64)], dtype=np.float64),
                np.ascontiguousarray(target[target_nodes.astype(np.int64)], dtype=np.float64),
                local_rows,
                local_columns,
                kappa - component_cost,
                checkpoint.stage1_flow,
                checkpoint.stage1_benefit,
                checkpoint.retained,
                settings,
                stage2_face_checkpoint_loader=(
                    None
                    if stage2_face_checkpoint_loader is None
                    else lambda face_identity: stage2_face_checkpoint_loader(
                        component_signature, face_identity
                    )
                ),
                on_stage2_face_checkpoint=(
                    None
                    if on_stage2_face_checkpoint is None
                    else lambda face_checkpoint: on_stage2_face_checkpoint(
                        component_signature, face_checkpoint
                    )
                ),
                stage2_warm_iterate_loader=(
                    None
                    if stage2_warm_iterate_loader is None
                    else lambda face_identity: stage2_warm_iterate_loader(
                        component_signature, face_identity
                    )
                ),
                on_stage2_warm_iterate=(
                    None
                    if on_stage2_warm_iterate is None
                    else lambda face_identity, x, y: on_stage2_warm_iterate(
                        component_signature, face_identity, x, y
                    )
                ),
            )
            diagnostic = replace(
                checkpoint.diagnostic,
                stage2_seconds=time.monotonic() - stage2_started,
                osqp_attempts=attempts,
            )
            checkpoint = replace(
                checkpoint,
                result_level="CERTIFIED_CANONICAL_COMPONENT",
                diagnostic=diagnostic,
                canonical_flow=solution.copy(),
                certificate_metrics=certificate_metrics,
            )
            if on_component_checkpoint is not None:
                on_component_checkpoint(checkpoint)
        stage1_benefit = checkpoint.stage1_benefit
        component_source_dual = checkpoint.source_capacity_dual
        component_target_dual = checkpoint.target_capacity_dual
        positive = solution > 0.0
        return (
            component_rows_global[positive],
            component_columns_global[positive],
            solution[positive],
            stage1_benefit,
            diagnostic,
            component_source_dual,
            component_target_dual,
            source_nodes,
            target_nodes,
            float((kappa - component_cost) @ solution),
            component_signature,
            (
                float(np.sum(solution, dtype=np.float64)),
                float(np.sum(solution, dtype=np.float64)),
                float(np.sum(solution, dtype=np.float64)),
            ),
        )

    component_transports: list[tuple[ComponentSignature, tuple[float, float, float]]] = []
    for (
        positive_rows,
        positive_columns,
        positive_flow,
        stage1_benefit,
        diagnostic,
        component_source_dual,
        component_target_dual,
        source_nodes,
        target_nodes,
        achieved_benefit,
        component_signature,
        component_transport,
    ) in (
        solve_component(group, component_index)
        for component_index, group in enumerate(component_edge_groups)
    ):
        component_transports.append((component_signature, component_transport))
        if result_requirement == "qualification_t":
            continue
        output_rows.append(positive_rows)
        output_columns.append(positive_columns)
        output_flow.append(positive_flow)
        stage1_total += stage1_benefit
        achieved_total += achieved_benefit
        diagnostics.append(diagnostic)
        source_capacity_dual[source_nodes.astype(np.int64)] = component_source_dual
        target_capacity_dual[target_nodes.astype(np.int64)] = component_target_dual
        component_warm_starts.append(
            SparseComponentWarmStart(
                source_nodes.copy(),
                target_nodes.copy(),
                component_source_dual.copy(),
                component_target_dual.copy(),
                float(kappa),
                component_signature,
            )
        )
    if result_requirement == "qualification_t":
        ordered = sorted(component_transports, key=lambda item: _component_order_key(item[0]))
        return CertifiedTransportedMass(
            float(np.sum([item[1][0] for item in ordered], dtype=np.float64)),
            float(np.sum([item[1][1] for item in ordered], dtype=np.float64)),
            float(np.sum([item[1][2] for item in ordered], dtype=np.float64)),
            tuple(item[0] for item in ordered),
        )
    final_rows = np.concatenate(output_rows) if output_rows else np.empty(0, dtype=np.uint32)
    final_columns = (
        np.concatenate(output_columns) if output_columns else np.empty(0, dtype=np.uint32)
    )
    final_flow = np.concatenate(output_flow) if output_flow else np.empty(0, dtype=np.float64)
    if final_rows.size:
        order = np.lexsort((final_columns, final_rows))
        final_rows = final_rows[order]
        final_columns = final_columns[order]
        final_flow = final_flow[order]
    component_level = (
        "CERTIFIED_STAGE1_REPRESENTATIVE"
        if result_requirement == "stage1_representative"
        else "CERTIFIED_CANONICAL_COMPONENT"
    )
    return SparsePartialCoupling(
        final_rows,
        final_columns,
        final_flow,
        achieved_total,
        stage1_total,
        tuple(diagnostics),
        source_capacity_dual,
        target_capacity_dual,
        tuple(component_warm_starts),
        tuple(component_level for _ in diagnostics),
    )
