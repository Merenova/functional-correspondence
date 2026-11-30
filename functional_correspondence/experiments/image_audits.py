"""Bounded image-model (section 6.2) audits on already-computed functional effects.

This module contains only the scientific array computation used by the image-model experiment.
Endpoint loading, image materialization, and execution scheduling remain
adapters; proposal, cache, and lifecycle infrastructure are not part of
this core.
"""

from __future__ import annotations

# NumPy and SciPy expose dynamic scalar types at this numerical boundary.
# pyright: reportAny=false, reportUnknownArgumentType=false
from dataclasses import dataclass
from typing import Literal

import numpy as np
import osqp
from numpy.typing import ArrayLike, NDArray
from scipy import sparse
from scipy.stats import rankdata

from functional_correspondence.correspondence.amount_role import (
    UndefinedRoleError,
    functional_amount,
    normalize_mass,
    role_cost,
    role_moment,
)
from functional_correspondence.correspondence.item_profiles import _tree_sum
from functional_correspondence.experiments.coupling_paths import (
    CorrespondencePath,
    evaluate_correspondence_path,
)
from pipeline.transport.solver import TransportSolverSettings

D1_KAPPAS = (
    0.002,
    0.004,
    0.01,
    0.02,
    0.03,
    0.05,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.45,
    0.5,
    0.55,
    0.6,
    0.65,
    0.7,
    0.75,
    0.8,
    0.85,
    0.9,
    0.95,
)
D1_PRIMARY_KAPPA = 0.2


@dataclass(frozen=True, slots=True)
class FidelityBin:
    """Exact-fidelity summary for one registered first-order cost region."""

    lower: float
    upper: float
    defined_count: int
    undefined_count: int
    mae: float | None
    median_signed_error: float | None
    spearman: float | None
    spearman_reason: str | None


@dataclass(frozen=True, slots=True)
class ExactFidelity:
    """Direct Cartesian comparison of frozen ``K^FO`` with held-out ``K^exact``."""

    first_order_cost: NDArray[np.float64]
    first_order_defined: NDArray[np.bool_]
    exact_cost: NDArray[np.float64]
    source_exact_defined: NDArray[np.bool_]
    target_exact_defined: NDArray[np.bool_]
    pair_defined: NDArray[np.bool_]
    absolute_error: NDArray[np.float64]
    signed_error: NDArray[np.float64]
    defined_pair_count: int
    undefined_pair_count: int
    mae: float | None
    mean_signed_error: float | None
    spearman: float | None
    spearman_reason: str | None
    bins: tuple[FidelityBin, ...]


@dataclass(frozen=True, slots=True)
class D1FlowPair:
    """One positive-flow pair selected at the registered primary kappa."""

    source_atom_id: str
    target_atom_id: str
    flow: float


@dataclass(frozen=True, slots=True)
class D1RestrictedAudit:
    """The complete bounded image-model result before report formatting."""

    status: Literal["COMPLETE", "UNAVAILABLE"]
    reason: str | None
    source_atom_ids: tuple[str, ...]
    target_atom_ids: tuple[str, ...]
    source_amount: NDArray[np.float64]
    target_amount: NDArray[np.float64]
    source_mass: NDArray[np.float64]
    target_mass: NDArray[np.float64]
    first_order_cost: NDArray[np.float64]
    source_role_defined: NDArray[np.bool_]
    target_role_defined: NDArray[np.bool_]
    exact_fidelity: ExactFidelity
    path: CorrespondencePath | None
    top_pairs: tuple[D1FlowPair, ...]


@dataclass(frozen=True, slots=True)
class SimplexFit:
    """Canonical coefficient fit on the registered nonnegative dose simplex."""

    coefficients: NDArray[np.float64]
    primary_residual: float


@dataclass(frozen=True, slots=True)
class ExactAdjudicationMetrics:
    """Continuous held-out evidence with zero-energy states kept explicit."""

    status: str
    normalized_error: float | None
    signed_alignment: float | None


def vector_amount_and_mass(
    effects: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Reduce atom-by-item-by-coordinate effects into registered amount and mass."""

    values = _effects(effects, "vector_effects")
    amount = np.mean(_effect_norms(values), axis=1, dtype=np.float64)
    total = float(np.sum(amount, dtype=np.float64))
    if total == 0.0:
        raise ValueError("no_positive_amount_mass")
    return amount, amount / total


def minimum_flow_prefix(
    atom_ids: tuple[str, ...],
    flow: ArrayLike,
    *,
    coverage: float = 0.95,
) -> tuple[str, ...]:
    """Select the canonical shortest positive-flow prefix reaching coverage."""

    values = np.asarray(flow, dtype=np.float64)
    ids = _atom_ids(atom_ids, len(atom_ids), "flow")
    if values.shape != (len(ids),) or not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("flow must be one finite nonnegative value per atom")
    if not np.isfinite(coverage) or not 0.0 < coverage <= 1.0:
        raise ValueError("coverage must lie in (0, 1]")
    total = float(np.sum(values, dtype=np.float64))
    if total == 0.0:
        return ()
    order = sorted(
        range(len(ids)),
        key=lambda index: (-values[index], ids[index].encode("utf-8")),
    )
    selected: list[str] = []
    cumulative = 0.0
    threshold = coverage * total
    for index in order:
        if values[index] == 0.0:
            break
        selected.append(ids[index])
        cumulative += float(values[index])
        if cumulative >= threshold:
            break
    return tuple(selected)


def _run_coefficient_osqp(
    quadratic: sparse.csc_matrix,
    linear: NDArray[np.float64],
    constraints: sparse.csc_matrix,
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    settings: TransportSolverSettings,
) -> NDArray[np.float64]:
    solver = osqp.OSQP()
    solver.setup(
        P=quadratic,
        q=linear,
        A=constraints,
        l=lower,
        u=upper,
        eps_abs=settings.canonical_tolerance,
        eps_rel=settings.canonical_tolerance,
        max_iter=settings.max_iterations,
        adaptive_rho=settings.osqp_adaptive_rho,
        adaptive_rho_interval=settings.osqp_adaptive_rho_interval,
        adaptive_rho_tolerance=settings.osqp_adaptive_rho_tolerance,
        polishing=settings.osqp_polishing,
        scaling=settings.osqp_scaling,
        rho=settings.osqp_rho,
        sigma=settings.osqp_sigma,
        alpha=settings.osqp_alpha,
        check_termination=settings.osqp_check_termination_interval,
        verbose=False,
    )
    result = solver.solve(raise_error=False)
    if result.x is None or not str(result.info.status).lower().startswith("solved"):
        raise RuntimeError("INVALID_D_ADJUDICATION_COEFFICIENT_CERTIFICATE")
    values = np.asarray(result.x, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise RuntimeError("INVALID_D_ADJUDICATION_COEFFICIENT_CERTIFICATE")
    return values


def fit_simplex_min_norm(
    source_effects: ArrayLike,
    target_effects: ArrayLike,
    *,
    total_dose: float,
    settings: TransportSolverSettings | None = None,
) -> SimplexFit:
    """Fit first-order reconstruction, then choose its minimum-norm coefficient vector."""

    source = np.asarray(source_effects, dtype=np.float64)
    targets = np.asarray(target_effects, dtype=np.float64)
    if source.ndim != 2 or targets.ndim != 3 or targets.shape[1:] != source.shape:
        raise ValueError("coefficient fit requires item-by-coordinate source and target effects")
    if targets.shape[0] == 0 or not np.all(np.isfinite(source)) or not np.all(np.isfinite(targets)):
        raise ValueError("coefficient fit requires nonempty finite target effects")
    if not np.isfinite(total_dose) or total_dose <= 0.0:
        raise ValueError("total_dose must be finite and positive")
    contract = settings or TransportSolverSettings()
    design = targets.reshape(targets.shape[0], -1).T
    response = source.reshape(-1)
    gram = design.T @ design
    linear = -2.0 * (design.T @ response)
    count = targets.shape[0]
    base_constraints = sparse.vstack(
        (sparse.eye(count, format="csc"), sparse.csc_matrix(np.ones((1, count)))),
        format="csc",
    )
    base_lower = np.concatenate((np.zeros(count, dtype=np.float64), [total_dose]))
    base_upper = np.concatenate((np.full(count, np.inf), [total_dose]))
    primary = _run_coefficient_osqp(
        sparse.csc_matrix(2.0 * gram),
        linear,
        base_constraints,
        base_lower,
        base_upper,
        contract,
    )
    optimal_prediction = gram @ primary
    secondary_constraints = sparse.vstack(
        (base_constraints, sparse.csc_matrix(gram)),
        format="csc",
    )
    secondary = _run_coefficient_osqp(
        sparse.eye(count, format="csc") * 2.0,
        np.zeros(count, dtype=np.float64),
        secondary_constraints,
        np.concatenate((base_lower, optimal_prediction)),
        np.concatenate((base_upper, optimal_prediction)),
        contract,
    )
    tolerance = contract.osqp_certificate_tolerance
    if (
        float(np.min(secondary)) < -tolerance
        or abs(float(np.sum(secondary, dtype=np.float64)) - total_dose) > tolerance
        or float(np.max(np.abs(gram @ secondary - optimal_prediction))) > tolerance
    ):
        raise RuntimeError("INVALID_D_ADJUDICATION_COEFFICIENT_CERTIFICATE")
    secondary = np.maximum(secondary, 0.0)
    secondary *= total_dose / float(np.sum(secondary, dtype=np.float64))
    residual = design @ secondary - response
    primary_residual = float(np.sqrt(np.sum(residual * residual, dtype=np.float64)))
    return SimplexFit(secondary, primary_residual)


def exact_adjudication_metrics(
    source_effects: ArrayLike,
    target_effects: ArrayLike,
) -> ExactAdjudicationMetrics:
    """Compute continuous exact reconstruction evidence without interpretation gates."""

    source = np.asarray(source_effects, dtype=np.float64)
    target = np.asarray(target_effects, dtype=np.float64)
    if source.shape != target.shape or source.ndim < 1:
        raise ValueError("exact source and target effects must have one shared nonempty shape")
    if source.size == 0 or not np.all(np.isfinite(source)) or not np.all(np.isfinite(target)):
        raise ValueError("exact source and target effects must be finite and nonempty")
    source_energy = float(np.sum(source * source, dtype=np.float64))
    if source_energy == 0.0:
        return ExactAdjudicationMetrics("UNAVAILABLE_ZERO_SOURCE_EXACT_ENERGY", None, None)
    difference = source - target
    normalized_error = float(np.sum(difference * difference, dtype=np.float64) / source_energy)
    target_energy = float(np.sum(target * target, dtype=np.float64))
    if target_energy == 0.0:
        return ExactAdjudicationMetrics(
            "UNAVAILABLE_ZERO_TARGET_EXACT_ENERGY",
            normalized_error,
            None,
        )
    signed_alignment = float(
        np.sum(source * target, dtype=np.float64) / np.sqrt(source_energy * target_energy)
    )
    return ExactAdjudicationMetrics("DEFINED", normalized_error, signed_alignment)


def _atom_ids(values: tuple[str, ...], expected: int, name: str) -> tuple[str, ...]:
    if len(values) != expected or not values:
        raise ValueError(f"{name}_atom_ids must contain exactly one ID per atom")
    if len(set(values)) != len(values):
        raise ValueError(f"{name}_atom_ids must be unique")
    for atom_id in values:
        if not atom_id or "\x00" in atom_id:
            raise ValueError(f"{name}_atom_ids must be nonempty UTF-8 text without null bytes")
        _ = atom_id.encode("utf-8")
    return values


def _effects(value: ArrayLike, name: str) -> NDArray[np.float64]:
    effects = np.asarray(value, dtype=np.float64)
    if effects.ndim != 3 or any(size == 0 for size in effects.shape):
        raise ValueError(f"{name} must be a nonempty atom-by-item-by-readout array")
    if not np.all(np.isfinite(effects)):
        raise ValueError(f"{name} must be finite")
    return effects


def _effect_norms(effects: NDArray[np.float64]) -> NDArray[np.float64]:
    """Stable Euclidean norm for every atom/item effect vector."""

    scale = np.max(np.abs(effects), axis=2)
    normalized = np.divide(
        effects,
        scale[:, :, None],
        out=np.zeros_like(effects),
        where=scale[:, :, None] != 0.0,
    )
    return scale * np.sqrt(np.sum(normalized * normalized, axis=2, dtype=np.float64))


def _role_inventory(
    effects: NDArray[np.float64],
) -> tuple[tuple[NDArray[np.float64] | None, ...], NDArray[np.bool_]]:
    roles: list[NDArray[np.float64] | None] = []
    defined: list[bool] = []
    for effect in effects:
        try:
            roles.append(role_moment(effect))
            defined.append(True)
        except UndefinedRoleError:
            roles.append(None)
            defined.append(False)
    return tuple(roles), np.asarray(defined, dtype=np.bool_)


def _cost_matrix(
    source_effects: NDArray[np.float64], target_effects: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.bool_]]:
    source_roles, source_defined = _role_inventory(source_effects)
    target_roles, target_defined = _role_inventory(target_effects)
    costs = np.full((len(source_roles), len(target_roles)), np.nan, dtype=np.float64)
    for source_index, source in enumerate(source_roles):
        if source is None:
            continue
        for target_index, target in enumerate(target_roles):
            if target is not None:
                costs[source_index, target_index] = role_cost(source, target)
    return costs, source_defined, target_defined


def _frozen_array[ScalarT: np.generic](value: object, *, dtype: type[ScalarT]) -> NDArray[ScalarT]:
    array = np.array(value, dtype=dtype, copy=True, order="C")
    array.flags.writeable = False
    return array


def _spearman(
    first: NDArray[np.float64], second: NDArray[np.float64]
) -> tuple[float | None, str | None]:
    if first.size < 2:
        return None, "insufficient_pairs"
    first_rank = np.asarray(rankdata(first, method="average"), dtype=np.float64)
    second_rank = np.asarray(rankdata(second, method="average"), dtype=np.float64)
    if np.ptp(first_rank) == 0.0 or np.ptp(second_rank) == 0.0:
        return None, "constant_rank"
    first_centered = first_rank - _tree_mean(first_rank)
    second_centered = second_rank - _tree_mean(second_rank)
    denominator = np.sqrt(
        _tree_sum(first_centered * first_centered) * _tree_sum(second_centered * second_centered)
    )
    if denominator == 0.0 or not np.isfinite(denominator):
        return None, "constant_rank"
    return float(_tree_sum(first_centered * second_centered) / denominator), None


def _tree_mean(values: NDArray[np.float64]) -> float:
    if values.size == 0:
        raise ValueError("canonical mean requires at least one value")
    return float(_tree_sum(values) / values.size)


def _effect_inventory(value: ArrayLike, name: str) -> NDArray[np.float64]:
    effects = np.asarray(value, dtype=np.float64)
    if effects.ndim != 3 or any(size == 0 for size in effects.shape):
        raise ValueError(f"{name} exact effects must be a nonempty atom-by-item-by-readout array")
    return _frozen_array(effects, dtype=np.float64)


def _first_order_mask(costs: NDArray[np.float64], defined: ArrayLike | None) -> NDArray[np.bool_]:
    if defined is None:
        mask = np.ones(costs.shape, dtype=np.bool_)
    else:
        raw_mask = np.asarray(defined)
        if raw_mask.dtype != np.bool_:
            raise TypeError("first_order_defined must be a Boolean array")
        if raw_mask.shape != costs.shape:
            raise ValueError("first_order_defined must have the same shape as first-order cost")
        mask = np.asarray(raw_mask, dtype=np.bool_)
    if not np.all(np.isfinite(costs[mask])):
        raise ValueError("defined first-order costs must be finite")
    if np.any(costs[mask] < 0.0) or np.any(costs[mask] > 1.0):
        raise ValueError("defined first-order costs must lie in [0, 1]")
    if not np.all(np.isnan(costs[~mask])):
        raise ValueError("undefined first-order costs must be NaN")
    return _frozen_array(mask, dtype=np.bool_)


def _registered_edges(registered_kappas: tuple[float, ...]) -> tuple[float, ...]:
    kappas = tuple(float(value) for value in registered_kappas)
    if (
        not kappas
        or not all(np.isfinite(value) for value in kappas)
        or kappas != tuple(sorted(set(kappas)))
        or any(not 0.0 < value < 1.0 for value in kappas)
    ):
        raise ValueError("registered kappas must be sorted unique values in (0, 1)")
    return (0.0, *kappas, 1.0)


def _roles(
    effects: NDArray[np.float64],
) -> tuple[tuple[NDArray[np.float64] | None, ...], NDArray[np.bool_]]:
    roles: list[NDArray[np.float64] | None] = []
    defined: list[bool] = []
    for effect in effects:
        try:
            roles.append(role_moment(effect))
            defined.append(True)
        except UndefinedRoleError:
            roles.append(None)
            defined.append(False)
    return tuple(roles), _frozen_array(defined, dtype=np.bool_)


def _exact_cost_matrix(
    source_effects: NDArray[np.float64], target_effects: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_]]:
    source_roles, source_defined = _roles(source_effects)
    target_roles, target_defined = _roles(target_effects)
    pair_defined = source_defined[:, None] & target_defined[None, :]
    costs = np.full(pair_defined.shape, np.nan, dtype=np.float64)
    for source_index, source in enumerate(source_roles):
        if source is None:
            continue
        for target_index, target in enumerate(target_roles):
            if target is not None:
                costs[source_index, target_index] = role_cost(source, target)
    return (
        _frozen_array(costs, dtype=np.float64),
        source_defined,
        target_defined,
        _frozen_array(pair_defined, dtype=np.bool_),
    )


def evaluate_exact_fidelity(
    first_order_cost: ArrayLike,
    source_exact_effects: ArrayLike,
    target_exact_effects: ArrayLike,
    *,
    registered_kappas: tuple[float, ...],
    first_order_defined: ArrayLike | None = None,
) -> ExactFidelity:
    """Compare frozen ``K^FO`` with held-out ``K^exact`` role geometry.

    Exact effects are used only to form ``K^exact`` and validation summaries;
    the supplied first-order cost is copied and never recomputed from held-out
    data. The direct universe is the complete source-by-target product and has
    no candidate-retrieval surface.
    """

    first = np.asarray(first_order_cost, dtype=np.float64)
    if first.ndim != 2 or any(size == 0 for size in first.shape):
        raise ValueError("first-order cost must be a nonempty two-dimensional matrix")
    edges = _registered_edges(registered_kappas)
    first_defined = _first_order_mask(first, first_order_defined)
    source = _effect_inventory(source_exact_effects, "source")
    target = _effect_inventory(target_exact_effects, "target")
    if first.shape != (source.shape[0], target.shape[0]):
        raise ValueError("first-order cost shape must match source and target atom counts")
    if source.shape[1] != target.shape[1]:
        raise ValueError(
            "source and target exact effects must use the same registered D_test item axis"
        )
    if source.shape[2] != target.shape[2]:
        raise ValueError("source and target exact effects must use one common readout codomain")
    exact, source_defined, target_defined, exact_pair_defined = _exact_cost_matrix(source, target)
    pair_defined = _frozen_array(first_defined & exact_pair_defined, dtype=np.bool_)
    signed = np.full(first.shape, np.nan, dtype=np.float64)
    signed[pair_defined] = exact[pair_defined] - first[pair_defined]
    absolute = np.abs(signed)
    first_values = first[pair_defined]
    exact_values = exact[pair_defined]
    signed_values = signed[pair_defined]
    if signed_values.size:
        spearman, spearman_reason = _spearman(first_values, exact_values)
        mae = _tree_mean(np.abs(signed_values))
        mean_signed_error = _tree_mean(signed_values)
    else:
        spearman, spearman_reason = None, "no_defined_pairs"
        mae = None
        mean_signed_error = None

    bins: list[FidelityBin] = []
    for index, (lower, upper) in enumerate(zip(edges, edges[1:], strict=False)):
        in_bin = (first >= lower) & (
            (first <= upper) if index == len(edges) - 2 else (first < upper)
        )
        defined = in_bin & pair_defined
        bin_first = first[defined]
        bin_exact = exact[defined]
        bin_signed = signed[defined]
        bin_spearman, bin_reason = _spearman(bin_first, bin_exact)
        bins.append(
            FidelityBin(
                lower,
                upper,
                int(np.count_nonzero(defined)),
                int(np.count_nonzero(in_bin & ~pair_defined)),
                _tree_mean(np.abs(bin_signed)) if bin_signed.size else None,
                float(np.median(bin_signed)) if bin_signed.size else None,
                bin_spearman,
                bin_reason,
            )
        )

    return ExactFidelity(
        _frozen_array(first, dtype=np.float64),
        first_defined,
        exact,
        source_defined,
        target_defined,
        pair_defined,
        _frozen_array(absolute, dtype=np.float64),
        _frozen_array(signed, dtype=np.float64),
        int(np.count_nonzero(pair_defined)),
        int(pair_defined.size - np.count_nonzero(pair_defined)),
        mae,
        mean_signed_error,
        spearman,
        spearman_reason,
        tuple(bins),
    )


def _top_pairs(
    path: CorrespondencePath,
    source_atom_ids: tuple[str, ...],
    target_atom_ids: tuple[str, ...],
    primary_kappa: float,
) -> tuple[D1FlowPair, ...]:
    point = next((point for point in path.points if point.kappa == primary_kappa), None)
    if point is None:
        raise ValueError("primary_kappa must be present in registered_kappas")
    pairs = [
        D1FlowPair(source_atom_ids[source], target_atom_ids[target], float(flow))
        for source, target in np.argwhere(point.coupling > 0.0)
        if (flow := point.coupling[source, target]) > 0.0
    ]
    pairs.sort(
        key=lambda pair: (
            -pair.flow,
            pair.source_atom_id.encode("utf-8"),
            pair.target_atom_id.encode("utf-8"),
        )
    )
    return tuple(pairs[:5])


def evaluate_restricted_d1(
    *,
    source_atom_ids: tuple[str, ...],
    target_atom_ids: tuple[str, ...],
    source_mass_effects: ArrayLike,
    target_mass_effects: ArrayLike,
    source_role_effects: ArrayLike,
    target_role_effects: ArrayLike,
    source_exact_effects: ArrayLike,
    target_exact_effects: ArrayLike,
    registered_kappas: tuple[float, ...] = D1_KAPPAS,
    primary_kappa: float = D1_PRIMARY_KAPPA,
) -> D1RestrictedAudit:
    """Evaluate one dense restricted image-model audit without candidate retrieval."""

    source_mass_values = _effects(source_mass_effects, "source_mass_effects")
    target_mass_values = _effects(target_mass_effects, "target_mass_effects")
    source_role_values = _effects(source_role_effects, "source_role_effects")
    target_role_values = _effects(target_role_effects, "target_role_effects")
    source_exact_values = _effects(source_exact_effects, "source_exact_effects")
    target_exact_values = _effects(target_exact_effects, "target_exact_effects")
    source_ids = _atom_ids(source_atom_ids, source_mass_values.shape[0], "source")
    target_ids = _atom_ids(target_atom_ids, target_mass_values.shape[0], "target")
    if source_role_values.shape[0] != len(source_ids) or source_exact_values.shape[0] != len(
        source_ids
    ):
        raise ValueError("all source effect inventories must use the source atom axis")
    if target_role_values.shape[0] != len(target_ids) or target_exact_values.shape[0] != len(
        target_ids
    ):
        raise ValueError("all target effect inventories must use the target atom axis")
    if source_role_values.shape[2] != target_role_values.shape[2]:
        raise ValueError("source and target first-order roles require one shared D1 readout")
    if source_exact_values.shape[1:] != target_exact_values.shape[1:]:
        raise ValueError("source and target exact effects require common D_test items and readout")

    source_amount = functional_amount(_effect_norms(source_mass_values).T)
    target_amount = functional_amount(_effect_norms(target_mass_values).T)
    source_mass = normalize_mass(source_amount)
    target_mass = normalize_mass(target_amount)
    first_order_cost, source_defined, target_defined = _cost_matrix(
        source_role_values, target_role_values
    )
    first_order_defined = source_defined[:, None] & target_defined[None, :]
    exact_fidelity = evaluate_exact_fidelity(
        first_order_cost,
        source_exact_values,
        target_exact_values,
        registered_kappas=registered_kappas,
        first_order_defined=first_order_defined,
    )
    if not np.any((source_mass > 0.0) & source_defined) or not np.any(
        (target_mass > 0.0) & target_defined
    ):
        return D1RestrictedAudit(
            "UNAVAILABLE",
            "no_positive_defined_role_mass",
            source_ids,
            target_ids,
            source_amount,
            target_amount,
            source_mass,
            target_mass,
            first_order_cost,
            source_defined,
            target_defined,
            exact_fidelity,
            None,
            (),
        )
    path = evaluate_correspondence_path(
        source_mass,
        target_mass,
        first_order_cost,
        registered_kappas=registered_kappas,
        source_role_defined=source_defined,
        target_role_defined=target_defined,
    )
    top_pairs = _top_pairs(path, source_ids, target_ids, primary_kappa)
    return D1RestrictedAudit(
        "COMPLETE",
        None,
        source_ids,
        target_ids,
        source_amount,
        target_amount,
        source_mass,
        target_mass,
        first_order_cost,
        source_defined,
        target_defined,
        exact_fidelity,
        path,
        top_pairs,
    )


__all__ = [
    "D1FlowPair",
    "D1_KAPPAS",
    "D1_PRIMARY_KAPPA",
    "D1RestrictedAudit",
    "ExactAdjudicationMetrics",
    "SimplexFit",
    "exact_adjudication_metrics",
    "evaluate_restricted_d1",
    "fit_simplex_min_norm",
    "minimum_flow_prefix",
    "vector_amount_and_mass",
]
