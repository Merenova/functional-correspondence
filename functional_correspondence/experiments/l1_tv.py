"""Experiment adapters for the unified L1/TV geometry.

Adapters define fixed axes and readouts only.  The barycenter helpers remain
available, but the section 5 set and target-set plans bind one selected
pinned rung rather than averaging couplings.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from functional_correspondence.geometry.l1_tv.amount_role_cost import (
    GEOMETRY_ID,
    NormalizedProfileBatch,
    SignedMeasureBatch,
    adjacent_tree_sum,
    normalize_endpoint_mass,
    normalize_nonnegative_profiles,
    pairwise_total_variation,
    signed_measure_from_effects,
    signed_measure_from_parts,
)


@dataclass(frozen=True, slots=True)
class E4Factors:
    measure: SignedMeasureBatch | NormalizedProfileBatch
    mass: NDArray[np.float64]
    cost_kind: str = "total_variation"
    geometry_id: str = GEOMETRY_ID


@dataclass(frozen=True, slots=True)
class E4RStructuralResult:
    state: str
    distance: NDArray[np.float64]
    delta_distance: float | None
    exact_p_value: float | None
    permutation_statistics: NDArray[np.float64] | None
    diagonal_ranks: tuple[int | None, ...]
    top1_accuracy: float | None
    energy_gain: tuple[float | None, ...]
    unmatched_fraction: tuple[float | None, ...]
    packet_states: tuple[tuple[str, ...], ...]


def e2_l1_tv_factors(item_by_atom_effects: ArrayLike) -> E4Factors:
    values = np.asarray(item_by_atom_effects)
    if values.ndim != 2 or values.shape[0] != 64:
        raise ValueError("E2 L1-TV requires the ordered 64-item functional axis")
    measure = signed_measure_from_effects(values, atom_axis=1, item_axis=0)
    return E4Factors(measure, normalize_endpoint_mass(measure.amounts))


def e2_unsigned_l1_tv_factors(item_by_atom_effects: ArrayLike) -> E4Factors:
    values = np.asarray(item_by_atom_effects, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != 64 or not np.all(np.isfinite(values)):
        raise ValueError("E2 unsigned L1-TV requires the ordered 64-item functional axis")
    signed = signed_measure_from_effects(values, atom_axis=1, item_axis=0)
    measure = normalize_nonnegative_profiles(np.abs(values.T))
    return E4Factors(measure, normalize_endpoint_mass(signed.amounts))


def _distance_statistic(distance: NDArray[np.float64]) -> float:
    n = distance.shape[0]
    diagonal = float(np.trace(distance)) / n
    off = (float(adjacent_tree_sum(distance.reshape(-1))) - float(np.trace(distance))) / (
        n * (n - 1)
    )
    return off - diagonal


def e4r_structural_tv(
    q0: ArrayLike,
    rp: ArrayLike,
    pr: ArrayLike,
    unmatched_rp_energy: ArrayLike,
) -> E4RStructuralResult:
    source = np.asarray(q0, dtype=np.float64)
    predicted = np.asarray(rp, dtype=np.float64)
    realized = np.asarray(pr, dtype=np.float64)
    unmatched = np.asarray(unmatched_rp_energy, dtype=np.float64)
    if (
        source.ndim != 2
        or predicted.ndim != 2
        or realized.shape != predicted.shape
        or predicted.shape[0] != source.shape[0]
        or unmatched.shape != (source.shape[0],)
        or source.shape[0] != 8
        or np.any(source < 0.0)
        or np.any(predicted < 0.0)
        or np.any(realized < 0.0)
        or np.any(unmatched < 0.0)
        or not np.all(np.isfinite(source))
        or not np.all(np.isfinite(predicted))
        or not np.all(np.isfinite(realized))
        or not np.all(np.isfinite(unmatched))
    ):
        raise ValueError("E4-R requires aligned nonnegative eight-packet energy profiles")
    q0_norm = normalize_nonnegative_profiles(source)
    rp_norm = normalize_nonnegative_profiles(predicted)
    pr_norm = normalize_nonnegative_profiles(realized)
    tolerance = 512.0 * np.finfo(np.float64).eps
    if np.any(
        np.abs(rp_norm.totals + unmatched - q0_norm.totals)
        > tolerance * np.maximum(1.0, q0_norm.totals)
    ):
        raise ValueError("E4-R unmatched energy does not close the RP accounting identity")

    packet_states: list[tuple[str, ...]] = []
    gains: list[float | None] = []
    coverage: list[float | None] = []
    for index in range(8):
        states: list[str] = []
        if q0_norm.totals[index] == 0.0:
            states.append("ZERO_SOURCE_REALIZATION_ENERGY")
            coverage.append(None)
        else:
            coverage.append(float(unmatched[index] / q0_norm.totals[index]))
        if rp_norm.totals[index] == 0.0:
            states.append("NO_ACTIVATION_TRANSPORT_SUPPORT")
            gains.append(None)
        else:
            gains.append(float(pr_norm.totals[index] / rp_norm.totals[index]))
        if pr_norm.totals[index] == 0.0:
            states.append("ZERO_TARGET_REALIZATION_ENERGY")
            if rp_norm.totals[index] > 0.0:
                gains[-1] = 0.0
        packet_states.append(tuple(states) if states else ("DEFINED",))

    distance = pairwise_total_variation(
        rp_norm.profiles,
        pr_norm.profiles,
        source_defined=rp_norm.defined,
        target_defined=pr_norm.defined,
    )
    if not np.all(np.isfinite(distance)):
        return E4RStructuralResult(
            "UNAVAILABLE_UNDEFINED_STRUCTURAL_TV",
            distance,
            None,
            None,
            None,
            tuple(None for _ in range(8)),
            None,
            tuple(gains),
            tuple(coverage),
            tuple(packet_states),
        )

    observed = _distance_statistic(distance)
    permutations = tuple(itertools.permutations(range(8)))
    null = np.empty(len(permutations), dtype=np.float64)
    for index, permutation in enumerate(permutations):
        null[index] = _distance_statistic(distance[:, permutation])
    p_value = float(np.count_nonzero(null >= observed) / len(null))
    ranks: list[int] = []
    correct = 0
    for index in range(8):
        order = sorted(range(8), key=lambda candidate: (distance[index, candidate], candidate))
        ranks.append(order.index(index) + 1)
        correct += order[0] == index
    return E4RStructuralResult(
        "DEFINED",
        distance,
        observed,
        p_value,
        null,
        tuple(ranks),
        correct / 8,
        tuple(gains),
        tuple(coverage),
        tuple(packet_states),
    )


def d1a_l1_tv_class_factors(atom_by_class_by_image_effects: ArrayLike) -> E4Factors:
    effects = np.asarray(atom_by_class_by_image_effects, dtype=np.float64)
    if effects.ndim != 3 or effects.shape[1:] != (50, 28) or not np.all(np.isfinite(effects)):
        raise ValueError("D1a L1-TV requires atom-by-50-class-by-28-image effects")
    positive = np.maximum(effects, 0.0).mean(axis=2)
    negative = np.maximum(-effects, 0.0).mean(axis=2)
    measure = signed_measure_from_parts(positive, negative, item_count=50)
    return E4Factors(measure, normalize_endpoint_mass(measure.amounts))


__all__ = [
    "GEOMETRY_ID",
    "d1a_l1_tv_class_factors",
    "e2_l1_tv_factors",
    "e2_unsigned_l1_tv_factors",
    "e4r_structural_tv",
]
