"""Set selection and exact-result reductions for the section 5.1 set predictions.

This module intentionally has no model-loading side effects.  It turns only
already certified section 2 couplings and exact runtime arrays into a fixed
set plan/result.  In particular it never supplies a secondary LP objective
or a minimum-Frobenius representative.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import comb

import numpy as np
from numpy.typing import NDArray

from functional_correspondence.inputs import derive_seed


E4R_SUCCESSOR_RANDOM_SEED = 1701
E4R_SUCCESSOR_RANDOM_DRAWS = 100
E4R_SUPPORT_ENERGY_FRACTION = 0.95


@dataclass(frozen=True, slots=True)
class E4RSupportPrefix:
    state: str
    atom_ids: tuple[str, ...]
    energy: float | None
    covered_fraction: float | None


@dataclass(frozen=True, slots=True)
class E4RRandomSupport:
    state: str
    atom_ids: tuple[str, ...]
    draw_count: int
    target_mass_distance: float | None


@dataclass(frozen=True, slots=True)
class E4RPacketWeightDoses:
    """One packet's exact selected-rung WeightDiff allocation recipe."""

    state: str
    transported_mass: float | None
    source_doses: tuple[tuple[str, float], ...]
    target_doses: tuple[tuple[str, float], ...]


def e4r_support_prefix(
    atom_ids: Sequence[str], energy: NDArray[np.float64]) -> E4RSupportPrefix:
    """Freeze the shortest 95%-RP-energy target support with canonical ties."""

    ids = tuple(str(atom_id) for atom_id in atom_ids)
    values = np.asarray(energy, dtype=np.float64)
    if (
        values.shape != (len(ids),)
        or len(set(ids)) != len(ids)
        or not np.all(np.isfinite(values))
        or np.any(values < 0.0)
    ):
        raise ValueError("E4-R RP energy support has invalid atom/energy axes")
    total = float(np.sum(values, dtype=np.float64))
    if total == 0.0:
        return E4RSupportPrefix("NO_RP_ENERGY", (), 0.0, None)
    ordered = tuple(sorted(range(len(ids)), key=lambda index: (-values[index], ids[index].encode())))
    selected: list[int] = []
    selected_energy = 0.0
    for index in ordered:
        selected.append(index)
        selected_energy += float(values[index])
        if selected_energy >= E4R_SUPPORT_ENERGY_FRACTION * total:
            break
    return E4RSupportPrefix(
        "DEFINED",
        tuple(ids[index] for index in selected),
        selected_energy,
        selected_energy / total,
    )


def e4r_packet_weight_doses(
    *,
    source_atom_ids: Sequence[str],
    target_atom_ids: Sequence[str],
    source_mass: NDArray[np.float64],
    target_mass: NDArray[np.float64],
    rows: NDArray[np.int64],
    columns: NDArray[np.int64],
    values: NDArray[np.float64],
    packet_source_atom_ids: Sequence[str],
) -> E4RPacketWeightDoses:
    """Derive full fractional source/target doses from one selected coupling.

    This is deliberately the direct sparse allocation, not a 95%-support
    truncation, a barycenter, or a coefficient refit.  The later activation
    restoration support is selected from the RP realization separately.
    """

    source_ids = tuple(str(atom_id) for atom_id in source_atom_ids)
    target_ids = tuple(str(atom_id) for atom_id in target_atom_ids)
    requested = tuple(str(atom_id) for atom_id in packet_source_atom_ids)
    source = np.asarray(source_mass, dtype=np.float64)
    target = np.asarray(target_mass, dtype=np.float64)
    edge_rows = np.asarray(rows, dtype=np.int64)
    edge_columns = np.asarray(columns, dtype=np.int64)
    edge_values = np.asarray(values, dtype=np.float64)
    if (
        not requested
        or len(set(source_ids)) != len(source_ids)
        or len(set(target_ids)) != len(target_ids)
        or len(set(requested)) != len(requested)
        or not set(requested).issubset(source_ids)
        or source.shape != (len(source_ids),)
        or target.shape != (len(target_ids),)
        or edge_rows.shape != edge_columns.shape
        or edge_rows.shape != edge_values.shape
        or not np.all(np.isfinite(source))
        or not np.all(np.isfinite(target))
        or not np.all(np.isfinite(edge_values))
        or np.any(source < 0.0)
        or np.any(target < 0.0)
        or np.any(edge_values < 0.0)
        or np.any(edge_rows < 0)
        or np.any(edge_rows >= len(source_ids))
        or np.any(edge_columns < 0)
        or np.any(edge_columns >= len(target_ids))
    ):
        raise ValueError("E4-R selected WeightDiff packet coupling is invalid")
    requested_indices = np.asarray([source_ids.index(atom_id) for atom_id in requested], dtype=np.int64)
    if np.any(source[requested_indices] == 0.0):
        return E4RPacketWeightDoses("ZERO_SOURCE_MASS", None, (), ())
    row_selected = np.isin(edge_rows, requested_indices)
    transported = float(np.sum(edge_values[row_selected], dtype=np.float64))
    if transported == 0.0:
        return E4RPacketWeightDoses("NO_TRANSPORTED_SOURCE_MASS", 0.0, (), ())
    tolerance = 512.0 * np.finfo(np.float64).eps
    source_flow = np.bincount(edge_rows[row_selected], weights=edge_values[row_selected], minlength=len(source_ids))
    target_flow = np.bincount(edge_columns[row_selected], weights=edge_values[row_selected], minlength=len(target_ids))
    if np.any(source_flow > source + tolerance) or np.any(target_flow > target + tolerance):
        raise ValueError("E4-R selected WeightDiff packet violates capacity")
    source_doses = tuple(
        (source_ids[index], float(source_flow[index] / source[index]))
        for index in requested_indices
        if source_flow[index] > 0.0
    )
    target_doses = tuple(
        (target_ids[index], float(target_flow[index] / target[index]))
        for index in np.flatnonzero(target_flow > 0.0)
    )
    if not source_doses or not target_doses:
        raise RuntimeError("E4-R positive transported packet produced an empty dose map")
    return E4RPacketWeightDoses("DEFINED", transported, source_doses, target_doses)


def _activation_class(atom_id: str) -> str:
    pieces = atom_id.split("/")
    if len(pieces) != 4 or pieces[0] != "native" or pieces[2] not in {
        "mlp_channel",
        "attention_head",
    }:
        raise ValueError("E4-R activation target axis has an unregistered atom ID")
    return pieces[2]


def _number_of_histogram_draws(pool: Mapping[str, tuple[str, ...]], histogram: Mapping[str, int]) -> int:
    result = 1
    for atom_class, count in histogram.items():
        candidates = len(pool.get(atom_class, ()))
        if count > candidates:
            return 0
        result *= comb(candidates, count)
    return result


def _draw_support(
    *,
    pool: Mapping[str, tuple[str, ...]],
    histogram: Mapping[str, int],
    seed_namespace: str,
    draw_index: int,
) -> tuple[str, ...]:
    selected: list[str] = []
    # A deterministic per-stratum hash ranking avoids global draw mechanics
    # changing if another atom class becomes empty.
    for atom_class in sorted(histogram):
        count = histogram[atom_class]
        ranked = sorted(
            pool[atom_class],
            key=lambda atom_id: (
                derive_seed(
                    E4R_SUCCESSOR_RANDOM_SEED,
                    f"{seed_namespace}/{draw_index}/{atom_class}/{atom_id}",
                ),
                atom_id.encode(),
            ),
        )
        selected.extend(ranked[:count])
    return tuple(sorted(selected, key=lambda atom_id: atom_id.encode()))


def choose_e4r_random_support(
    *,
    target_atom_ids: Sequence[str],
    functional_atom_ids: Sequence[str],
    target_activation_mass: NDArray[np.float64],
    edge_id: str,
    lens: str,
    packet_id: str,
) -> E4RRandomSupport:
    """Choose the closest-mass support among 100 seeded distinct histogram draws.

    The matching strata are exactly activation operator class (MLP/head).  Layer
    depth is intentionally absent from the pool and ranking.  A support is a
    set, so individual atom reuse inside a draw is impossible by construction.
    """

    ids = tuple(str(atom_id) for atom_id in target_atom_ids)
    functional = tuple(str(atom_id) for atom_id in functional_atom_ids)
    masses = np.asarray(target_activation_mass, dtype=np.float64)
    if (
        not edge_id
        or lens not in {"general", "instruction"}
        or not packet_id
        or not functional
        or len(set(ids)) != len(ids)
        or len(set(functional)) != len(functional)
        or not set(functional).issubset(ids)
        or masses.shape != (len(ids),)
        or not np.all(np.isfinite(masses))
        or np.any(masses < 0.0)
    ):
        raise ValueError("E4-R random support inputs are invalid")
    classes = {atom_id: _activation_class(atom_id) for atom_id in ids}
    histogram = Counter(classes[atom_id] for atom_id in functional)
    pool = {
        atom_class: tuple(sorted((atom_id for atom_id in ids if classes[atom_id] == atom_class), key=str.encode))
        for atom_class in histogram
    }
    if _number_of_histogram_draws(pool, histogram) < E4R_SUCCESSOR_RANDOM_DRAWS:
        return E4RRandomSupport(
            "RANDOM_CONTROL_UNAVAILABLE_INSUFFICIENT_DISTINCT_DRAWS", (), 0, None
        )
    index = {atom_id: position for position, atom_id in enumerate(ids)}
    functional_mass = float(np.sum(masses[[index[atom_id] for atom_id in functional]], dtype=np.float64))
    namespace = f"e4r/l1-tv-successor/v1/{edge_id}/{lens}/{packet_id}"
    draws: list[tuple[str, ...]] = []
    attempts = 0
    # Hash rankings make collisions improbable; the explicit guard guarantees
    # the frozen "100 distinct" condition instead of silently allowing repeats.
    while len(draws) < E4R_SUCCESSOR_RANDOM_DRAWS:
        candidate = _draw_support(
            pool=pool, histogram=histogram, seed_namespace=namespace, draw_index=attempts
        )
        attempts += 1
        if candidate in draws:
            if attempts > 1_000_000:
                return E4RRandomSupport(
                    "RANDOM_CONTROL_UNAVAILABLE_CANNOT_GENERATE_DISTINCT_DRAWS", (), len(draws), None
                )
            continue
        draws.append(candidate)
    def score(candidate: tuple[str, ...]) -> tuple[float, tuple[bytes, ...]]:
        candidate_mass = float(np.sum(masses[[index[atom_id] for atom_id in candidate]], dtype=np.float64))
        return abs(candidate_mass - functional_mass), tuple(atom_id.encode() for atom_id in candidate)
    best = min(draws, key=score)
    return E4RRandomSupport("DEFINED", best, len(draws), score(best)[0])


def e4r_top_energy_oracle(
    atom_ids: Sequence[str], energy: NDArray[np.float64], *, cardinality: int
) -> tuple[str, ...]:
    """Outcome-side ceiling only: top actual PR energy at functional cardinality."""

    ids = tuple(str(atom_id) for atom_id in atom_ids)
    values = np.asarray(energy, dtype=np.float64)
    if (
        cardinality < 1
        or cardinality > len(ids)
        or values.shape != (len(ids),)
        or len(set(ids)) != len(ids)
        or not np.all(np.isfinite(values))
        or np.any(values < 0.0)
    ):
        raise ValueError("E4-R oracle inputs are invalid")
    return tuple(
        ids[index]
        for index in sorted(range(len(ids)), key=lambda index: (-values[index], ids[index].encode()))[:cardinality]
    )


__all__ = [
    "E4RRandomSupport",
    "E4RPacketWeightDoses",
    "E4RSupportPrefix",
    "E4R_SUCCESSOR_RANDOM_DRAWS",
    "E4R_SUCCESSOR_RANDOM_SEED",
    "E4R_SUPPORT_ENERGY_FRACTION",
    "choose_e4r_random_support",
    "e4r_packet_weight_doses",
    "e4r_support_prefix",
    "e4r_top_energy_oracle",
]
