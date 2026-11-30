"""Pure, deterministic source-set selection for the section 5.1 top-flow sets.

The top-flow sets keep the first accepted certified coupling of the earlier set
plan but replace its source sets with sets covered by transported flow.
This module deliberately performs no inference and does not
choose a coupling representative: it only groups rows of the already pinned
coupling.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


_PACKET_COUNT = 8
_COVERAGE_FRACTION = 0.01


@dataclass(frozen=True)
class E4RV3FlowPacketSelection:
    """A typed packet construction from a fixed sparse coupling."""

    state: str
    packet_count: int
    coverage_fraction: float
    total_transported_mass: float
    target_prefix_transported_mass: float
    required_prefix_count: int
    selected_prefix_count: int
    covered_transport_fraction: float
    ranked_atom_ids: tuple[str, ...]
    selected_atom_ids: tuple[str, ...]
    selected_atom_transport_mass: tuple[float, ...]
    packet_atom_ids: tuple[tuple[str, ...], ...]
    packet_transport_mass: tuple[float, ...]


def _typed_unavailable(
    *,
    state: str,
    packet_count: int,
    coverage_fraction: float,
    total_transported_mass: float,
    ranked_atom_ids: tuple[str, ...],
) -> E4RV3FlowPacketSelection:
    return E4RV3FlowPacketSelection(
        state=state,
        packet_count=packet_count,
        coverage_fraction=coverage_fraction,
        total_transported_mass=total_transported_mass,
        target_prefix_transported_mass=coverage_fraction * total_transported_mass,
        required_prefix_count=0,
        selected_prefix_count=0,
        covered_transport_fraction=0.0,
        ranked_atom_ids=ranked_atom_ids,
        selected_atom_ids=(),
        selected_atom_transport_mass=(),
        packet_atom_ids=(),
        packet_transport_mass=(),
    )


def select_e4r_v3_flow_packets(
    *,
    atom_ids: tuple[str, ...],
    rows: np.ndarray,
    values: np.ndarray,
    coverage_fraction: float = _COVERAGE_FRACTION,
    packet_count: int = _PACKET_COUNT,
) -> E4RV3FlowPacketSelection:
    """Select a 1%-flow prefix and deterministically LPT-balance eight packets.

    Rows are first reduced exactly on their frozen coupling row axis.  Positive
    row flow ranks by descending mass, breaking ties by canonical atom ID.
    The shortest ranked prefix reaching ``coverage_fraction`` of the complete
    transported mass is the population.  It must contain at least eight rows;
    otherwise the planned all-eight packet estimand is typed unavailable rather
    than silently expanding the prefix or manufacturing empty packets.

    The selected rows are assigned by deterministic longest-processing-time
    greedy balancing: each ranked row goes to the currently least-loaded packet
    (packet index breaks ties).  This preserves disjointness and makes the
    near-equal-flow rule reproducible without fitting or canonicalizing a flow.
    """

    identifiers = tuple(str(atom_id) for atom_id in atom_ids)
    row_array = np.asarray(rows, dtype=np.int64)
    value_array = np.asarray(values, dtype=np.float64)
    if (
        not identifiers
        or row_array.ndim != 1
        or value_array.ndim != 1
        or row_array.shape != value_array.shape
        or not np.all(np.isfinite(value_array))
        or np.any(value_array < 0.0)
        or not 0.0 < float(coverage_fraction) <= 1.0
        or int(packet_count) != packet_count
        or packet_count < 1
        or np.any(row_array < 0)
        or np.any(row_array >= len(identifiers))
    ):
        raise ValueError("INVALID_E4R_V3_FLOW_PACKET_INPUT")

    # np.add.at is intentionally used over the sparse COO entries.  The
    # coupling's certified primal payload contains binary64 values and this is
    # a descriptive grouping, not a new LP objective or representative choice.
    row_flow = np.zeros(len(identifiers), dtype=np.float64)
    np.add.at(row_flow, row_array, value_array)
    total = float(np.sum(row_flow, dtype=np.float64))
    positive = tuple(index for index, value in enumerate(row_flow) if value > 0.0)
    ranked_indices = tuple(
        sorted(positive, key=lambda index: (-float(row_flow[index]), identifiers[index]))
    )
    ranked_ids = tuple(identifiers[index] for index in ranked_indices)
    if total <= 0.0:
        return _typed_unavailable(
            state="NO_TOTAL_TRANSPORTED_MASS",
            packet_count=int(packet_count),
            coverage_fraction=float(coverage_fraction),
            total_transported_mass=total,
            ranked_atom_ids=ranked_ids,
        )
    if len(ranked_indices) < packet_count:
        return _typed_unavailable(
            state="INSUFFICIENT_POSITIVE_FLOW_GROUPS_FOR_EIGHT_PACKETS",
            packet_count=int(packet_count),
            coverage_fraction=float(coverage_fraction),
            total_transported_mass=total,
            ranked_atom_ids=ranked_ids,
        )

    threshold = float(coverage_fraction) * total
    cumulative = 0.0
    prefix_count = 0
    for index in ranked_indices:
        cumulative += float(row_flow[index])
        prefix_count += 1
        if cumulative >= threshold:
            break
    if prefix_count < packet_count:
        # This is structurally incompatible with an all-eight packet
        # contrast.  Do not enlarge the scientifically defined shortest prefix.
        return _typed_unavailable(
            state="INSUFFICIENT_PREFIX_GROUPS_FOR_EIGHT_PACKETS",
            packet_count=int(packet_count),
            coverage_fraction=float(coverage_fraction),
            total_transported_mass=total,
            ranked_atom_ids=ranked_ids,
        )

    selected_indices = ranked_indices[:prefix_count]
    packet_indices: list[list[int]] = [[] for _ in range(packet_count)]
    packet_mass = np.zeros(packet_count, dtype=np.float64)
    for index in selected_indices:
        packet_index = int(np.argmin(packet_mass))
        packet_indices[packet_index].append(index)
        packet_mass[packet_index] += float(row_flow[index])
    if any(not packet for packet in packet_indices):  # defensive; prefix_count >= packet_count
        raise RuntimeError("E4R_V3_PACKET_PARTITION_INTERNAL_EMPTY_PACKET")
    return E4RV3FlowPacketSelection(
        state="DEFINED",
        packet_count=int(packet_count),
        coverage_fraction=float(coverage_fraction),
        total_transported_mass=total,
        target_prefix_transported_mass=threshold,
        required_prefix_count=prefix_count,
        selected_prefix_count=prefix_count,
        covered_transport_fraction=float(cumulative / total),
        ranked_atom_ids=ranked_ids,
        selected_atom_ids=tuple(identifiers[index] for index in selected_indices),
        selected_atom_transport_mass=tuple(float(row_flow[index]) for index in selected_indices),
        packet_atom_ids=tuple(
            tuple(identifiers[index] for index in packet) for packet in packet_indices
        ),
        packet_transport_mass=tuple(float(value) for value in packet_mass),
    )


__all__ = ["E4RV3FlowPacketSelection", "select_e4r_v3_flow_packets"]
