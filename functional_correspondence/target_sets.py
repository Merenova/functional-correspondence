# ruff: noqa: E501
"""Section 5.2 target-set selection: identity calibration and same-rung distributed support.

Selections, outcomes and evidence of earlier target-set designs are not reused.

This module is pure: it never opens a model, a held-out item, or an outcome.  It
turns one selected-rung coupling row set, endpoint amounts/roles and frozen native
selector scores into immutable prescriptions.  Deliberately absent: any
new POT solve, rank-ordered capacity fill, per-target Functional flow doses at
evaluation time, target ``k_r + 1`` backfill, or unequal arm subsets.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from functional_correspondence.inputs import derive_seed

CAMPAIGN_SEED = 1701
CASES_PER_DESIGN = 4
FLOW_SUPPORT_FRACTION = 0.95
IDENTITY_ARMS = ("functional", "identity", "native", "random")
SPLIT_ARMS = ("functional", "native", "random")
# Profile r12: the distributed-support sets add the singleton same-coordinate identity arm.
SPLIT_ARMS_R12 = ("functional", "native", "random", "identity")

DEFINED = "DEFINED"
INSUFFICIENT_IDENTITY = "TYPED_UNAVAILABLE_INSUFFICIENT_IDENTITY_CASES"
INSUFFICIENT_SPLIT = "TYPED_UNAVAILABLE_INSUFFICIENT_SAME_RUNG_SPLIT_CASES"
INCOMPLETE_ARMS = "TYPED_UNAVAILABLE_INCOMPLETE_COMMON_ARM_SET"
ZERO_COMMON_AMOUNT = "TYPED_UNAVAILABLE_ZERO_COMMON_EVALUATION_AMOUNT"
UNDEFINED_ZERO_SOURCE = "UNDEFINED_ZERO_SOURCE_SIGNATURE"


class E5ISSelectionError(RuntimeError):
    """An input violates the fixed target-set selection contract."""


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def case_file_stem(case_id: str) -> str:
    """Readable file name of one case: its id with path separators and unsafe characters replaced."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", case_id.replace("/", "__"))


@dataclass(frozen=True, slots=True)
class CouplingRows:
    """Sparse selected-rung coupling grouped by source row (positive flow only)."""

    shape: tuple[int, int]
    starts: np.ndarray
    columns: np.ndarray
    values: np.ndarray

    @classmethod
    def from_coo(
        cls, shape: tuple[int, int], rows: np.ndarray, columns: np.ndarray, values: np.ndarray
    ) -> CouplingRows:
        r = np.asarray(rows, dtype=np.int64)
        c = np.asarray(columns, dtype=np.int64)
        v = np.asarray(values, dtype=np.float64)
        if (
            len(shape) != 2
            or r.shape != c.shape
            or r.shape != v.shape
            or r.ndim != 1
            or np.any(r < 0)
            or np.any(r >= shape[0])
            or np.any(c < 0)
            or np.any(c >= shape[1])
            or not np.all(np.isfinite(v))
            or np.any(v <= 0.0)
        ):
            raise E5ISSelectionError("INVALID_E5IS_COUPLING")
        order = np.lexsort((c, r))
        r, c, v = r[order], c[order], v[order]
        if np.any((np.diff(r) == 0) & (np.diff(c) == 0)):
            raise E5ISSelectionError("INVALID_E5IS_COUPLING_DUPLICATE_EDGE")
        starts = np.searchsorted(r, np.arange(shape[0] + 1), side="left").astype(np.int64)
        return cls((int(shape[0]), int(shape[1])), starts, c, v)

    def row(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = int(self.starts[index]), int(self.starts[index + 1])
        return self.columns[lo:hi], self.values[lo:hi]

    def row_mass(self, index: int) -> float:
        _cols, vals = self.row(index)
        return math.fsum(vals.tolist())

    def flow(self, index: int, target: int) -> float:
        cols, vals = self.row(index)
        where = np.flatnonzero(cols == target)
        return float(vals[where[0]]) if where.size else 0.0


def _rank_targets(cols: np.ndarray, vals: np.ndarray, target_ids: Sequence[str]) -> list[int]:
    """Decreasing flow, then canonical target atom ID (UTF-8 bytes)."""
    return [
        int(cols[j])
        for j in sorted(
            range(len(cols)), key=lambda j: (-float(vals[j]), str(target_ids[int(cols[j])]).encode())
        )
    ]


def functional_support(
    coupling: CouplingRows, source: int, target_ids: Sequence[str]
) -> tuple[tuple[int, ...], float, float]:
    """Shortest flow-ranked prefix U_F(r) with sum >= 0.95 B_r.

    Returns ``(support target indices, B_r, B_{r,95})``.  The prefix mass is
    accumulated in rank order with ``math.fsum`` so the stopping rule is exact
    up to float64 rounding of the comparison itself.
    """
    cols, vals = coupling.row(source)
    total = math.fsum(vals.tolist())
    if not total > 0.0:
        raise E5ISSelectionError("E5IS_SUPPORT_REQUIRES_POSITIVE_ROW_MASS")
    flow = {int(c): float(v) for c, v in zip(cols, vals, strict=True)}
    threshold = FLOW_SUPPORT_FRACTION * total
    ranked = _rank_targets(cols, vals, target_ids)
    ordered = [flow[t] for t in ranked]

    def prefix(n: int) -> float:
        return math.fsum(ordered[:n])

    # Locate with a float cumsum, then settle the exact shortest prefix with fsum.
    n = int(np.searchsorted(np.cumsum(ordered), threshold, side="left")) + 1
    n = max(1, min(n, len(ordered)))
    while n < len(ordered) and prefix(n) < threshold:
        n += 1
    while n > 1 and prefix(n - 1) >= threshold:
        n -= 1
    return tuple(ranked[:n]), total, prefix(n)


def functional_argmax(coupling: CouplingRows, source: int, target_ids: Sequence[str]) -> int:
    cols, vals = coupling.row(source)
    if cols.size == 0:
        raise E5ISSelectionError("E5IS_ARGMAX_REQUIRES_POSITIVE_ROW")
    return _rank_targets(cols, vals, target_ids)[0]


def _check_axes(
    source_ids: Sequence[str],
    target_ids: Sequence[str],
    source_mass: np.ndarray,
    source_role: np.ndarray,
    target_role: np.ndarray,
    coupling: CouplingRows,
) -> None:
    if (
        len(set(source_ids)) != len(source_ids)
        or len(set(target_ids)) != len(target_ids)
        or coupling.shape != (len(source_ids), len(target_ids))
        or np.asarray(source_mass).shape != (len(source_ids),)
        or np.asarray(source_role).shape != (len(source_ids),)
        or np.asarray(target_role).shape != (len(target_ids),)
        or not np.all(np.isfinite(np.asarray(source_mass, dtype=np.float64)))
    ):
        raise E5ISSelectionError("INVALID_E5IS_SELECTION_AXES")


def _base_eligible(
    source_ids: Sequence[str],
    target_ids: Sequence[str],
    source_mass: np.ndarray,
    source_role: np.ndarray,
    target_role: np.ndarray,
    coupling: CouplingRows,
) -> list[tuple[int, int, float]]:
    """Identity-case conditions 1-3: (source index, identity target index, B_r)."""
    target_index = {str(atom_id): index for index, atom_id in enumerate(target_ids)}
    result = []
    for r, atom_id in enumerate(source_ids):
        if not bool(source_role[r]) or not float(source_mass[r]) > 0.0:
            continue
        b_r = coupling.row_mass(r)
        if not b_r > 0.0:
            continue
        s_id = target_index.get(str(atom_id))
        if s_id is None or not bool(target_role[s_id]):
            continue
        result.append((r, s_id, b_r))
    return result


@dataclass(frozen=True, slots=True)
class CaseSelection:
    state: str
    design: str
    sources: tuple[int, ...]
    scores: tuple[float, ...]
    eligible_count: int
    missing_slots: int


def select_identity_cases(
    *,
    source_ids: Sequence[str],
    target_ids: Sequence[str],
    source_mass: np.ndarray,
    source_role: np.ndarray,
    target_role: np.ndarray,
    coupling: CouplingRows,
    count: int = CASES_PER_DESIGN,
) -> CaseSelection:
    """Decreasing q_id, then canonical source atom ID; no backfill."""
    _check_axes(source_ids, target_ids, source_mass, source_role, target_role, coupling)
    rows = []
    for r, s_id, b_r in _base_eligible(
        source_ids, target_ids, source_mass, source_role, target_role, coupling
    ):
        rows.append((coupling.flow(r, s_id) / b_r, r))
    ranked = sorted(rows, key=lambda row: (-row[0], str(source_ids[row[1]]).encode()))[:count]
    return CaseSelection(
        DEFINED if len(ranked) == count else INSUFFICIENT_IDENTITY,
        "E5-I",
        tuple(r for _q, r in ranked),
        tuple(q for q, _r in ranked),
        len(rows),
        count - len(ranked),
    )


def _rank_bin(rank: int, count: int, bins: int) -> int:
    return (rank * bins) // count


def select_identity_cases_stratified(
    *,
    source_ids: Sequence[str],
    target_ids: Sequence[str],
    source_mass: np.ndarray,
    source_role: np.ndarray,
    target_role: np.ndarray,
    coupling: CouplingRows,
    count: int = CASES_PER_DESIGN,
) -> CaseSelection:
    """Profile r12: q_id quartiles within the cell, top-1 per quartile.

    Eligible sources are ranked by decreasing q_id then canonical source atom ID;
    rank-based quartile q holds ranks with floor(4 * rank / n) == q (quartile 0 =
    highest q_id).  The first-ranked source of each quartile is selected.  An empty
    quartile is a typed shortfall; nothing is backfilled.
    """
    _check_axes(source_ids, target_ids, source_mass, source_role, target_role, coupling)
    rows = []
    for r, s_id, b_r in _base_eligible(
        source_ids, target_ids, source_mass, source_role, target_role, coupling
    ):
        rows.append((coupling.flow(r, s_id) / b_r, r))
    ranked = sorted(rows, key=lambda row: (-row[0], str(source_ids[row[1]]).encode()))
    chosen: list[tuple[float, int]] = []
    for quartile in range(count):
        members = [row for rank, row in enumerate(ranked) if _rank_bin(rank, len(ranked), count) == quartile]
        if members:
            chosen.append(members[0])
    return CaseSelection(
        DEFINED if len(chosen) == count else INSUFFICIENT_IDENTITY,
        "E5-I",
        tuple(r for _q, r in chosen),
        tuple(q for q, _r in chosen),
        len(rows),
        count - len(chosen),
    )


def select_split_cases(
    *,
    source_ids: Sequence[str],
    target_ids: Sequence[str],
    source_mass: np.ndarray,
    source_role: np.ndarray,
    target_role: np.ndarray,
    coupling: CouplingRows,
    identity_sources: Sequence[int],
    count: int = CASES_PER_DESIGN,
) -> CaseSelection:
    """Identity-case conditions, not an identity source, k_r >= 2; decreasing q_split then ID."""
    _check_axes(source_ids, target_ids, source_mass, source_role, target_role, coupling)
    excluded = {int(value) for value in identity_sources}
    rows = []
    for r, _s_id, b_r in _base_eligible(
        source_ids, target_ids, source_mass, source_role, target_role, coupling
    ):
        if r in excluded:
            continue
        support, _total, _b95 = functional_support(coupling, r, target_ids)
        if len(support) < 2:
            continue
        _cols, vals = coupling.row(r)
        rows.append((1.0 - float(np.max(vals)) / b_r, r))
    ranked = sorted(rows, key=lambda row: (-row[0], str(source_ids[row[1]]).encode()))[:count]
    return CaseSelection(
        DEFINED if len(ranked) == count else INSUFFICIENT_SPLIT,
        "E5-S",
        tuple(r for _q, r in ranked),
        tuple(q for q, _r in ranked),
        len(rows),
        count - len(ranked),
    )


def top_k_by_score(
    scores: np.ndarray, usable: np.ndarray, target_ids: Sequence[str], k: int
) -> tuple[int, ...] | None:
    """Top-k usable targets by decreasing score, canonical ID ties; None if < k."""
    values = np.asarray(scores, dtype=np.float64)
    mask = np.asarray(usable, dtype=bool)
    if values.shape != (len(target_ids),) or mask.shape != values.shape or k < 1:
        raise E5ISSelectionError("INVALID_E5IS_SCORE_AXIS")
    candidates = np.flatnonzero(mask)
    if np.any(~np.isfinite(values[candidates])):
        raise E5ISSelectionError("E5IS_NONFINITE_USABLE_SCORE")
    if candidates.size < k:
        return None
    # Only exact float equality ties reach the ID key.
    ranked = sorted(candidates.tolist(), key=lambda i: (-float(values[i]), str(target_ids[i]).encode()))
    return tuple(int(i) for i in ranked[:k])


def random_namespace(cell: str, design: str, source_atom_id: str) -> str:
    kind = {"E5-I": "identity", "E5-S": "split"}[design]
    return f"e5-is/minimal/v1/{cell}/{kind}/{source_atom_id}"


def random_top_k(
    usable: np.ndarray, target_ids: Sequence[str], *, namespace: str, k: int
) -> tuple[int, ...] | None:
    """Seed-1701 hash order over the native selector's usable universe."""
    mask = np.asarray(usable, dtype=bool)
    if mask.shape != (len(target_ids),) or k < 1:
        raise E5ISSelectionError("INVALID_E5IS_RANDOM_AXIS")
    candidates = np.flatnonzero(mask).tolist()
    if len(candidates) < k:
        return None
    seed = derive_seed(CAMPAIGN_SEED, namespace).to_bytes(8, "big")
    ranked = sorted(
        candidates,
        key=lambda i: (hashlib.sha256(seed + str(target_ids[i]).encode()).digest(), str(target_ids[i]).encode()),
    )
    return tuple(int(i) for i in ranked[:k])


def _doses(ids: Sequence[str], support: Sequence[int], dose: float) -> list[list[object]]:
    return [[str(ids[s]), float(dose)] for s in support]


def prescription_key(doses: Sequence[Sequence[object]]) -> str:
    """The prescription itself, canonicalized, so identical prescriptions compare equal."""
    return canonical_json(sorted([str(a), float(d)] for a, d in doses))


def build_identity_case(
    *,
    cell: str,
    source: int,
    source_ids: Sequence[str],
    target_ids: Sequence[str],
    source_mass: np.ndarray,
    target_mass: np.ndarray,
    coupling: CouplingRows,
    native_scores: np.ndarray,
    native_usable: np.ndarray,
) -> dict[str, object]:
    """Four fixed singletons and one common evaluation amount."""
    target_index = {str(a): i for i, a in enumerate(target_ids)}
    source_atom = str(source_ids[source])
    b_r = coupling.row_mass(source)
    s_id = target_index[source_atom]
    q_id = coupling.flow(source, s_id) / b_r
    native = top_k_by_score(native_scores, native_usable, target_ids, 1)
    random = random_top_k(native_usable, target_ids, namespace=random_namespace(cell, "E5-I", source_atom), k=1)
    targets: dict[str, int | None] = {
        "functional": functional_argmax(coupling, source, target_ids),
        "identity": s_id,
        "native": None if native is None else native[0],
        "random": None if random is None else random[0],
    }
    record: dict[str, object] = {
        "design": "E5-I",
        "source_atom_id": source_atom,
        "source_index": int(source),
        "B_r": b_r,
        "M0_r": float(source_mass[source]),
        "q_id": q_id,
        "random_namespace": random_namespace(cell, "E5-I", source_atom),
        "targets": {arm: (None if t is None else str(target_ids[t])) for arm, t in targets.items()},
        "native_score_of_target": {
            arm: (None if t is None or not bool(native_usable[t]) else float(native_scores[t]))
            for arm, t in targets.items()
        },
        "functional_flow_of_target": {
            arm: (None if t is None else coupling.flow(source, t)) for arm, t in targets.items()
        },
        "functional_equals_identity": targets["functional"] == s_id,
    }
    if any(t is None for t in targets.values()):
        record.update(state=INCOMPLETE_ARMS, B_eval=None, source_doses=None, target_doses=None)
        return record
    capacities = {arm: float(target_mass[t]) for arm, t in targets.items()}  # type: ignore[index]
    b_eval = min([b_r, *capacities.values()])
    record["target_M1"] = capacities
    record["B_eval"] = b_eval
    if not b_eval > 0.0:
        record.update(state=ZERO_COMMON_AMOUNT, source_doses=None, target_doses=None)
        return record
    target_doses = {
        arm: _doses(target_ids, (t,), b_eval / capacities[arm]) for arm, t in targets.items()  # type: ignore[arg-type]
    }
    record.update(
        state=DEFINED,
        source_doses=[[source_atom, b_eval / float(source_mass[source])]],
        target_doses=target_doses,
    )
    record["functional_identity_prescription_byte_identical"] = (
        canonical_json(target_doses["functional"]) == canonical_json(target_doses["identity"])
    )
    return record


def build_split_case(
    *,
    cell: str,
    source: int,
    source_ids: Sequence[str],
    target_ids: Sequence[str],
    source_mass: np.ndarray,
    target_mass: np.ndarray,
    coupling: CouplingRows,
    native_scores: np.ndarray,
    native_usable: np.ndarray,
    arms: Sequence[str] = SPLIT_ARMS,
) -> dict[str, object]:
    """Equal-cardinality supports, common amount, proportional allocation.

    With ``arms=SPLIT_ARMS_R12`` the singleton same-coordinate identity target joins
    the common-amount rule (B_eval also takes the minimum over C_id).
    """
    source_atom = str(source_ids[source])
    support_f, b_r, b_95 = functional_support(coupling, source, target_ids)
    k_r = len(support_f)
    cols, vals = coupling.row(source)
    native = top_k_by_score(native_scores, native_usable, target_ids, k_r)
    random = random_top_k(native_usable, target_ids, namespace=random_namespace(cell, "E5-S", source_atom), k=k_r)
    supports: dict[str, tuple[int, ...] | None] = {"functional": support_f, "native": native, "random": random}
    if "identity" in arms:
        s_id = {str(a): i for i, a in enumerate(target_ids)}.get(source_atom)
        supports["identity"] = None if s_id is None else (s_id,)
    record: dict[str, object] = {
        "design": "E5-S",
        "source_atom_id": source_atom,
        "source_index": int(source),
        "B_r": b_r,
        "B_r95": b_95,
        "M0_r": float(source_mass[source]),
        "k_r": k_r,
        "q_split": 1.0 - float(np.max(vals)) / b_r,
        "random_namespace": random_namespace(cell, "E5-S", source_atom),
        "supports": {arm: (None if s is None else [str(target_ids[t]) for t in s]) for arm, s in supports.items()},
        "functional_flow_on_support": {
            arm: (None if s is None else [coupling.flow(source, t) for t in s]) for arm, s in supports.items()
        },
        "native_scores_on_support": {
            arm: (None if s is None else [float(native_scores[t]) if bool(native_usable[t]) else None for t in s])
            for arm, s in supports.items()
        },
        "functional_row_support_size": int(cols.size),
    }
    if any(s is None for s in supports.values()):
        record.update(state=INCOMPLETE_ARMS, B_eval=None, source_doses=None, target_doses=None)
        return record
    full = {arm: s for arm, s in supports.items() if s is not None}
    record["overlap_counts"] = {
        f"{a}__{b}": len(set(full[a]) & set(full[b]))
        for i, a in enumerate(arms)
        for b in arms[i + 1 :]
    }
    capacities = {arm: math.fsum(float(target_mass[t]) for t in s) for arm, s in full.items()}
    b_eval = min([b_95, *capacities.values()])
    record["capacities"] = capacities
    record["B_eval"] = b_eval
    if not b_eval > 0.0:
        record.update(state=ZERO_COMMON_AMOUNT, source_doses=None, target_doses=None)
        return record
    arm_dose = {arm: b_eval / capacities[arm] for arm in arms}
    target_doses = {arm: _doses(target_ids, full[arm], arm_dose[arm]) for arm in arms}
    record.update(
        state=DEFINED,
        arm_fractional_dose=arm_dose,
        allocated_amounts={
            arm: [arm_dose[arm] * float(target_mass[t]) for t in full[arm]] for arm in arms
        },
        source_doses=[[source_atom, b_eval / float(source_mass[source])]],
        target_doses=target_doses,
    )
    return record


def reconstruction_metrics(source: np.ndarray, target: np.ndarray) -> dict[str, object]:
    """Normalized squared L2 (primary), normalized L1, signed-role TV, signed cosine."""
    v0 = np.asarray(source, dtype=np.float64)
    v1 = np.asarray(target, dtype=np.float64)
    if v0.shape != v1.shape or v0.ndim != 1 or not np.all(np.isfinite(v0)) or not np.all(np.isfinite(v1)):
        raise E5ISSelectionError("INVALID_E5IS_EFFECT_VECTORS")
    l2_den = math.fsum((v0 * v0).tolist())
    l1_den = math.fsum(np.abs(v0).tolist())
    result: dict[str, object] = {}
    if l2_den == 0.0:
        result["normalized_squared_l2"] = {"state": UNDEFINED_ZERO_SOURCE, "value": None}
    else:
        result["normalized_squared_l2"] = {"state": DEFINED, "value": math.fsum(((v0 - v1) ** 2).tolist()) / l2_den}
    if l1_den == 0.0:
        result["normalized_l1"] = {"state": UNDEFINED_ZERO_SOURCE, "value": None}
    else:
        result["normalized_l1"] = {"state": DEFINED, "value": math.fsum(np.abs(v0 - v1).tolist()) / l1_den}

    def profile(values: np.ndarray) -> np.ndarray | None:
        joined = np.concatenate((np.maximum(values, 0.0), np.maximum(-values, 0.0)))
        total = math.fsum(joined.tolist())
        return None if total == 0.0 else joined / total

    p0, p1 = profile(v0), profile(v1)
    result["signed_role_tv"] = (
        {"state": "UNDEFINED_ZERO_SIGNATURE", "value": None}
        if p0 is None or p1 is None
        else {"state": DEFINED, "value": 0.5 * math.fsum(np.abs(p0 - p1).tolist())}
    )
    t_l1 = math.fsum(np.abs(v1).tolist())
    result["gain_ratio"] = (
        {"state": UNDEFINED_ZERO_SOURCE, "value": None} if l1_den == 0.0 else {"state": DEFINED, "value": t_l1 / l1_den}
    )
    n0, n1 = math.sqrt(l2_den), math.sqrt(math.fsum((v1 * v1).tolist()))
    result["signed_cosine"] = (
        {"state": "UNDEFINED_ZERO_SIGNATURE", "value": None}
        if n0 == 0.0 or n1 == 0.0
        else {"state": DEFINED, "value": float(np.clip(math.fsum((v0 * v1).tolist()) / (n0 * n1), -1.0, 1.0))}
    )
    result["signed_alignment"] = dict(result["signed_cosine"])
    return result


def select_kappa_star(t_path: Mapping[float, float], q: float = 0.5) -> float:
    """Reporting tolerance: argmin |T(kappa) - q|, exact ties -> smaller kappa (q=.5 primary)."""
    grid = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    if tuple(sorted(t_path)) != grid or any(not np.isfinite(t_path[k]) for k in grid):
        raise E5ISSelectionError("UNAVAILABLE_NO_PARTIAL_SELECTION")
    return min(grid, key=lambda k: (abs(float(t_path[k]) - q), k))


__all__ = [name for name in dir() if not name.startswith("_")]
