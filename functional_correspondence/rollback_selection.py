"""Pure selection, budget, composition, and readout primitives for the rollback experiment (section 6.1).

The rollback ranks units by how much of the fine-tuning change they carry, without a source
side. It reuses the section 2 effect banks and couplings only as inputs; it does not consume
selections, controls or outcomes of earlier target-set designs.

Everything here is deterministic numpy/stdlib code with no model or file access,
so it can be tested with in-memory fixtures before any outcome is opened.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from functional_correspondence.inputs import derive_seed

E6_SEED = 1701
BUDGET_FRACTIONS: tuple[str, ...] = ("0.01", "0.05", "0.10")
RANDOM_NAMESPACE = "e6-diff/minimal/v1/{cell}/{budget}"

UNDEFINED_ZERO_DIFF_SCORE_DENOMINATOR = "UNDEFINED_ZERO_DIFF_SCORE_DENOMINATOR"
UNDEFINED_ZERO_ENDPOINT_DIFFERENCE = "UNDEFINED_ZERO_ENDPOINT_DIFFERENCE"
UNDEFINED_ZERO_TARGET_MASS = "UNDEFINED_ZERO_TARGET_MASS_FRACTION"
CONTROL_MATCHING_FAILURE = "TYPED_CONTROL_MATCHING_FAILURE_INSUFFICIENT_CLASS_STRATUM"
REPRESENTATIVE_STABILITY_UNAVAILABLE = "NOT_AVAILABLE_FROM_FROZEN_PARENT"


class E6DiffError(ValueError):
    """Invalid rollback selection input; never converted into an empty valid selection."""


def budget_count(fraction: str, inventory_count: int) -> int:
    """Budget rule k_b = max(1, ceil(b * N)), evaluated in exact rational arithmetic."""

    if fraction not in BUDGET_FRACTIONS:
        raise E6DiffError("E6_UNREGISTERED_BUDGET_FRACTION")
    if type(inventory_count) is not int or inventory_count <= 0:
        raise E6DiffError("E6_INVALID_INVENTORY_COUNT")
    value = Fraction(fraction) * inventory_count
    return max(1, math.ceil(value))


def identity_diagonal(
    rows: np.ndarray, columns: np.ndarray, values: np.ndarray, count: int
) -> np.ndarray:
    """Return Pi_{r_id(s), s} for a same-inventory coupling (identity = same index)."""

    rows = np.asarray(rows, dtype=np.int64)
    columns = np.asarray(columns, dtype=np.int64)
    values = np.asarray(values, dtype=np.float64)
    if (
        rows.shape != columns.shape
        or rows.shape != values.shape
        or rows.ndim != 1
        or np.any(rows < 0)
        or np.any(columns < 0)
        or np.any(rows >= count)
        or np.any(columns >= count)
        or not np.all(np.isfinite(values))
        or np.any(values < 0.0)
    ):
        raise E6DiffError("E6_INVALID_COUPLING")
    on_diagonal = rows == columns
    return np.bincount(
        columns[on_diagonal], weights=values[on_diagonal], minlength=count
    ).astype(np.float64)


@dataclass(frozen=True, slots=True)
class FunctionalScores:
    """Functional consequential/fractional scores over the accepted kappa path."""

    identity_flow: np.ndarray  # (N, K) Pi_{r_id(s), s}(kappa)
    identity_fraction: np.ndarray  # (N, K), NaN where M1 == 0 (typed undefined)
    fraction_defined: np.ndarray  # (N,) bool: M1 > 0
    d_func: np.ndarray  # (N,), NaN where undefined
    c_func: np.ndarray  # (N,), always defined
    fraction_range: np.ndarray  # (N,), NaN where undefined
    fraction_variance: np.ndarray  # (N,), population variance over kappa; NaN if undefined


def functional_scores(target_mass: np.ndarray, identity_flow: np.ndarray) -> FunctionalScores:
    """d^func = 1 - mean_k f_id(k); c^func = mean_k [M1 - Pi_id(k)]."""

    mass = np.asarray(target_mass, dtype=np.float64)
    flow = np.asarray(identity_flow, dtype=np.float64)
    if (
        mass.ndim != 1
        or flow.ndim != 2
        or flow.shape[0] != mass.shape[0]
        or flow.shape[1] < 1
        or not np.all(np.isfinite(mass))
        or not np.all(np.isfinite(flow))
        or np.any(mass < 0.0)
        or np.any(flow < 0.0)
    ):
        raise E6DiffError("E6_INVALID_FUNCTIONAL_SCORE_INPUT")
    tolerance = 512.0 * np.finfo(np.float64).eps * np.maximum(mass, 1.0)
    if np.any(flow > mass[:, None] + tolerance[:, None]):
        raise E6DiffError("E6_IDENTITY_FLOW_EXCEEDS_TARGET_CAPACITY")
    defined = mass > 0.0
    fraction = np.full(flow.shape, np.nan, dtype=np.float64)
    fraction[defined] = flow[defined] / mass[defined, None]
    d_func = np.full(mass.shape, np.nan, dtype=np.float64)
    d_func[defined] = 1.0 - np.mean(fraction[defined], axis=1)
    c_func = np.mean(mass[:, None] - flow, axis=1)
    fraction_range = np.full(mass.shape, np.nan, dtype=np.float64)
    fraction_variance = np.full(mass.shape, np.nan, dtype=np.float64)
    fraction_range[defined] = np.max(fraction[defined], axis=1) - np.min(fraction[defined], axis=1)
    fraction_variance[defined] = np.var(fraction[defined], axis=1)
    return FunctionalScores(
        flow, fraction, defined, d_func, c_func, fraction_range, fraction_variance
    )


@dataclass(frozen=True, slots=True)
class NativeScores:
    """Level-native normalized diff D and its consequential weighting c = M1 * D."""

    defined: np.ndarray
    fractional: np.ndarray  # D^{W/A}, NaN where undefined
    consequential: np.ndarray  # c^{W/A}, NaN where undefined


def native_scores(
    difference_energy: np.ndarray,
    base_energy: np.ndarray,
    sft_energy: np.ndarray,
    target_mass: np.ndarray,
) -> NativeScores:
    """D = ||a1-a0||^2 / (0.5(||a1||^2+||a0||^2)); zero denominator is typed."""

    diff = np.asarray(difference_energy, dtype=np.float64)
    base = np.asarray(base_energy, dtype=np.float64)
    sft = np.asarray(sft_energy, dtype=np.float64)
    mass = np.asarray(target_mass, dtype=np.float64)
    if (
        diff.ndim != 1
        or any(array.shape != diff.shape for array in (base, sft, mass))
        or not all(np.all(np.isfinite(array)) for array in (diff, base, sft, mass))
        or any(np.any(array < 0.0) for array in (diff, base, sft, mass))
    ):
        raise E6DiffError("E6_INVALID_NATIVE_SCORE_INPUT")
    denominator = 0.5 * (base + sft)
    defined = denominator > 0.0
    fractional = np.full(diff.shape, np.nan, dtype=np.float64)
    fractional[defined] = diff[defined] / denominator[defined]
    consequential = np.full(diff.shape, np.nan, dtype=np.float64)
    consequential[defined] = mass[defined] * fractional[defined]
    return NativeScores(defined, fractional, consequential)


def descending_order(
    scores: np.ndarray, defined: np.ndarray, atom_ids: Sequence[str]
) -> np.ndarray:
    """Decreasing score over defined atoms; exact ties broken by canonical atom-ID bytes."""

    values = np.asarray(scores, dtype=np.float64)
    mask = np.asarray(defined, dtype=bool)
    if values.shape != (len(atom_ids),) or mask.shape != values.shape:
        raise E6DiffError("E6_INVALID_RANKING_INPUT")
    if len(set(atom_ids)) != len(atom_ids):
        raise E6DiffError("E6_DUPLICATE_ATOM_IDS")
    eligible = np.flatnonzero(mask)
    if np.any(~np.isfinite(values[eligible])):
        raise E6DiffError("E6_NONFINITE_DEFINED_SCORE")
    id_rank = np.empty(len(atom_ids), dtype=np.int64)
    id_rank[np.array(sorted(range(len(atom_ids)), key=lambda i: atom_ids[i].encode("utf-8")))] = (
        np.arange(len(atom_ids))
    )
    # lexsort: last key is primary.
    order = np.lexsort((id_rank[eligible], -values[eligible]))
    return eligible[order].astype(np.int64)


@dataclass(frozen=True, slots=True)
class BudgetSelection:
    """One arm's frozen top-k selection with boundary and tie descriptors."""

    indices: np.ndarray
    k: int
    boundary: dict[str, object]
    margins: np.ndarray  # score_i - score_{(k+1)} for selected atoms; NaN if no k+1


def select_top_k(order: np.ndarray, scores: np.ndarray, k: int) -> BudgetSelection:
    """Take the first k of a frozen order and persist descriptive boundary information."""

    order = np.asarray(order, dtype=np.int64)
    values = np.asarray(scores, dtype=np.float64)
    if type(k) is not int or k < 1:
        raise E6DiffError("E6_INVALID_BUDGET_COUNT")
    if order.size < k:
        raise E6DiffError("E6_INSUFFICIENT_DEFINED_ATOMS_FOR_BUDGET")
    selected = order[:k]
    last = float(values[selected[-1]])
    if order.size > k:
        first_excluded = float(values[order[k]])
        margins = values[selected] - first_excluded
        tied_selected = int(np.count_nonzero(values[selected] == last))
        tied_total = int(np.count_nonzero(values[order] == last))
        boundary: dict[str, object] = {
            "last_selected_index": int(selected[-1]),
            "last_selected_score": last,
            "first_excluded_index": int(order[k]),
            "first_excluded_score": first_excluded,
            "boundary_gap": last - first_excluded,
            "exact_tie_at_boundary": bool(last == first_excluded),
            "atoms_with_boundary_score_selected": tied_selected,
            "atoms_with_boundary_score_total": tied_total,
            "tie_resolution": "canonical_atom_id_utf8_ascending",
        }
    else:
        margins = np.full(k, np.nan, dtype=np.float64)
        boundary = {
            "last_selected_index": int(selected[-1]),
            "last_selected_score": last,
            "first_excluded_index": None,
            "first_excluded_score": None,
            "boundary_gap": None,
            "exact_tie_at_boundary": False,
            "atoms_with_boundary_score_selected": int(np.count_nonzero(values[selected] == last)),
            "atoms_with_boundary_score_total": int(np.count_nonzero(values[order] == last)),
            "tie_resolution": "canonical_atom_id_utf8_ascending",
        }
    return BudgetSelection(selected.copy(), k, boundary, margins)


def composition(
    indices: np.ndarray,
    atom_classes: Sequence[str],
    layers: np.ndarray,
    orientations: Sequence[str],
) -> dict[str, dict[str, int]]:
    """Class, layer, orientation, and class-by-layer histograms (string keys, sorted)."""

    idx = [int(value) for value in np.asarray(indices, dtype=np.int64)]
    layer_values = np.asarray(layers, dtype=np.int64)

    def hist(values: Sequence[object]) -> dict[str, int]:
        counts = Counter(str(value) for value in values)
        return {key: counts[key] for key in sorted(counts)}

    return {
        "class": hist([atom_classes[i] for i in idx]),
        "layer": hist([int(layer_values[i]) for i in idx]),
        "orientation": hist([orientations[i] for i in idx]),
        "class_by_layer": hist([f"{atom_classes[i]}@{int(layer_values[i])}" for i in idx]),
    }


def hash_order(indices: Sequence[int], atom_ids: Sequence[str], seed_bytes: bytes) -> list[int]:
    """Seeded source-blind order: sha256(seed || atom_id), ties by atom-ID bytes."""

    return sorted(
        (int(index) for index in indices),
        key=lambda index: (
            hashlib.sha256(seed_bytes + atom_ids[index].encode("utf-8")).digest(),
            atom_ids[index].encode("utf-8"),
        ),
    )


def random_namespace(cell: str, budget: str) -> str:
    if not cell or budget not in BUDGET_FRACTIONS:
        raise E6DiffError("E6_INVALID_RANDOM_NAMESPACE")
    return RANDOM_NAMESPACE.format(cell=cell, budget=budget)


@dataclass(frozen=True, slots=True)
class MatchedRandom:
    state: str
    indices: np.ndarray | None
    required_class_counts: dict[str, int]
    realized_class_counts: dict[str, int] | None
    namespace: str


def composition_matched_random(
    *,
    functional_indices: np.ndarray,
    atom_classes: Sequence[str],
    atom_ids: Sequence[str],
    cell: str,
    budget: str,
) -> MatchedRandom:
    """Match the Functional arm's realized native atom-class histogram exactly.

    Within each class stratum of the full target inventory, atoms are hash-ordered
    under seed 1701 / namespace e6-diff/minimal/v1/<cell>/<budget>; the first n_c
    are taken.  A stratum with fewer than n_c atoms is a typed matching failure,
    never a fallback to another class.
    """

    if len(atom_classes) != len(atom_ids):
        raise E6DiffError("E6_INVALID_RANDOM_INPUT")
    namespace = random_namespace(cell, budget)
    seed = derive_seed(E6_SEED, namespace).to_bytes(8, "big")
    required = Counter(atom_classes[int(i)] for i in np.asarray(functional_indices))
    required_sorted = {key: required[key] for key in sorted(required)}
    strata: dict[str, list[int]] = {}
    for index, atom_class in enumerate(atom_classes):
        if atom_class in required:
            strata.setdefault(atom_class, []).append(index)
    chosen: list[int] = []
    for atom_class in sorted(required):
        members = strata.get(atom_class, [])
        if len(members) < required[atom_class]:
            return MatchedRandom(CONTROL_MATCHING_FAILURE, None, required_sorted, None, namespace)
        chosen.extend(hash_order(members, atom_ids, seed)[: required[atom_class]])
    realized = Counter(atom_classes[i] for i in chosen)
    realized_sorted = {key: realized[key] for key in sorted(realized)}
    if realized_sorted != required_sorted or len(set(chosen)) != len(chosen):
        return MatchedRandom(
            CONTROL_MATCHING_FAILURE, None, required_sorted, realized_sorted, namespace
        )
    return MatchedRandom(
        "MATCHED", np.asarray(chosen, dtype=np.int64), required_sorted, realized_sorted, namespace
    )


def weight_union_parameter_count(
    groups: Sequence[Mapping[str, object]], parameter_shapes: Mapping[str, tuple[int, int]]
) -> dict[str, object]:
    """Tensor-element union of row/column masks: |R|*cols + |C|*rows - |R|*|C| per matrix.

    Each group mapping carries ``parameter_name``, ``axis`` ('output' rows / 'input'
    columns), and ``coordinates``.
    """

    rows: dict[str, set[int]] = {}
    cols: dict[str, set[int]] = {}
    naive = 0
    for group in groups:
        name = str(group["parameter_name"])
        axis = str(group["axis"])
        coordinates = [int(value) for value in group["coordinates"]]  # type: ignore[union-attr]
        shape = parameter_shapes[name]
        target = rows if axis == "output" else cols
        if axis not in {"output", "input"}:
            raise E6DiffError("E6_INVALID_WEIGHT_AXIS")
        limit = shape[0] if axis == "output" else shape[1]
        if any(not 0 <= value < limit for value in coordinates):
            raise E6DiffError("E6_WEIGHT_COORDINATE_OUT_OF_RANGE")
        target.setdefault(name, set()).update(coordinates)
        naive += len(coordinates) * (shape[1] if axis == "output" else shape[0])
    per_matrix: dict[str, int] = {}
    for name in sorted(set(rows) | set(cols)):
        n_rows, n_cols = parameter_shapes[name]
        r = len(rows.get(name, set()))
        c = len(cols.get(name, set()))
        per_matrix[name] = r * n_cols + c * n_rows - r * c
    return {
        "union_parameter_count": int(sum(per_matrix.values())),
        "sum_of_group_parameter_counts": int(naive),
        "matrices_touched": len(per_matrix),
        "per_matrix_union_count": per_matrix,
    }


@dataclass(frozen=True, slots=True)
class GammaDiff:
    state_l1: str
    gamma_l1: float | None
    state_l2: str
    gamma_l2: float | None
    sum_abs_delta: float
    sum_abs_residual: float
    sum_sq_delta: float
    sum_sq_residual: float


def gamma_diff(delta: np.ndarray, residual: np.ndarray) -> GammaDiff:
    """gamma_L1 = 1 - sum|e|/sum|Delta|; gamma_L2 diagnostic; negatives kept."""

    d = np.asarray(delta, dtype=np.float64)
    e = np.asarray(residual, dtype=np.float64)
    if d.ndim != 1 or e.shape != d.shape or not np.all(np.isfinite(d)) or not np.all(np.isfinite(e)):
        raise E6DiffError("E6_INVALID_GAMMA_INPUT")
    abs_d, abs_e = float(np.sum(np.abs(d))), float(np.sum(np.abs(e)))
    sq_d, sq_e = float(np.sum(d * d)), float(np.sum(e * e))
    l1_state, l1 = ("DEFINED", 1.0 - abs_e / abs_d) if abs_d > 0.0 else (
        UNDEFINED_ZERO_ENDPOINT_DIFFERENCE,
        None,
    )
    l2_state, l2 = ("DEFINED", 1.0 - sq_e / sq_d) if sq_d > 0.0 else (
        UNDEFINED_ZERO_ENDPOINT_DIFFERENCE,
        None,
    )
    return GammaDiff(l1_state, l1, l2_state, l2, abs_d, abs_e, sq_d, sq_e)


UNDEFINED_ZERO_AGREEING_DIFFERENCE = "UNDEFINED_ZERO_AGREEING_ENDPOINT_DIFFERENCE"


def changed_agreeing_split(delta: np.ndarray) -> np.ndarray:
    """changed = |Delta_i| >= median(|Delta|) (arm-independent); returns the boolean mask."""

    d = np.abs(np.asarray(delta, dtype=np.float64))
    if d.ndim != 1 or d.size == 0 or not np.all(np.isfinite(d)):
        raise E6DiffError("E6_INVALID_SPLIT_INPUT")
    return d >= np.median(d)


def two_dimensional_outcome(delta: np.ndarray, residual: np.ndarray) -> dict[str, object]:
    """2-D outcome: changed-item recovery (gamma_L1 on changed), agreeing-item drift.

    drift = sum_{agreeing} |e_i - Delta_i| / sum_{agreeing} |Delta_i|; e_i - Delta_i equals
    R_patched - R_1, i.e. how far the intervention moves SFT on items where the
    endpoints already agree.  Zero denominators are typed; negatives are kept.
    """

    d = np.asarray(delta, dtype=np.float64)
    e = np.asarray(residual, dtype=np.float64)
    changed = changed_agreeing_split(d)
    recovery = gamma_diff(d[changed], e[changed])
    agreeing = ~changed
    denominator = float(np.sum(np.abs(d[agreeing])))
    numerator = float(np.sum(np.abs(e[agreeing] - d[agreeing])))
    if agreeing.any() and denominator > 0.0:
        drift = {"state": "DEFINED", "value": numerator / denominator}
    else:
        drift = {"state": UNDEFINED_ZERO_AGREEING_DIFFERENCE, "value": None}
    pooled = gamma_diff(d, e)
    return {
        "n_changed": int(changed.sum()),
        "n_agreeing": int(agreeing.sum()),
        "median_abs_delta": float(np.median(np.abs(d))),
        "changed_recovery_gamma_L1": {"state": recovery.state_l1, "value": recovery.gamma_l1},
        "agreeing_drift": drift,
        "pooled_gamma_L1_diagnostic": {"state": pooled.state_l1, "value": pooled.gamma_l1},
        "pooled_gamma_L2_diagnostic": {"state": pooled.state_l2, "value": pooled.gamma_l2},
    }


def overlap(left: np.ndarray, right: np.ndarray) -> dict[str, float | int]:
    a = {int(value) for value in np.asarray(left)}
    b = {int(value) for value in np.asarray(right)}
    union = a | b
    return {
        "intersection": len(a & b),
        "union": len(union),
        "jaccard": (len(a & b) / len(union)) if union else float("nan"),
    }


__all__ = [
    "BUDGET_FRACTIONS",
    "CONTROL_MATCHING_FAILURE",
    "E6DiffError",
    "E6_SEED",
    "REPRESENTATIVE_STABILITY_UNAVAILABLE",
    "UNDEFINED_ZERO_DIFF_SCORE_DENOMINATOR",
    "UNDEFINED_ZERO_ENDPOINT_DIFFERENCE",
    "UNDEFINED_ZERO_TARGET_MASS",
    "budget_count",
    "composition",
    "composition_matched_random",
    "descending_order",
    "functional_scores",
    "gamma_diff",
    "hash_order",
    "identity_diagonal",
    "native_scores",
    "overlap",
    "random_namespace",
    "select_top_k",
    "weight_union_parameter_count",
]
