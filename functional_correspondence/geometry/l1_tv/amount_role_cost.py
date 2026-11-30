"""Shared L1 functional amount and linear sign-split TV geometry.

This module is the only scientific implementation of
``l1-signsplit-tv-unified-dfunc/v1``.  Experiment modules supply readouts and
frozen axes; they must not reimplement amount, role normalization, or TV.
The older squared/cosine helpers in ``amount_role`` are kept unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

GEOMETRY_ID: Final = "l1-signsplit-tv-unified-dfunc/v1"
REPRESENTATIVE_SCOPE: Final = "CONDITIONAL_ON_PINNED_CERTIFIED_PRIMAL"
E4_KAPPAS: Final[tuple[float, ...]] = tuple(j / 10 for j in range(1, 10))


class L1TVUnavailable(RuntimeError):
    """A typed scientific prerequisite failure, never an ordinary zero."""

    def __init__(self, state: str) -> None:
        self.state = state
        super().__init__(state)


@dataclass(frozen=True, slots=True)
class SignedMeasureBatch:
    """One endpoint's atomwise amount and normalized signed causal roles."""

    amounts: NDArray[np.float64]
    roles: NDArray[np.float64]
    defined: NDArray[np.bool_]
    unavailable_reasons: tuple[str | None, ...]
    item_count: int
    coordinate_count: int
    geometry_id: str = GEOMETRY_ID


@dataclass(frozen=True, slots=True)
class CompactSignedRoleBatch:
    """Normalized signed roles before their lossless positive/negative expansion."""

    totals: NDArray[np.float64]
    signed_roles: NDArray[np.float64]
    defined: NDArray[np.bool_]
    unavailable_reasons: tuple[str | None, ...]
    item_count: int
    coordinate_count: int
    geometry_id: str = GEOMETRY_ID


@dataclass(frozen=True, slots=True)
class NormalizedProfileBatch:
    """Normalized nonnegative profiles for representation or realization TV."""

    totals: NDArray[np.float64]
    profiles: NDArray[np.float64]
    defined: NDArray[np.bool_]
    unavailable_reasons: tuple[str | None, ...]


def adjacent_tree_sum(values: ArrayLike, *, axis: int = -1) -> NDArray[np.float64]:
    """Reduce adjacent leaves deterministically in binary64 along ``axis``."""

    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 0:
        return np.asarray(array, dtype=np.float64)
    axis = _normalize_axis_index(axis, array.ndim)
    current = np.moveaxis(array, axis, -1).copy()
    while current.shape[-1] > 1:
        pairs = current.shape[-1] // 2
        reduced = current[..., : 2 * pairs : 2] + current[..., 1 : 2 * pairs : 2]
        if current.shape[-1] % 2:
            reduced = np.concatenate((reduced, current[..., -1:]), axis=-1)
        current = reduced
    if current.shape[-1] == 0:
        return np.zeros(current.shape[:-1], dtype=np.float64)
    return current[..., 0]


def _finite_array(values: ArrayLike, *, name: str) -> NDArray[np.float64]:
    result = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite")
    return result


def _normalize_axis_index(axis: int, ndim: int) -> int:
    if type(axis) is not int:
        raise TypeError("axis must be an integer")
    normalized = axis + ndim if axis < 0 else axis
    if normalized < 0 or normalized >= ndim:
        raise np.AxisError(axis, ndim=ndim)
    return normalized


def _freeze(array: NDArray[np.float64] | NDArray[np.bool_]):
    result = np.ascontiguousarray(array)
    result.flags.writeable = False
    return result


def compact_signed_roles_from_effects(
    effects: ArrayLike,
    *,
    atom_axis: int = 0,
    item_axis: int = 1,
) -> CompactSignedRoleBatch:
    """Reduce signed effects through the canonical shared L1 normalization.

    The item divisor is exactly the number of items.  Every remaining axis is a
    readout-coordinate axis and is summed, not averaged.
    """

    values = _finite_array(effects, name="signed effects")
    if values.ndim < 2:
        raise ValueError("signed effects require distinct atom and item axes")
    atom_axis = _normalize_axis_index(atom_axis, values.ndim)
    item_axis = _normalize_axis_index(item_axis, values.ndim)
    if atom_axis == item_axis:
        raise ValueError("atom and item axes must be distinct")
    canonical = np.moveaxis(values, (atom_axis, item_axis), (0, 1))
    atom_count, item_count = canonical.shape[:2]
    if atom_count == 0 or item_count == 0:
        raise ValueError("signed effects require nonempty atom and item axes")
    coordinates = canonical.reshape(atom_count, item_count, -1)
    coordinate_count = coordinates.shape[2]
    flat = coordinates.reshape(atom_count, -1)
    totals = adjacent_tree_sum(np.abs(flat), axis=1)
    defined = totals > 0.0
    signed_roles = np.full(flat.shape, np.nan, dtype=np.float64)
    if np.any(defined):
        signed_roles[defined] = flat[defined] / totals[defined, None]
    return CompactSignedRoleBatch(
        totals=_freeze(np.asarray(totals, dtype=np.float64)),
        signed_roles=_freeze(signed_roles),
        defined=_freeze(np.asarray(defined, dtype=np.bool_)),
        unavailable_reasons=tuple(
            None if flag else "ZERO_ATOM_FUNCTIONAL_AMOUNT" for flag in defined
        ),
        item_count=item_count,
        coordinate_count=coordinate_count,
    )


def signed_measure_from_effects(
    effects: ArrayLike,
    *,
    atom_axis: int = 0,
    item_axis: int = 1,
) -> SignedMeasureBatch:
    """Expand the canonical compact signed roles into positive/negative blocks."""

    compact = compact_signed_roles_from_effects(
        effects,
        atom_axis=atom_axis,
        item_axis=item_axis,
    )
    roles = np.full(
        (compact.signed_roles.shape[0], 2 * compact.signed_roles.shape[1]),
        np.nan,
        dtype=np.float64,
    )
    if np.any(compact.defined):
        signed = compact.signed_roles[compact.defined]
        roles[compact.defined] = np.concatenate(
            (np.maximum(signed, 0.0), np.maximum(-signed, 0.0)), axis=1
        )
    return SignedMeasureBatch(
        amounts=_freeze(np.asarray(compact.totals / compact.item_count, dtype=np.float64)),
        roles=_freeze(roles),
        defined=compact.defined,
        unavailable_reasons=compact.unavailable_reasons,
        item_count=compact.item_count,
        coordinate_count=compact.coordinate_count,
    )


def signed_measure_from_parts(
    positive: ArrayLike,
    negative: ArrayLike,
    *,
    item_count: int,
) -> SignedMeasureBatch:
    """Reduce preaggregated nonnegative positive/negative causal coordinates."""

    pos = _finite_array(positive, name="positive causal parts")
    neg = _finite_array(negative, name="negative causal parts")
    if pos.ndim != 2 or neg.shape != pos.shape or pos.shape[0] == 0 or pos.shape[1] == 0:
        raise ValueError("positive and negative parts must be aligned atom-by-coordinate matrices")
    if np.any(pos < 0.0) or np.any(neg < 0.0):
        raise ValueError("positive and negative causal parts must be nonnegative")
    if type(item_count) is not int or item_count <= 0:
        raise ValueError("item_count must be a positive integer")
    raw = np.concatenate((pos, neg), axis=1)
    totals = adjacent_tree_sum(raw, axis=1)
    defined = totals > 0.0
    roles = np.full(raw.shape, np.nan, dtype=np.float64)
    roles[defined] = raw[defined] / totals[defined, None]
    return SignedMeasureBatch(
        amounts=_freeze(np.asarray(totals / np.float64(item_count), dtype=np.float64)),
        roles=_freeze(roles),
        defined=_freeze(np.asarray(defined, dtype=np.bool_)),
        unavailable_reasons=tuple(
            None if flag else "ZERO_ATOM_FUNCTIONAL_AMOUNT" for flag in defined
        ),
        item_count=item_count,
        coordinate_count=pos.shape[1],
    )


def normalize_endpoint_mass(amounts: ArrayLike) -> NDArray[np.float64]:
    values = _finite_array(amounts, name="functional amounts")
    if values.ndim != 1 or values.size == 0 or np.any(values < 0.0):
        raise ValueError("functional amounts must be a nonempty nonnegative vector")
    total = float(adjacent_tree_sum(values))
    if total == 0.0:
        raise L1TVUnavailable("ZERO_ENDPOINT_FUNCTIONAL_MASS")
    return _freeze(np.asarray(values / total, dtype=np.float64))


def normalize_nonnegative_profiles(values: ArrayLike) -> NormalizedProfileBatch:
    profiles = _finite_array(values, name="nonnegative profiles")
    if profiles.ndim != 2 or min(profiles.shape) == 0 or np.any(profiles < 0.0):
        raise ValueError("nonnegative profiles must be a nonempty atom-by-coordinate matrix")
    totals = adjacent_tree_sum(profiles, axis=1)
    defined = totals > 0.0
    normalized = np.full(profiles.shape, np.nan, dtype=np.float64)
    normalized[defined] = profiles[defined] / totals[defined, None]
    return NormalizedProfileBatch(
        totals=_freeze(np.asarray(totals, dtype=np.float64)),
        profiles=_freeze(normalized),
        defined=_freeze(np.asarray(defined, dtype=np.bool_)),
        unavailable_reasons=tuple(None if flag else "ZERO_PROFILE_MASS" for flag in defined),
    )


def pairwise_total_variation(
    source_profiles: ArrayLike,
    target_profiles: ArrayLike,
    *,
    source_defined: ArrayLike | None = None,
    target_defined: ArrayLike | None = None,
    block_size: int = 64,
) -> NDArray[np.float64]:
    """Exact complete-product TV; undefined pairs remain NaN."""

    source = np.asarray(source_profiles, dtype=np.float64)
    target = np.asarray(target_profiles, dtype=np.float64)
    if source.ndim != 2 or target.ndim != 2 or source.shape[1] != target.shape[1]:
        raise ValueError("source and target profiles must have one common coordinate axis")
    if block_size < 1:
        raise ValueError("block_size must be positive")
    s_defined = (
        np.all(np.isfinite(source), axis=1)
        if source_defined is None
        else np.asarray(source_defined, dtype=np.bool_)
    )
    t_defined = (
        np.all(np.isfinite(target), axis=1)
        if target_defined is None
        else np.asarray(target_defined, dtype=np.bool_)
    )
    if s_defined.shape != (source.shape[0],) or t_defined.shape != (target.shape[0],):
        raise ValueError("defined masks must align with profile rows")
    if not np.all(np.isfinite(source[s_defined])) or not np.all(np.isfinite(target[t_defined])):
        raise ValueError("defined profiles must be finite")
    if np.any(source[s_defined] < 0.0) or np.any(target[t_defined] < 0.0):
        raise ValueError("defined profiles must be nonnegative")
    tolerance = 64.0 * np.finfo(np.float64).eps
    source_totals = adjacent_tree_sum(source[s_defined], axis=1)
    target_totals = adjacent_tree_sum(target[t_defined], axis=1)
    if np.any(np.abs(source_totals - 1.0) > tolerance) or np.any(
        np.abs(target_totals - 1.0) > tolerance
    ):
        raise ValueError("defined TV profiles must each sum to one")
    result = np.full((source.shape[0], target.shape[0]), np.nan, dtype=np.float64)
    target_ids = np.flatnonzero(t_defined)
    for start in range(0, source.shape[0], block_size):
        source_ids = np.arange(start, min(start + block_size, source.shape[0]))
        source_ids = source_ids[s_defined[source_ids]]
        if source_ids.size == 0 or target_ids.size == 0:
            continue
        delta = np.abs(source[source_ids, None, :] - target[None, target_ids, :])
        result[np.ix_(source_ids, target_ids)] = 0.5 * adjacent_tree_sum(delta, axis=2)
    finite = result[np.ix_(np.flatnonzero(s_defined), target_ids)]
    if np.any(finite < -tolerance) or np.any(finite > 1.0 + tolerance):
        raise ValueError("NUMERICAL_INVALID_TV_COST")
    result[np.isfinite(result)] = np.clip(result[np.isfinite(result)], 0.0, 1.0)
    return result
