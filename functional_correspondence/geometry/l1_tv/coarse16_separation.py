"""Coarse K=16 profile factors for the L1-TV geometry.

``Coarse16L1TVFactors`` has the same fields and arithmetic as
``CompactL1TVFactors`` in :mod:`functional_correspondence.geometry.l1_tv.
separation`.  Everything downstream of the factors' content -- the
complete-Cartesian Hellinger-screened exact-TV scan (``scan_complete_tv``,
``scan_complete_tv_cuda``, ``separate_complete_tv_cuda``) and the persistent
CUDA workspace (``CudaTVWorkspace``) -- is a pure function of
``.profiles``/``.defined``/``.kind``/``.exact_costs`` and is reused unmodified
by a coarse caller, passing a ``Coarse16L1TVFactors`` instance wherever a
``CompactL1TVFactors`` duck-typed object is expected.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from functional_correspondence.geometry.l1_tv.amount_role_cost import (
    adjacent_tree_sum,
    compact_signed_roles_from_effects,
    normalize_nonnegative_profiles,
)
from functional_correspondence.geometry.l1_tv.separation import ProfileKind


@dataclass(frozen=True, slots=True)
class Coarse16L1TVFactors:
    """Normalized coarse profiles.

    Field-for-field identical in shape to ``CompactL1TVFactors``; every
    consumer downstream of construction (the exact-TV scan, the CUDA
    workspace, the certified runner's ``_working_costs``) reads only
    ``profiles``/``totals``/``defined``/``kind``/``exact_costs``,
    so this object can be passed anywhere that duck-typed contract is
    expected without touching a single line of the shape-generic scanning
    code in ``separation``.
    """

    profiles: NDArray[np.float64]
    totals: NDArray[np.float64]
    defined: NDArray[np.bool_]
    kind: ProfileKind

    @classmethod
    def from_signed_effects(cls, item_by_atom_effects: ArrayLike) -> Coarse16L1TVFactors:
        measure = compact_signed_roles_from_effects(item_by_atom_effects, atom_axis=1, item_axis=0)
        return cls._new(measure.signed_roles, measure.totals, measure.defined, "signed")

    @classmethod
    def from_nonnegative(cls, item_by_atom_values: ArrayLike) -> Coarse16L1TVFactors:
        values = np.asarray(item_by_atom_values, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError("nonnegative factors require an item-by-atom matrix")
        measure = normalize_nonnegative_profiles(values.T)
        return cls._new(measure.profiles, measure.totals, measure.defined, "nonnegative")

    @classmethod
    def _new(
        cls,
        profiles: NDArray[np.float64],
        totals: NDArray[np.float64],
        defined: NDArray[np.bool_],
        kind: ProfileKind,
    ) -> Coarse16L1TVFactors:
        for value in (profiles, totals, defined):
            value.flags.writeable = False
        return cls(profiles, totals, defined, kind)

    def exact_costs(
        self,
        other: Coarse16L1TVFactors,
        rows: ArrayLike,
        columns: ArrayLike,
        *,
        batch_size: int = 2048,
    ) -> NDArray[np.float64]:
        """Canonical exact TV for aligned pairs -- verbatim copy, shape-generic.

        Identical formula and code to ``CompactL1TVFactors.exact_costs``; only
        ``.profiles``/``.defined``/``.kind`` are consulted.
        """

        if self.kind != other.kind or self.profiles.shape[1] != other.profiles.shape[1]:
            raise ValueError("TV factor kinds and coordinate axes must match")
        r, c = np.asarray(rows), np.asarray(columns)
        if (
            r.ndim != 1
            or r.shape != c.shape
            or not np.issubdtype(r.dtype, np.integer)
            or not np.issubdtype(c.dtype, np.integer)
        ):
            raise ValueError("paired TV coordinates must be aligned integer vectors")
        if (
            np.any(r < 0)
            or np.any(r >= self.profiles.shape[0])
            or np.any(c < 0)
            or np.any(c >= other.profiles.shape[0])
            or np.any(~self.defined[r])
            or np.any(~other.defined[c])
            or batch_size < 1
        ):
            raise ValueError("paired TV coordinates require defined in-range roles")
        result = np.empty(r.size, dtype=np.float64)
        for start in range(0, r.size, batch_size):
            stop = min(start + batch_size, r.size)
            left = self.profiles[r[start:stop]]
            right = other.profiles[c[start:stop]]
            if self.kind == "signed":
                delta = np.concatenate(
                    (
                        np.abs(np.maximum(left, 0.0) - np.maximum(right, 0.0)),
                        np.abs(np.maximum(-left, 0.0) - np.maximum(-right, 0.0)),
                    ),
                    axis=1,
                )
            else:
                delta = np.abs(left - right)
            result[start:stop] = 0.5 * adjacent_tree_sum(delta, axis=1)
        tolerance = 64.0 * np.finfo(np.float64).eps
        if np.any(result < -tolerance) or np.any(result > 1.0 + tolerance):
            raise ValueError("NUMERICAL_INVALID_TV_COST")
        return np.clip(result, 0.0, 1.0)

    def _sqrt_parts(self, rows: slice) -> tuple[NDArray[np.float64], ...]:
        block = self.profiles[rows]
        if self.kind == "nonnegative":
            return (np.sqrt(block),)
        return (np.sqrt(np.maximum(block, 0.0)), np.sqrt(np.maximum(-block, 0.0)))


__all__ = ["Coarse16L1TVFactors"]
