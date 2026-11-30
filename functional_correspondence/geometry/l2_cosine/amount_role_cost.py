"""L1 functional amount, squared sign-split role profile and cosine role cost.

The earlier role geometry of the method (``l2-signsplit-squared-cosine/v1``):

- amount ``C_r = mean_x |g_r(x)|`` over all items (D_mass and D_role), mass ``M_r = C_r / sum_q C_q``
  (the same items, L1 reduction and normalizer as ``geometry.l1_tv``, so the endpoint mass is the same);
- role ``rho_r = ([g_r]_+^2, [-g_r]_+^2) / sum_x g_r(x)^2`` over the D_role items, the item
  axis doubled into a positive block followed by a negative block;
- cost ``K(r, s) = 1 - cos(rho_r, rho_s)`` in [0, 1].

The effect banks hold the D_mass items in columns 0-255 and the D_role items in columns
256-767 (``D_mass_THEN_D_role``), so both parts are column slices of the same bank.

Cosine is scale invariant, so the factors keep the unnormalized energies
``e_r = ([g_r]_+^2, [-g_r]_+^2)`` and the row norm ``||e_r|| = sqrt(sum_x g_r(x)^4)``,
computed from the values before the split.  A role with zero energy is undefined; it keeps
zero energy and the unit norm, so every pair it is part of has cost exactly 1, which is
never eligible for a kappa below 1.  All reductions are float64 adjacent-leaf tree sums.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from functional_correspondence.geometry.l1_tv.amount_role_cost import (
    E4_KAPPAS,
    REPRESENTATIVE_SCOPE,
    adjacent_tree_sum,
    normalize_endpoint_mass,
)

GEOMETRY_ID: Final = "l2-signsplit-squared-cosine/v1"
AMOUNT_COLUMNS: Final = (0, 768)
ROLE_COLUMNS: Final = (256, 768)
ProfileKind = Literal["signed", "nonnegative"]

__all__ = [
    "AMOUNT_COLUMNS",
    "E4_KAPPAS",
    "GEOMETRY_ID",
    "REPRESENTATIVE_SCOPE",
    "ROLE_COLUMNS",
    "CosineFactors",
    "factors_and_mass",
    "functional_amounts",
    "normalize_endpoint_mass",
    "sign_split_energy",
]


def _columns(item_by_atom: ArrayLike, columns: tuple[int, int], *, name: str) -> NDArray[np.float64]:
    """Atom-by-item float64 copy of the item rows ``columns[0]:columns[1]``."""

    values = item_by_atom if isinstance(item_by_atom, np.ndarray) else np.asarray(item_by_atom)
    start, stop = (int(value) for value in columns)
    if values.ndim != 2 or not 0 <= start < stop <= values.shape[0] or values.shape[1] == 0:
        raise ValueError(f"{name} items {columns} outside an item-by-atom matrix of shape {values.shape}")
    result = np.array(values[start:stop].T, dtype=np.float64, order="C")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} effects must be finite")
    return result


def functional_amounts(
    item_by_atom: ArrayLike, *, columns: tuple[int, int] = AMOUNT_COLUMNS
) -> NDArray[np.float64]:
    """``mean_x |g_r(x)|`` over the amount items (float64 tree sum, divided by the item count)."""

    values = _columns(item_by_atom, columns, name="amount")
    return adjacent_tree_sum(np.abs(values), axis=1) / np.float64(values.shape[1])


def sign_split_energy(values: ArrayLike) -> NDArray[np.float64]:
    """``concat([v]_+^2, [-v]_+^2)`` along the last axis (the item axis doubles)."""

    array = np.asarray(values, dtype=np.float64)
    width = array.shape[-1]
    energy = np.empty((*array.shape[:-1], 2 * width), dtype=np.float64)
    positive, negative = energy[..., :width], energy[..., width:]
    np.maximum(array, 0.0, out=positive)
    np.multiply(positive, positive, out=positive)
    np.minimum(array, 0.0, out=negative)
    np.multiply(negative, negative, out=negative)
    return energy


def _freeze(array: np.ndarray) -> np.ndarray:
    array.flags.writeable = False
    return array


@dataclass(frozen=True, slots=True)
class CosineFactors:
    """Role energies of one endpoint: ``energy`` (atoms x doubled items), row ``norm``, ``defined``.

    ``normal_raw_products``: every product of two nonzero energies (and every ``g^4``) is a
    normal float64, true for any float32 input; the normalized GPU screen requires it.

    ``geometry_id`` and the factor object itself are the identity a GPU workspace is bound to
    (:class:`~.separation.CudaCosineWorkspace` accepts only the very factor objects it was
    built from), so factors of another geometry or other input data cannot reuse it.
    """

    energy: NDArray[np.float64]
    norm: NDArray[np.float64]
    defined: NDArray[np.bool_]
    kind: ProfileKind
    item_count: int
    normal_raw_products: bool
    geometry_id: str = GEOMETRY_ID

    @classmethod
    def from_signed_effects(
        cls, item_by_atom: ArrayLike, *, columns: tuple[int, int] = ROLE_COLUMNS
    ) -> CosineFactors:
        """Squared sign-split roles of signed effects on the role items ``columns``."""

        values = _columns(item_by_atom, columns, name="role")
        fourth = values * values
        np.multiply(fourth, fourth, out=fourth)
        norm = np.sqrt(adjacent_tree_sum(fourth, axis=1))
        del fourth
        energy = sign_split_energy(values)
        return cls._new(energy, norm, "signed", values.shape[1])

    @classmethod
    def from_nonnegative(
        cls, item_by_atom: ArrayLike, *, columns: tuple[int, int] = ROLE_COLUMNS
    ) -> CosineFactors:
        """Nonnegative item energies used as given (no split, no squaring)."""

        energy = _columns(item_by_atom, columns, name="role")
        if np.any(energy < 0.0):
            raise ValueError("nonnegative role energies must be nonnegative")
        norm = np.sqrt(adjacent_tree_sum(energy * energy, axis=1))
        return cls._new(energy, norm, "nonnegative", energy.shape[1])

    @classmethod
    def _new(
        cls, energy: np.ndarray, norm: np.ndarray, kind: ProfileKind, item_count: int
    ) -> CosineFactors:
        if not np.all(np.isfinite(norm)) or not np.all(np.isfinite(energy)):
            raise ValueError("role energy overflow")
        defined = norm > 0.0
        if np.any(energy[~defined] != 0.0):
            raise ValueError("NONZERO_PROFILE_NORM_UNDERFLOW_IS_NOT_UNDEFINED_ROLE")
        norm[~defined] = 1.0
        smallest = np.min(energy, where=energy > 0.0, initial=np.inf)
        normal = bool(smallest >= np.sqrt(np.finfo(np.float64).tiny))
        return cls(_freeze(energy), _freeze(norm), _freeze(defined), kind, int(item_count), normal)

    @property
    def width(self) -> int:
        return int(self.energy.shape[1])

    def exact_costs(
        self,
        other: CosineFactors,
        rows: ArrayLike,
        columns: ArrayLike,
        *,
        batch_size: int = 4096,
    ) -> NDArray[np.float64]:
        """Canonical float64 ``1 - cos`` for aligned pairs; exactly 1 when a role is undefined.

        ``dot = tree_sum(e_r * e_s)`` over the doubled item axis (positive block first),
        ``cos = dot / (||e_r|| * ||e_s||)``, ``K = 1 - clip(cos, 0, 1)``.
        """

        if (
            self.geometry_id != other.geometry_id
            or self.kind != other.kind
            or self.energy.shape[1] != other.energy.shape[1]
        ):
            raise ValueError("cosine factor geometries, kinds and item axes must match")
        r, c = np.asarray(rows), np.asarray(columns)
        if (
            r.ndim != 1
            or r.shape != c.shape
            or (r.size and (not np.issubdtype(r.dtype, np.integer) or not np.issubdtype(c.dtype, np.integer)))
            or np.any(r < 0)
            or np.any(r >= self.energy.shape[0])
            or np.any(c < 0)
            or np.any(c >= other.energy.shape[0])
            or batch_size < 1
        ):
            raise ValueError("paired cosine coordinates must be aligned in-range integer vectors")
        cosine = np.empty(r.size, dtype=np.float64)
        for start in range(0, r.size, batch_size):
            stop = min(start + batch_size, r.size)
            rr, cc = r[start:stop], c[start:stop]
            dot = adjacent_tree_sum(self.energy[rr] * other.energy[cc], axis=1)
            cosine[start:stop] = dot / (self.norm[rr] * other.norm[cc])
        tolerance = 64.0 * np.finfo(np.float64).eps
        if not np.all(np.isfinite(cosine)) or np.any(cosine < -tolerance) or np.any(cosine > 1.0 + tolerance):
            raise ValueError("NUMERICAL_INVALID_ROLE_COST")
        return 1.0 - np.clip(cosine, 0.0, 1.0)


def factors_and_mass(
    item_by_atom: ArrayLike,
    *,
    kind: ProfileKind = "signed",
    amount_columns: tuple[int, int] = AMOUNT_COLUMNS,
    role_columns: tuple[int, int] = ROLE_COLUMNS,
) -> tuple[CosineFactors, NDArray[np.float64]]:
    """Role factors on the role items and normalized endpoint mass from the amount items."""

    if kind == "signed":
        factors = CosineFactors.from_signed_effects(item_by_atom, columns=role_columns)
    elif kind == "nonnegative":
        factors = CosineFactors.from_nonnegative(item_by_atom, columns=role_columns)
    else:
        raise ValueError(f"unknown profile kind {kind!r}")
    amounts = functional_amounts(item_by_atom, columns=amount_columns)
    return factors, normalize_endpoint_mass(amounts)
