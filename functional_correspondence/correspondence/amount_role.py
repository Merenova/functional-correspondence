from __future__ import annotations

# NumPy reductions expose dynamic scalar types to the type checker.
# pyright: reportAny=false
import numpy as np
from numpy.typing import ArrayLike, NDArray


class UndefinedRoleError(ValueError):
    """The registered effect has no energy from which to define a role."""


def functional_amount(
    item_amounts: ArrayLike, *, defined: ArrayLike | None = None
) -> NDArray[np.float64]:
    """Average a registered nonnegative amount provider over items."""

    values = np.asarray(item_amounts, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("amount provider output must be an item-by-atom matrix")
    mask = (
        np.ones(values.shape, dtype=np.bool_)
        if defined is None
        else np.asarray(defined, dtype=np.bool_)
    )
    if mask.shape != values.shape:
        raise ValueError("defined mask must have the same shape as amount values")
    selected = values[mask]
    if not np.all(np.isfinite(selected)):
        raise ValueError("defined amounts must be finite")
    if np.any(selected < 0.0):
        raise ValueError("defined amounts must be nonnegative")
    counts = np.sum(mask, axis=0)
    empty = np.flatnonzero(counts == 0)
    if empty.size:
        raise ValueError(f"atom {int(empty[0])} has no defined amounts")
    amounts = np.empty(values.shape[1], dtype=np.float64)
    for atom in range(values.shape[1]):
        atom_values = values[mask[:, atom], atom]
        scale = float(np.max(atom_values))
        amounts[atom] = 0.0 if scale == 0.0 else scale * float(np.mean(atom_values / scale))
    return amounts


def normalize_mass(amount: ArrayLike) -> NDArray[np.float64]:
    """Normalize one endpoint's raw functional amounts to unit transport mass."""

    values = np.asarray(amount, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("amount must be one-dimensional")
    if not np.all(np.isfinite(values)):
        raise ValueError("amount must be finite")
    if np.any(values < 0.0):
        raise ValueError("amount must be nonnegative")
    scale = float(np.max(values, initial=0.0))
    if scale == 0.0:
        raise ValueError("amount must have a positive total")
    scaled = values / scale
    return scaled / np.sum(scaled)


def role_moment(effects: ArrayLike) -> NDArray[np.float64]:
    """Return the trace-normalized second moment of one atom's effects."""

    values = np.asarray(effects, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("effects must be an item-by-readout matrix")
    if not np.all(np.isfinite(values)):
        raise ValueError("effects must be finite")
    scale = float(np.max(np.abs(values), initial=0.0))
    if scale == 0.0:
        raise UndefinedRoleError("role is undefined for zero effect energy")
    scaled = values / scale
    energy = float(np.sum(scaled * scaled))
    return (scaled.T @ scaled) / energy


def role_cost(source: ArrayLike, target: ArrayLike) -> float:
    """Return the gain- and polarity-invariant Frobenius role cost."""

    left = np.asarray(source, dtype=np.float64)
    right = np.asarray(target, dtype=np.float64)
    if left.ndim != 2 or left.shape[0] != left.shape[1] or right.shape != left.shape:
        raise ValueError("role moments must have the same square shape")
    if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
        raise ValueError("role moments must be finite")
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0.0:
        raise UndefinedRoleError("cost is undefined for a zero role moment")
    cosine = float(np.sum(left * right)) / denominator
    return float(np.clip(1.0 - cosine, 0.0, 1.0))
