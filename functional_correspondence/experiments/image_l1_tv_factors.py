"""Image-model unified-L1 factor reduction (amounts and signed roles).

This is deliberately only the primitive-to-factor stage.  The image-model
activation universe is too large for a candidate retrieval graph: its L1-TV
transport, support selection, and held-out evaluation use the shared exact
complete-Cartesian TV runner.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from functional_correspondence.experiments.image_datasets import D1A_V2_CLASS_IDS
from functional_correspondence.experiments.l1_tv import (
    GEOMETRY_ID,
    d1a_l1_tv_class_factors,
)


_EFFECT_RELATIVE = Path("artifacts/sec6_crossarch/effects.npz")
_MANIFEST_RELATIVE = Path("artifacts/sec6_crossarch/item_manifest.parquet")


class D1AL1TVUnavailable(RuntimeError):
    """Typed prerequisite failure; never replace it with a factor artifact."""

    def __init__(self, state: str) -> None:
        self.state = state
        super().__init__(state)


@dataclass(frozen=True, slots=True)
class D1AL1TVFactors:
    atom_ids: tuple[str, ...]
    amounts: np.ndarray
    roles: np.ndarray
    defined: np.ndarray


def _axis_ids(table, split: str) -> tuple[str, ...]:
    rows = table.filter(pc.equal(table["split"], split))
    ids = tuple(str(value) for value in rows["item_id"].to_pylist())
    classes = tuple(str(value) for value in rows["class_id"].to_pylist())
    expected_per_class = {"D_mass": 4, "D_role": 24, "D_adj": 4, "D_test": 8}[split]
    if len(ids) != 50 * expected_per_class or len(set(ids)) != len(ids):
        raise D1AL1TVUnavailable("INVALID_D1A_ITEM_MANIFEST_AXIS")
    expected_classes = tuple(class_id for class_id in D1A_V2_CLASS_IDS for _ in range(expected_per_class))
    if classes != expected_classes:
        raise D1AL1TVUnavailable("INVALID_D1A_ITEM_MANIFEST_CLASS_ORDER")
    return ids


def _unified_effects(
    mass: np.ndarray, role: np.ndarray, *, mass_ids: tuple[str, ...], role_ids: tuple[str, ...]
) -> np.ndarray:
    """Interleave the frozen 4+24 panels within every class.

    A global concatenation would give the same amount but a different declared
    item axis.  The functional axis is class-major, then D_mass/D_role order.
    """

    if mass.ndim != 3 or role.ndim != 3 or mass.shape[1:] != (200, 1) or role.shape[1:] != (1200, 1):
        raise D1AL1TVUnavailable("INVALID_D1A_EFFECT_ARRAY_SHAPE")
    if len(mass_ids) != 200 or len(role_ids) != 1200 or mass.shape[0] != role.shape[0]:
        raise D1AL1TVUnavailable("INVALID_D1A_EFFECT_AXIS")
    if not np.all(np.isfinite(mass)) or not np.all(np.isfinite(role)):
        raise D1AL1TVUnavailable("NONFINITE_D1A_EFFECT")
    return np.concatenate(
        (mass.reshape(mass.shape[0], 50, 4), role.reshape(role.shape[0], 50, 24)), axis=2
    )


def load_d1a_l1_tv_factors(root: Path) -> dict[tuple[str, str], D1AL1TVFactors]:
    """Reduce all four endpoint/level banks of the image effect bank."""

    try:
        table = pq.read_table(root / _MANIFEST_RELATIVE, columns=["item_id", "class_id", "split"])
        mass_ids = _axis_ids(table, "D_mass")
        role_ids = _axis_ids(table, "D_role")
        with np.load(root / _EFFECT_RELATIVE, allow_pickle=False) as bank:
            if str(bank["protocol"].item()) != "D-APPLICATION-NECESSITY-V2":
                raise D1AL1TVUnavailable("INVALID_D1A_EFFECT_PROTOCOL")
            if tuple(str(value) for value in bank["mass_item_ids"].tolist()) != mass_ids:
                raise D1AL1TVUnavailable("D1A_MASS_EFFECT_ITEM_AXIS_MISMATCH")
            if tuple(str(value) for value in bank["role_item_ids"].tolist()) != role_ids:
                raise D1AL1TVUnavailable("D1A_ROLE_EFFECT_ITEM_AXIS_MISMATCH")
            result: dict[tuple[str, str], D1AL1TVFactors] = {}
            for side in ("base", "derivative"):
                for level in ("weight", "activation"):
                    atom_ids = tuple(str(value) for value in bank[f"{side}_{level}_atom_ids"].tolist())
                    factors = d1a_l1_tv_class_factors(
                        _unified_effects(
                            np.asarray(bank[f"{side}_{level}_mass"], dtype=np.float64),
                            np.asarray(bank[f"{side}_{level}_role"], dtype=np.float64),
                            mass_ids=mass_ids,
                            role_ids=role_ids,
                        )
                    )
                    result[(side, level)] = D1AL1TVFactors(
                        atom_ids,
                        np.asarray(factors.mass, dtype=np.float64),
                        np.asarray(factors.measure.roles, dtype=np.float64),
                        np.asarray(factors.measure.defined, dtype=np.bool_),
                    )
    except D1AL1TVUnavailable:
        raise
    except (OSError, KeyError, ValueError) as error:
        raise D1AL1TVUnavailable("INVALID_D1A_PRIMITIVES") from error
    return result


def write_d1a_l1_tv_factor_artifact(root: Path, output: Path) -> Path:
    """Write the factor reduction of the image effect bank to a new directory."""

    factors = load_d1a_l1_tv_factors(root)
    output.mkdir(parents=True, exist_ok=False)
    payload = output / "factors.npz"
    values: dict[str, np.ndarray] = {}
    for (side, level), factor in sorted(factors.items()):
        prefix = f"{side}_{level}"
        values[f"{prefix}_atom_ids"] = np.asarray(factor.atom_ids)
        values[f"{prefix}_amounts"] = factor.amounts
        values[f"{prefix}_roles"] = factor.roles
        values[f"{prefix}_defined"] = factor.defined
    with payload.open("xb") as handle:
        np.savez(handle, geometry_id=np.asarray(GEOMETRY_ID), **values)
    return output


__all__ = [
    "D1AL1TVFactors",
    "D1AL1TVUnavailable",
    "load_d1a_l1_tv_factors",
    "write_d1a_l1_tv_factor_artifact",
]
