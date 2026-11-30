"""Role geometries: functional amount, role profile, role cost and the certified coupling solver of each.

Each geometry is a subpackage of this package. ``load_geometry(name)`` returns it;
``policy_geometry(path)`` reads the name a coupling policy selects.
``"l1_tv"``: L1 functional amount, sign-split L1 role profile and total-variation role cost
(the paper's geometry, :mod:`functional_correspondence.geometry.l1_tv`).
``"l2_cosine"``: L1 functional amount, squared sign-split role profile and cosine role cost
(:mod:`functional_correspondence.geometry.l2_cosine`).
"""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType

GEOMETRIES = ("l1_tv", "l2_cosine")


def load_geometry(name: str) -> ModuleType:
    """Return the geometry package ``functional_correspondence.geometry.<name>``."""

    if name not in GEOMETRIES:
        raise ValueError(f"unknown geometry {name!r}; available: {', '.join(GEOMETRIES)}")
    return importlib.import_module(f"{__name__}.{name}")


def policy_geometry(policy_path: Path) -> str:
    """The geometry a coupling policy names in ``geometry.package``; ``"l1_tv"`` when absent."""

    import yaml

    geometry = yaml.safe_load(Path(policy_path).read_text(encoding="utf-8")).get("geometry")
    return geometry.get("package", "l1_tv") if isinstance(geometry, dict) else "l1_tv"


__all__ = ["GEOMETRIES", "load_geometry", "policy_geometry"]
