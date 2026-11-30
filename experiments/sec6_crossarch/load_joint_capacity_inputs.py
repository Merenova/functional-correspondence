"""Joint-capacity test (image models): shared constants and loaders."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT,):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from experiments.sec6_crossarch.run_cka_comparison_initial import canonical, npz_bytes, sides, write_once  # noqa: E402,F401

OUT = ROOT / "results/sec6_crossarch/joint_capacity"
WORK = OUT / "work"
FACTORS = ROOT / "results/sec6_crossarch/amounts_roles/factors.npz"
COUPLING = {"base_to_derivative": ROOT / "results/sec6_crossarch/couplings/activation/kappa-0.3/pinned_coupling.npz",
            "derivative_to_base": ROOT / "results/sec6_crossarch/couplings/activation_derivative_to_base/kappa-0.3/pinned_coupling.npz"}
DIRS = ("base_to_derivative", "derivative_to_base")
TAG = {"base_to_derivative": "b2d", "derivative_to_base": "d2b"}
KAPPA = 0.3
POOL = 2000
N_PACKETS = 16
SIZE = 32
N_RANDOM = 20
NEAREST = 50
SEED = 20260925
SEL = OUT / "selection.json"


def fsum(x) -> float:
    return math.fsum(float(v) for v in np.asarray(x, np.float64).ravel())


def factors():
    with np.load(FACTORS, allow_pickle=False) as z:
        return {s: {"ids": tuple(str(a) for a in z[f"{s}_activation_atom_ids"].tolist()),
                    "mass": np.asarray(z[f"{s}_activation_amounts"], np.float64),
                    "roles": np.asarray(z[f"{s}_activation_roles"], np.float64),
                    "defined": np.asarray(z[f"{s}_activation_defined"], bool)} for s in ("base", "derivative")}


def coupling(direction: str):
    with np.load(COUPLING[direction], allow_pickle=False) as z:
        return (np.asarray(z["rows"], np.int64), np.asarray(z["columns"], np.int64), np.asarray(z["values"], np.float64),
                tuple(int(x) for x in z["shape"]))


def byte_rank(ids) -> np.ndarray:
    order = sorted(range(len(ids)), key=lambda i: ids[i].encode())
    r = np.empty(len(ids), np.int64)
    r[order] = np.arange(len(ids))
    return r
