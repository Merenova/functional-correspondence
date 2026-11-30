"""Input helpers for the planted-at-scale test: a cell's rollback kappa* selection and its activation endpoints."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT,):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

V3 = ROOT / "results/sec6_rollback/rankings"


def load_v3_cell(tag: str):
    """kappa* selection of rank_by_unmatched_mass.py (source of the G = unmatched_A arm and of target_mass M1)."""
    doc = json.loads((V3 / "selection" / tag / "selection.json").read_text())
    return doc, np.load(ROOT / doc["artifacts"]["scores"]["path"]), np.load(ROOT / doc["artifacts"]["selections"]["path"])


def load_endpoints(label: str):
    """load_activation_cells.load_endpoints (ids, amounts, signed D_func roles via signed_factors_and_mass), also
    returning the effect banks it read."""
    from functional_correspondence.geometry.l1_tv.certified_runner import signed_factors_and_mass
    from experiments.sec3_planted.load_activation_cells import bank_paths, r12_cell

    cell = r12_cell(label)
    out, used = [], {}
    for side in ("base", "sft"):
        axis_path, ep = bank_paths(cell["edge_id"], cell["lens"], side)
        with np.load(axis_path, allow_pickle=False) as ax:
            ids = tuple(str(v) for v in ax["activation_atom_ids"].tolist())
        if not ep.is_file():
            raise FileNotFoundError(f"X5_EFFECTS_BANK_UNAVAILABLE:{ep.relative_to(ROOT)}")
        used[side] = {"path": str(ep)}
        eff = np.load(ep, mmap_mode="r", allow_pickle=False)
        assert eff.dtype == np.float32 and eff.shape == (len(ids), 768)
        fac, mass = signed_factors_and_mass(np.asarray(eff).T)
        out.append((ids, np.asarray(mass, np.float64), fac))
    return cell, out, used
