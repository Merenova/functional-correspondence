"""Shared helpers of the nearest-target scans (Base -> SFT).

Cells: the four ActDiff cells, each at its kappa* with the coupling selected for the
section 5.2 target sets.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT,):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

OUT = ROOT / "results/sec3_planted"
WORK = OUT / "nearest_targets"
R12 = ROOT / "results/sec5_prediction/target_sets"
R12_SELECTION = R12 / "selection"
BANKS = ROOT / "results/method"
TOPC = 256            # per-source candidate edges for Greedy (declared fallback) and NN-k
SCAN_TOPK = 320       # fp32 prefilter width (>= TOPC)
REFINE_TOP = 16       # fp32 top candidates re-evaluated in canonical float64 for s*(r)


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def write_once(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"X1E4_OUTPUT_EXISTS:{path}")
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as s:
            s.write(payload)
            s.flush()
            os.fsync(s.fileno())
        os.link(tmp, path)
    finally:
        os.unlink(tmp)


def r12_cell(label: str) -> dict:
    return json.loads((R12_SELECTION / f"{label}.json").read_text())


def bank_paths(edge_id: str, lens: str, side: str) -> tuple[Path, Path]:
    """Unit-id axis (run/method.sh effect_bank_axes) and D_func activation effect bank (compute_effect_banks) of one endpoint."""
    stem = f"{edge_id}__{side}__{lens}"
    return BANKS / "effect_bank_axes" / f"{stem}.npz", BANKS / "effect_banks" / stem / "activation_effects_atom_by_item_f32.npy"


def load_endpoints(label: str):
    """Rebuild ids, amounts and signed roles exactly as the couplings did (signed_factors_and_mass over D_func effects)."""
    from functional_correspondence.geometry.l1_tv.certified_runner import signed_factors_and_mass

    cell = r12_cell(label)
    out = []
    for side in ("base", "sft"):
        axis_path, effects_path = bank_paths(cell["edge_id"], cell["lens"], side)
        with np.load(axis_path, allow_pickle=False) as ax:
            ids = tuple(str(v) for v in ax["activation_atom_ids"].tolist())
        eff = np.load(effects_path, mmap_mode="r", allow_pickle=False)
        assert eff.dtype == np.float32 and eff.shape == (len(ids), 768)
        fac, mass = signed_factors_and_mass(np.asarray(eff).T)
        out.append((ids, np.asarray(mass, np.float64), fac))
    return cell, out


def load_coupling(cell: dict):
    sc = cell["selected_coupling"]
    p = ROOT / sc["path"]
    z = np.load(p, allow_pickle=False)
    return p, np.asarray(z["rows"], np.int64), np.asarray(z["columns"], np.int64), np.asarray(z["values"], np.float64), tuple(int(x) for x in z["shape"])


def byte_rank(ids) -> np.ndarray:
    order = sorted(range(len(ids)), key=lambda i: ids[i].encode("utf-8"))
    r = np.empty(len(ids), np.int64)
    r[np.asarray(order)] = np.arange(len(ids))
    return r
