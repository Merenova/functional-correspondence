"""Shared loaders for the same-location checks of Section 4.2 and Figure 1b (read-only, float64 reductions).

Definitions (Section 2): mass m_u = mean_x |g_u(x)| / sum; signed role on items S = sign-split g_u[S] / sum_S |g_u|;
role distance d_F^S = 1/2 ||r_u^S - r_v^S||_1 (= 1/2 ||p_u - p_v||_1 of the L1-normalised signed profile);
activation-profile distance d_R^S = 1 - cos(e_u[S], e_v[S]) on the nonnegative activation profile (per-item mean
squared write norm). Base and SFT rows of a bank are aligned: the same row is the same location.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BANKS = ROOT / "results/method/effect_banks"
AXES = ROOT / "results/method/effect_bank_axes"
HALVES = ROOT / "results/sec4_finetuning/half_item_couplings"
LENS_ITEMS = ROOT / "inputs/lens_items.json"

PAIRS = {"OLMo": "E4_OLMO_7B_BASE_TO_SFT", "Tulu": "E4_TULU_8B_BASE_TO_SFT"}
CELLS = [(p, l) for p in ("OLMo", "Tulu") for l in ("general", "instruction")]


def cell_dir(pair: str, side: str, lens: str) -> Path:
    return BANKS / f"{PAIRS[pair]}__{side}__{lens}"


def checked_npy(path: Path) -> np.ndarray:
    """Open .npy read-only via mmap after checking header-declared size == file size."""
    with open(path, "rb") as f:
        ver = np.lib.format.read_magic(f)
        rd = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = rd(f)
        off = f.tell()
    need = off + int(np.prod(shape)) * np.dtype(dtype).itemsize
    have = os.path.getsize(path)
    if need != have:
        raise ValueError(f"{path}: header expects {need} bytes, file has {have}")
    assert not fortran and np.dtype(dtype) == np.float32 and shape[1] == 768, (path, shape, dtype)
    return np.load(path, mmap_mode="r", allow_pickle=False)


def effects_path(pair: str, side: str, lens: str) -> Path:
    return cell_dir(pair, side, lens) / "activation_effects_atom_by_item_f32.npy"


def rep_path(pair: str, side: str, lens: str) -> Path:
    return cell_dir(pair, side, lens) / "activation_representation_atom_by_item_f32.npy"


def to64(mm: np.ndarray, chunk: int = 65536) -> np.ndarray:
    out = np.empty(mm.shape, np.float64)
    for a in range(0, mm.shape[0], chunk):
        out[a:a + chunk] = mm[a:a + chunk]
    return out


def atom_ids(pair: str, lens: str) -> np.ndarray:
    with np.load(AXES / f"{PAIRS[pair]}__base__{lens}.npz", allow_pickle=False) as z:
        return np.asarray(z["activation_atom_ids"]).astype(str)


def item_ids(pair: str, lens: str) -> list[str]:
    m = json.loads((cell_dir(pair, "base", lens) / "metadata.json").read_text())
    assert m["ordered_axis"] == "D_mass_THEN_D_role" and m["functional_item_count"] == 768
    return list(m["functional_item_ids"])


def halves(pair: str) -> tuple[np.ndarray, np.ndarray]:
    """F = half A items, H = half B items (column indices) of the half-item refit (refit_weight_couplings_half_items).
    The halves are a column split of the 768 items, so the same split serves both lenses."""
    p = pair.lower()
    a = np.array(sorted(json.loads((HALVES / f"{p}_A/x14_run_meta.json").read_text())["items"]), np.int64)
    b = np.array(sorted(json.loads((HALVES / f"{p}_B/x14_run_meta.json").read_text())["items"]), np.int64)
    assert len(np.intersect1d(a, b)) == 0 and len(a) + len(b) == 768
    return a, b


def norm_role(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = np.abs(g).sum(1)
    ok = s > 0
    p = np.zeros_like(g)
    p[ok] = g[ok] / s[ok, None]
    return p, ok


def unit_rep(e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.sqrt((e * e).sum(1))
    ok = n > 0
    q = np.zeros_like(e)
    q[ok] = e[ok] / n[ok, None]
    return q, ok


_TEXTS = None


def item_texts() -> dict[str, str]:
    global _TEXTS
    if _TEXTS is None:
        L = json.loads(LENS_ITEMS.read_text())
        _TEXTS = {it["stable_id"]: bytes.fromhex(it["canonical_utf8_hex"]).decode("utf-8") for it in L["items"]}
    return _TEXTS
