#!/usr/bin/env python3
"""SFT checkpoint trajectory, step 1 (GPU): per-endpoint reductions + per-pair exact kappa=.6 edge lists.

Usage: build_trajectory_edges.py --pairs SRC:TGT[,SRC:TGT...] --device cuda:1
Labels: Base, 1k, 5k, 10k, 21k, 32k, Final (checkpoint fp32 banks, <BANKS>/<label>/act_f32.npy) and
Base_canon / Final_canon (canonical unified banks).
Writes WORK/endpoints/<label>.npz and WORK/couplings/<src>__<tgt>/edges.npz (+ same-locus / off-locus K).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT,):
    sys.path.insert(0, str(p))
from experiments.sec3_planted.scan_nearest_targets_activation import tv64  # noqa: E402

KAPPA = 0.6
OUT = ROOT / "results/sec4_finetuning/checkpoint_trajectory"
WORK = OUT
BANKS = Path(os.environ.get("X27_BANKS", str(OUT / "banks")))
UNIFIED = ROOT / "results/method/effect_banks"
N_OFF = 1_000_000

_CACHE: dict[str, tuple] = {}


def bank_path(label: str) -> Path:
    if label.endswith("_canon"):
        side = {"Base_canon": "base", "Final_canon": "sft"}[label]
        return UNIFIED / f"E4_OLMO_7B_BASE_TO_SFT__{side}__instruction" / "activation_effects_atom_by_item_f32.npy"
    return BANKS / label / "act_f32.npy"


def endpoint(label: str):
    if label in _CACHE:
        return _CACHE[label]
    from functional_correspondence.geometry.l1_tv.certified_runner import signed_factors_and_mass

    eff = np.load(bank_path(label), mmap_mode="r", allow_pickle=False)
    assert eff.dtype == np.float32 and eff.shape[1] == 768, eff.shape
    fac, mass = signed_factors_and_mass(np.asarray(eff).T)
    amounts = np.asarray(fac.totals, np.float64) / 768.0
    ep = WORK / "endpoints" / f"{label}.npz"
    if not ep.exists():
        ep.parent.mkdir(parents=True, exist_ok=True)
        np.savez(ep, amounts=amounts, mass=np.asarray(mass, np.float64), defined=np.asarray(fac.defined))
    _CACHE[label] = (fac, np.asarray(mass, np.float64), amounts)
    return _CACHE[label]


def weighted_median(x: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, 0.5 * c[-1])])


def pair(src: str, tgt: str, dev: torch.device) -> None:
    out = WORK / "couplings" / f"{src}__{tgt}"
    if (out / "edges.npz").exists():
        print(json.dumps({"skip": str(out)}), flush=True)
        return
    t0 = time.time()
    F0, M0, _ = endpoint(src)
    F1, M1, _ = endpoint(tgt)
    si, ti = np.flatnonzero(F0.defined), np.flatnonzero(F1.defined)
    m = M1.size
    Y32 = torch.tensor(np.asarray(F1.profiles[ti], np.float32), device=dev)
    Y64 = torch.tensor(np.asarray(F1.profiles[ti], np.float64), device=dev)
    R, C, K = [], [], []
    for c0 in range(0, si.size, 256):
        src_idx = si[c0:c0 + 256]
        X64 = torch.tensor(np.asarray(F0.profiles[src_idx], np.float64), device=dev)
        d = torch.cdist(X64.float(), Y32, p=1.0).mul_(0.5)
        r, c = torch.nonzero(d < KAPPA + 1e-4, as_tuple=True)
        k64 = tv64(X64[r], Y64[c])
        keep = k64 < KAPPA
        R.append(src_idx[r[keep].cpu().numpy()]); C.append(ti[c[keep].cpu().numpy()]); K.append(k64[keep].cpu().numpy())
        del d, r, c, k64, keep, X64
    rows, cols, costs = (np.concatenate(x) for x in (R, C, K))
    key = rows.astype(np.int64) * m + cols
    order = np.argsort(key)
    rows, cols, costs = rows[order], cols[order], costs[order]
    del Y32
    # Panel C: same-locus K_rr (atoms defined at both ends) and 1M random off-locus pairs.
    both = np.flatnonzero(np.asarray(F0.defined) & np.asarray(F1.defined))
    kd = []
    for c0 in range(0, both.size, 4096):
        b = both[c0:c0 + 4096]
        kd.append(tv64(torch.tensor(np.asarray(F0.profiles[b]), device=dev),
                       torch.tensor(np.asarray(F1.profiles[b]), device=dev)).cpu().numpy())
    k_same = np.concatenate(kd)
    rng = np.random.default_rng(27)
    ra = rng.choice(si, size=N_OFF)
    rb = rng.choice(ti, size=N_OFF)
    ok = ra != rb
    while not ok.all():
        rb[~ok] = rng.choice(ti, size=int((~ok).sum()))
        ok = ra != rb
    ko = []
    for c0 in range(0, N_OFF, 8192):
        ko.append(tv64(torch.tensor(np.asarray(F0.profiles[ra[c0:c0 + 8192]]), device=dev),
                       torch.tensor(np.asarray(F1.profiles[rb[c0:c0 + 8192]]), device=dev)).cpu().numpy())
    k_off = np.concatenate(ko)
    del Y64
    torch.cuda.empty_cache()
    w_same = 0.5 * (M0[both] + M1[both])
    w_off = 0.5 * (M0[ra] + M1[rb])
    panel_c = {
        "n_same": int(both.size), "same_median": float(np.median(k_same)),
        "same_wmedian": weighted_median(k_same, w_same), "same_frac_lt_kappa": float((k_same < KAPPA).mean()),
        "same_wfrac_lt_kappa": float(w_same[k_same < KAPPA].sum() / w_same.sum()),
        "off_median": float(np.median(k_off)), "off_wmedian": weighted_median(k_off, w_off),
        "off_frac_lt_kappa": float((k_off < KAPPA).mean()),
        "same_quantiles": np.quantile(k_same, [.1, .25, .5, .75, .9]).tolist(),
        "off_quantiles": np.quantile(k_off, [.1, .25, .5, .75, .9]).tolist(),
    }
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "edges.npz", rows=rows, cols=cols, costs=costs, M0=M0, M1=M1, n=M0.size, m=m)
    np.savez_compressed(out / "same_locus.npz", both=both, k_same=k_same, k_off=k_off, ra=ra, rb=rb)
    (out / "edges.json").write_text(json.dumps({"src": src, "tgt": tgt, "n_edges": int(rows.size), "kappa": KAPPA,
                                                "bank_src": str(bank_path(src)), "bank_tgt": str(bank_path(tgt)),
                                                "panel_c": panel_c, "seconds": time.time() - t0}, indent=1))
    print(json.dumps({"pair": f"{src}->{tgt}", "edges": int(rows.size), "s": round(time.time() - t0),
                      "same_med": panel_c["same_median"], "off_med": panel_c["off_median"]}), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    dev = torch.device(a.device)
    for p in a.pairs.split(","):
        s, t = p.split(":")
        pair(s, t, dev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
