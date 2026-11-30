#!/usr/bin/env python3
"""Nearest-target scan for one WeightDiff cell of 16-slice weight groups (contiguous_k16, signed); descriptive.

For every defined Base source r: s*(r) = argmin over ALL defined SFT targets of K_rs (TV of the sign-split
D_func roles), found by a chunked fp32 torch.cdist(p=1) Cartesian scan, then re-evaluated in canonical float64
(0.5 * adjacent_tree_sum over positive-then-negative coordinates, the order the couplings use) over the fp32 top-16,
ties by target index (Coarse16 atoms carry no ID strings; index order = bank order).
Roles and amounts are rebuilt with coarse16_signed_factors_and_mass exactly as the coupling runner does.
Writes results/sec3_planted/nearest_targets/<cell>/scan.npz(+.json) once.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT,):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from experiments.sec3_planted.load_activation_cells import canonical, write_once  # noqa: E402
from experiments.sec3_planted.scan_nearest_targets_activation import tv64  # noqa: E402

OUT = ROOT / "results/sec3_planted"
WORK = OUT / "nearest_targets"
PAIR = {"OLMo": "E4_OLMO_7B_BASE_TO_SFT", "Tulu": "E4_TULU_8B_BASE_TO_SFT"}
REFINE_TOP = 16
KSTAR = {"OLMo_general_weight": 0.5, "OLMo_instruction_weight": 0.6, "Tulu_general_weight": 0.4, "Tulu_instruction_weight": 0.6}


def main() -> int:
    from functional_correspondence.geometry.l1_tv.coarse16_certified_runner import coarse16_signed_factors_and_mass

    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True, choices=sorted(KSTAR))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--chunk", type=int, default=512)
    a = ap.parse_args()
    t0 = time.time()
    out = WORK / a.cell / "scan.npz"
    if out.exists():
        raise SystemExit(f"exists {out}")
    lineage, lens, _ = a.cell.split("_")
    cell_id = f"{PAIR[lineage]}__{lens}"
    kstar = KSTAR[a.cell]
    bank_dir = ROOT / "results/method/weight_groups/effect_banks" / cell_id
    sides = []
    for side in ("base", "sft"):
        bp = bank_dir / side / "weight_effects_atom_by_item_coarse16_contiguous_f32.npy"
        vals = np.load(bp, mmap_mode="r", allow_pickle=False)
        fac, mass = coarse16_signed_factors_and_mass(vals.T)
        sides.append((bp, fac, np.asarray(mass, np.float64)))
    (bp0, F0, M0), (bp1, F1, M1) = sides
    t_load = time.time() - t0
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(a.device)
    si, ti = np.flatnonzero(F0.defined), np.flatnonzero(F1.defined)
    Y32 = torch.tensor(np.asarray(F1.profiles[ti], np.float32), device=dev)
    Y64 = torch.tensor(np.asarray(F1.profiles[ti], np.float64), device=dev)
    tr = torch.tensor(ti, device=dev)
    ns = F0.profiles.shape[0]
    sstar = np.full(ns, -1, np.int64)
    kmin = np.full(ns, np.nan)
    k2 = np.full(ns, np.nan)          # second-smallest float64 K among the refined top-16 (tie diagnostic)
    kmin32 = np.full(ns, np.nan, np.float32)
    for c0 in range(0, si.size, a.chunk):
        rows = si[c0:c0 + a.chunk]
        X64 = torch.tensor(np.asarray(F0.profiles[rows], np.float64), device=dev)
        d = torch.cdist(X64.float(), Y32, p=1.0).mul_(0.5)
        v, j = torch.topk(d, REFINE_TOP, dim=1, largest=False, sorted=True)
        del d
        k64 = tv64(X64[:, None, :].expand(-1, REFINE_TOP, -1), Y64[j])
        srt = torch.sort(k64, dim=1).values
        m = srt[:, :1]
        pick = torch.where(k64 == m, tr[j], torch.iinfo(torch.int64).max).argmin(dim=1)
        sstar[rows] = ti[j.gather(1, pick[:, None])[:, 0].cpu().numpy()]
        kmin[rows] = m[:, 0].cpu().numpy()
        k2[rows] = srt[:, 1].cpu().numpy()
        kmin32[rows] = v[:, 0].cpu().numpy()
    t_scan = time.time() - t0 - t_load
    rng = np.random.default_rng(0)
    spot = []
    for r in rng.choice(si, 6, replace=False).tolist():
        kr = F0.exact_costs(F1, np.full(ti.size, r), ti)
        mm = kr.min()
        best = int(ti[kr == mm].min())
        spot.append({"source": int(r), "kmin_cpu": float(mm), "kmin_gpu": float(kmin[r]), "argmin_equal": best == int(sstar[r]), "kmin_bitwise_equal": bool(mm == kmin[r])})
    buf = io.BytesIO()
    np.savez(buf, sstar=sstar, kmin=kmin, k2_top16=k2, kmin_fp32=kmin32, M0=M0, M1=M1,
             src_defined=np.asarray(F0.defined), tgt_defined=np.asarray(F1.defined))
    write_once(out, buf.getvalue())
    meta = {"schema": "x4-weight-scan/v1", "cell": a.cell, "cell_id": cell_id, "kappa_star": kstar,
            "banks": {"base": {"path": str(bp0.relative_to(ROOT))}, "sft": {"path": str(bp1.relative_to(ROOT))}},
            "n_sources": int(ns), "n_targets": int(F1.profiles.shape[0]),
            "n_defined_sources": int(si.size), "n_defined_targets": int(ti.size),
            "undefined_source_mass": float(M0[~F0.defined].sum()), "undefined_target_mass": float(M1[~F1.defined].sum()),
            "scan": "full Cartesian over defined roles, torch.cdist p=1 fp32 (x0.5); s* by canonical float64 over fp32 top-16; ties by lower target index",
            "spot_checks": spot, "timing_s": {"load": t_load, "scan": t_scan, "total": time.time() - t0},
            "device": torch.cuda.get_device_name(dev)}
    write_once(out.with_suffix(".json"), canonical(meta))
    print(json.dumps({k: v for k, v in meta.items() if k != "spot_checks"}), flush=True)
    print(json.dumps(spot), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
