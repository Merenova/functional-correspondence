#!/usr/bin/env python3
"""Nearest-target scan (Base->SFT) over all pairs for one ActDiff cell (D_func roles only; no held-out items).

For every defined Base source atom r and every defined SFT target atom s, K_rs = TV of the sign-split D_func roles
(= 0.5 * ||role_r - role_s||_1). The full Cartesian scan runs on GPU in float32 (torch.cdist p=1); per source it keeps
 - the TOPC=256 lowest-cost targets (fp32 order; candidate edge set for Greedy and NN-k),
 - the number of targets with fp32 K < kappa (edge-set size, decides global vs 256-candidate Greedy),
 - s*(r): the argmin over ALL targets, re-evaluated in canonical float64 (0.5*adjacent_tree_sum over the
   positive-then-negative sign-split coordinates, the order the couplings use) over the fp32 top-16, ties by target
   atom-ID bytes.
Writes results/sec3_planted/nearest_targets/<cell>/scan.npz (+ .json) once.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.sec3_planted.load_activation_cells import REFINE_TOP, SCAN_TOPK, TOPC, WORK, byte_rank, canonical, load_coupling, load_endpoints, write_once

from functional_correspondence.correspondence.pinned_coupling import certificate_path  # noqa: E402


def tree_sum_torch(x: torch.Tensor) -> torch.Tensor:
    cur = x
    while cur.shape[-1] > 1:
        p = cur.shape[-1] // 2
        red = cur[..., : 2 * p: 2] + cur[..., 1: 2 * p: 2]
        if cur.shape[-1] % 2:
            red = torch.cat((red, cur[..., -1:]), dim=-1)
        cur = red
    return cur[..., 0]


def tv64(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Canonical signed TV for aligned float64 rows (same coordinate order as CompactL1TVFactors.exact_costs)."""
    d = torch.cat(((a.clamp(min=0) - b.clamp(min=0)).abs(), ((-a).clamp(min=0) - (-b).clamp(min=0)).abs()), dim=-1)
    return (0.5 * tree_sum_torch(d)).clamp(0.0, 1.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--chunk", type=int, default=256)
    a = ap.parse_args()
    t0 = time.time()
    out = WORK / a.cell / "scan.npz"
    if out.exists():
        raise SystemExit(f"exists {out}")
    cell, ((sids, M0, F0), (tids, M1, F1)) = load_endpoints(a.cell)
    kappa = float(cell["kappa_star"])
    cpath, prow, pcol, pval, shape = load_coupling(cell)
    record = json.loads(certificate_path(cpath).read_text())
    assert float(record["kappa"]) == kappa and shape == (len(sids), len(tids))
    t_load = time.time() - t0
    dev = torch.device(a.device)
    si, ti = np.flatnonzero(F0.defined), np.flatnonzero(F1.defined)
    trank = byte_rank(tids)
    Y32 = torch.tensor(np.asarray(F1.profiles[ti], np.float32), device=dev)
    Y64 = torch.tensor(np.asarray(F1.profiles[ti], np.float64), device=dev)
    tr = torch.tensor(trank[ti], device=dev)
    ns = len(sids)
    cand = np.full((ns, TOPC), -1, np.int32)
    candK = np.full((ns, TOPC), np.nan, np.float32)
    nlt = np.full(ns, -1, np.int64)
    sstar = np.full(ns, -1, np.int64)
    kmin = np.full(ns, np.nan)
    for c0 in range(0, si.size, a.chunk):
        rows = si[c0:c0 + a.chunk]
        X64 = torch.tensor(np.asarray(F0.profiles[rows], np.float64), device=dev)
        d = torch.cdist(X64.float(), Y32, p=1.0).mul_(0.5)
        nlt[rows] = (d < kappa).sum(1).cpu().numpy()
        v, j = torch.topk(d, SCAN_TOPK, dim=1, largest=False, sorted=True)
        del d
        cand[rows] = ti[j[:, :TOPC].cpu().numpy()].astype(np.int32)
        candK[rows] = v[:, :TOPC].cpu().numpy()
        jr = j[:, :REFINE_TOP]
        k64 = tv64(X64[:, None, :].expand(-1, REFINE_TOP, -1), Y64[jr])
        m = k64.min(dim=1, keepdim=True).values
        pick = torch.where(k64 == m, tr[jr], torch.iinfo(torch.int64).max).argmin(dim=1)
        sstar[rows] = ti[jr.gather(1, pick[:, None])[:, 0].cpu().numpy()]
        kmin[rows] = m[:, 0].cpu().numpy()
        if (c0 // a.chunk) % 200 == 0:
            print(f"[scan {a.cell}] {c0}/{si.size} t={time.time() - t0:.0f}s", flush=True)
    t_scan = time.time() - t0 - t_load
    # spot-check: canonical CPU exact_costs on random sources vs float64 s*/kmin and fp32 candidate ordering
    rng = np.random.default_rng(0)
    chk = rng.choice(si, 4, replace=False)
    spot = []
    for r in chk.tolist():
        kr = F0.exact_costs(F1, np.full(ti.size, r), ti)
        m = kr.min()
        best = min(ti[kr == m].tolist(), key=lambda s: trank[s])
        top = ti[np.argsort(kr, kind="stable")[:TOPC]]
        spot.append({"source": sids[r], "kmin_cpu": float(m), "kmin_gpu": float(kmin[r]), "argmin_equal": int(best) == int(sstar[r]),
                     "top256_overlap_fp32_vs_f64": len(set(top.tolist()) & set(cand[r].tolist())), "n_lt_kappa_cpu": int((kr < kappa).sum()), "n_lt_kappa_fp32": int(nlt[r])})
        spot[-1]["kmin_bitwise_equal"] = bool(m == kmin[r])
    buf = io.BytesIO()
    np.savez(buf, cand=cand, candK=candK, n_lt_kappa=nlt, sstar=sstar, kmin=kmin, M0=M0, M1=M1,
             src_defined=np.asarray(F0.defined), tgt_defined=np.asarray(F1.defined))
    write_once(out, buf.getvalue())
    meta = {"schema": "x1e4-scan/v1", "cell": a.cell, "kappa": kappa, "coupling": {"path": str(cpath)},
            "n_sources": len(sids), "n_targets": len(tids),
            "n_defined_sources": int(si.size), "n_defined_targets": int(ti.size), "total_edges_K_lt_kappa_fp32": int(nlt[si].sum()),
            "scan": "full Cartesian, torch.cdist p=1 fp32 (x0.5); top-256 kept; s* by canonical float64 over fp32 top-16",
            "spot_checks": spot, "timing_s": {"load": t_load, "scan": t_scan, "total": time.time() - t0},
            "device": torch.cuda.get_device_name(dev)}
    write_once(out.with_suffix(".json"), canonical(meta))
    print(json.dumps({k: v for k, v in meta.items() if k != "spot_checks"}), flush=True)
    print(json.dumps(spot), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
