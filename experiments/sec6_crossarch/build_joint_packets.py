#!/usr/bin/env python3
# ruff: noqa: E402, E501
"""Joint-capacity test, fit side, step 1: pool, N_r, NN_r / nn1, global greedy allocation, competition + uncompeted packets.

No held-out access. Writes results/sec6_crossarch/joint_capacity/work/fit_<tag>.npz and work/packets.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.sec6_crossarch.load_joint_capacity_inputs import (DIRS, KAPPA, N_PACKETS, POOL, ROOT, SEED, SIZE, TAG, WORK,
                                                                   byte_rank, canonical, coupling, factors, fsum, npz_bytes,
                                                                   sides, write_once, COUPLING)
from functional_correspondence.experiments.image_audits import minimum_flow_prefix

torch.backends.cuda.matmul.allow_tf32 = False
DEV = torch.device("cuda")


def main() -> int:
    t0 = time.time()
    F = factors()
    out = {"schema": "x19-fit-packets/v1", "directions": {}}
    for direction in DIRS:
        td = time.time()
        tag = TAG[direction]
        ss, ts = sides(direction)
        S, T = F[ss], F[ts]
        rows, cols, vals, shape = coupling(direction)
        assert shape == (len(S["ids"]), len(T["ids"]))
        B = np.bincount(rows, weights=vals, minlength=shape[0])
        M0, M1 = S["mass"], T["mass"]
        assert np.all(B <= M0 + 1e-12)
        srank, trank = byte_rank(S["ids"]), byte_rank(T["ids"])
        ranked = sorted(np.flatnonzero((B > 0) & S["defined"]).tolist(), key=lambda r: (-B[r], S["ids"][r].encode()))
        pool = np.asarray(ranked[:POOL], np.int64)
        # N_r: 95%-flow functional support size (fixed rule on the row's positive entries)
        order = np.argsort(rows, kind="stable")
        rs, cs_, vs = rows[order], cols[order], vals[order]
        starts = np.searchsorted(rs, pool), np.searchsorted(rs, pool, side="right")
        Nr, fsup = [], []
        for r, a, b in zip(pool, *starts):
            cc = cs_[a:b]
            pre = minimum_flow_prefix(tuple(T["ids"][c] for c in cc), vs[a:b], coverage=0.95)
            Nr.append(len(pre))
            fsup.append(pre)
        Nr = np.asarray(Nr, np.int64)
        # eligible targets
        elig = np.flatnonzero(T["defined"] & (M1 > 0))
        Rt = torch.as_tensor(T["roles"][elig], device=DEV)
        Rt32 = Rt.float()
        # NN_r and nn1 for pool sources (float64 exact)
        nmax = int(Nr.max())
        extra = 32
        nn_idx, nn_tv, nn1 = [], [], []
        for c0 in range(0, POOL, 64):
            blk = pool[c0:c0 + 64]
            D = 0.5 * torch.cdist(torch.as_tensor(S["roles"][blk], device=DEV), Rt, p=1)
            k = min(nmax + extra, D.shape[1])
            v, i = torch.topk(D, k, dim=1, largest=False)
            v, i = v.cpu().numpy(), i.cpu().numpy()
            for j, r in enumerate(blk):
                n = int(Nr[c0 + j])
                cand = sorted(range(k), key=lambda q: (v[j, q], trank[elig[i[j, q]]]))
                assert v[j, cand[n - 1]] < v[j, cand[-1]] or k == D.shape[1], "NN tie boundary beyond topk window"
                nn_idx.append(elig[i[j, [cand[q] for q in range(n)]]])
                nn_tv.append(v[j, [cand[q] for q in range(n)]])
                nn1.append(int(elig[i[j, cand[0]]]))
        # global greedy: all defined source x eligible target pairs with K < kappa
        sdef = np.flatnonzero(S["defined"])
        er, ec = [], []
        for c0 in range(0, sdef.size, 1024):
            blk = sdef[c0:c0 + 1024]
            D = 0.5 * torch.cdist(torch.as_tensor(S["roles"][blk], device=DEV).float(), Rt32, p=1)
            a, b = torch.nonzero(D < KAPPA + 1e-4, as_tuple=True)
            er.append(blk[a.cpu().numpy()])
            ec.append(elig[b.cpu().numpy()])
        er, ec = np.concatenate(er), np.concatenate(ec)
        K64 = np.empty(er.size)
        Rs64 = torch.as_tensor(S["roles"], device=DEV)
        Rt64 = torch.as_tensor(T["roles"], device=DEV)
        for c0 in range(0, er.size, 1 << 20):
            a = torch.as_tensor(er[c0:c0 + (1 << 20)], device=DEV)
            b = torch.as_tensor(ec[c0:c0 + (1 << 20)], device=DEV)
            K64[c0:c0 + (1 << 20)] = (0.5 * (Rs64[a] - Rt64[b]).abs().sum(1)).cpu().numpy()
        keep = K64 < KAPPA
        er, ec, K64 = er[keep], ec[keep], K64[keep]
        # sanity: coupling support edges all have K < kappa?
        cK = (0.5 * (Rs64[torch.as_tensor(rows, device=DEV)] - Rt64[torch.as_tensor(cols, device=DEV)]).abs().sum(1)).cpu().numpy()
        go = np.lexsort((trank[ec], srank[er], K64))
        res0, res1 = M0.copy(), M1.copy()
        gr, gc, gv = [], [], []
        for e in go.tolist():
            r, s = er[e], ec[e]
            a, b = res0[r], res1[s]
            if a <= 0.0 or b <= 0.0:
                continue
            f = a if a < b else b
            res0[r] = a - f
            res1[s] = b - f
            if f > 0.0:
                gr.append(r); gc.append(s); gv.append(f)
        gr, gc, gv = np.asarray(gr, np.int64), np.asarray(gc, np.int64), np.asarray(gv)
        # competition packets (NN overlap by shared target mass)
        inv: dict[int, list[int]] = {}
        for pi, idx in enumerate(nn_idx):
            for s in idx.tolist():
                inv.setdefault(s, []).append(pi)
        assigned = np.zeros(POOL, bool)
        comp = []
        for p in range(N_PACKETS):
            score = np.zeros(POOL)
            claimed: set[int] = set()
            seed = next(i for i in range(POOL) if not assigned[i])  # pool is sorted by (-B, id bytes)
            members = []

            def add(i):
                assigned[i] = True
                members.append(i)
                for s in nn_idx[i].tolist():
                    if s not in claimed:
                        claimed.add(s)
                        for q in inv[s]:
                            score[q] += M1[s]
            add(seed)
            while len(members) < SIZE:
                cand = np.flatnonzero(~assigned)
                best = cand[np.lexsort((srank[pool[cand]], -B[pool[cand]], -score[cand]))[0]]
                add(int(best))
            comp.append(sorted(members))
        rng = np.random.default_rng(SEED)
        perm = rng.permutation(POOL)[: SIZE * N_PACKETS]
        unc = [sorted(perm[i * SIZE:(i + 1) * SIZE].tolist()) for i in range(N_PACKETS)]
        flat_nn = np.concatenate(nn_idx)
        offs = np.concatenate([[0], np.cumsum(Nr)])
        payload = {"pool": pool, "B_pool": B[pool], "N_r": Nr, "nn_offsets": offs, "nn_targets": flat_nn, "nn_tv": np.concatenate(nn_tv),
                   "nn1": np.asarray(nn1, np.int64), "greedy_rows": gr, "greedy_cols": gc, "greedy_vals": gv,
                   "comp_packets": np.asarray(comp, np.int64), "unc_packets": np.asarray(unc, np.int64)}
        fb = npz_bytes(payload)
        fpath = WORK / f"fit_{tag}.npz"
        write_once(fpath, fb)

        def overlap_stats(pk):
            st = []
            for P in pk:
                cnt: dict[int, int] = {}
                for i in P:
                    for s in nn_idx[i].tolist():
                        cnt[s] = cnt.get(s, 0) + 1
                st.append(sum(v > 1 for v in cnt.values()) / len(cnt))
            return float(np.mean(st))
        out["directions"][direction] = {
            "coupling": {"path": str(COUPLING[direction].relative_to(ROOT))},
            "fit": {"path": str(fpath.relative_to(ROOT))},
            "pool_B_min": float(B[pool].min()), "pool_B_max": float(B[pool].max()), "pool_share_of_T": fsum(B[pool]) / fsum(vals),
            "N_r_median": float(np.median(Nr)), "N_r_max": nmax,
            "coupling_edges_K_max": float(cK.max()), "coupling_edges_K_ge_kappa_mass": fsum(vals[cK >= KAPPA]),
            "greedy": {"edges_K_lt_kappa": int(er.size), "total": fsum(gv), "coupling_total": fsum(vals)},
            "packets": {"competition_mean_frac_targets_multiclaimed": overlap_stats(comp), "uncompeted_mean_frac_targets_multiclaimed": overlap_stats(unc),
                        "competition_B_total": [fsum(B[pool[P]]) for P in comp], "uncompeted_B_total": [fsum(B[pool[P]]) for P in unc]},
            "seconds": time.time() - td}
        print(json.dumps({direction: {k: v for k, v in out["directions"][direction].items() if k != "packets"}}), flush=True)
        print(direction, "multiclaimed frac comp/unc", out["directions"][direction]["packets"]["competition_mean_frac_targets_multiclaimed"],
              out["directions"][direction]["packets"]["uncompeted_mean_frac_targets_multiclaimed"], flush=True)
    out["runtime_s"] = time.time() - t0
    write_once(WORK / "packets.json", canonical(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
