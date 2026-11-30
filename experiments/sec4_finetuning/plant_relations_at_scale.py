#!/usr/bin/env python3
"""Planted-at-scale test, step 1 (GPU): hard planted target. Appear variant A (Base) or
B (nearest non-identical SFT neighbour decoy). Per-unit noise is exactly matched to the real same-locus K_diag.
Enumerates all pairs with float64 K < .80. Usage: plant_relations_at_scale.py A_gauss B_gauss B_bootgauss B_donor"""

from __future__ import annotations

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
from experiments.sec4_finetuning.load_planted_inputs import load_endpoints, load_v3_cell  # noqa: E402

OUT = ROOT / "results/sec4_finetuning/planted_at_scale"
KFULL, KTRUNC, TOPK = 0.65, 0.70, 32
SEED_Z = {"gauss": 20260931, "bootgauss": 20260932, "donor": 20260933}
DEV = torch.device("cuda:0")
TAG = "OLMo_instruction_activation"
SEED_CONS, SEED_BOOT, SEED_GAUSS, SEED_CAL = 20260925, 20260928, 20260929, 20260930
DEL_FRAC, SPLIT_FRAC, APPEAR_FRAC = 0.05, 0.10, 0.05


def roles(E):
    tot = np.abs(E).sum(1)
    return E / tot[:, None], tot


def construct(Esft, Ebase, block_sft, block_base):
    N = Esft.shape[0]
    rng = np.random.default_rng(SEED_CONS)
    nd, ns, na = round(DEL_FRAC * N), round(SPLIT_FRAC * N), round(APPEAR_FRAC * N)
    perm = rng.permutation(N)
    deleted = np.zeros(N, bool); deleted[perm[:nd]] = True
    split = np.zeros(N, bool); split[perm[nd:nd + ns]] = True
    alpha = np.full(N, np.nan); alpha[split] = rng.uniform(0.2, 0.8, ns)
    appear_src = np.sort(rng.choice(N, na, replace=False))  # Base unit indices
    keep = np.flatnonzero(~deleted)
    # target unit table: origin (source idx or -1), frac, kind(0 keep,1 split-a,2 split-b,3 appear), base idx, block
    o = [keep, np.flatnonzero(split), np.full(na, -1)]
    fr = [np.where(split[keep], alpha[keep], 1.0), 1.0 - alpha[split], np.ones(na)]
    kd = [np.where(split[keep], 1, 0), np.full(ns, 2), np.full(na, 3)]
    bi = [np.full(keep.size, -1), np.full(ns, -1), appear_src]
    bl = [block_sft[keep], block_sft[split], block_base[appear_src]]
    origin, frac, kind, bidx, block = (np.concatenate(x) for x in (o, fr, kd, bi, bl))
    key = rng.random(origin.size)
    order = np.lexsort((key, block))  # seeded permutation within each (layer, class) block
    origin, frac, kind, bidx, block = origin[order], frac[order], kind[order], bidx[order], block[order]
    E = np.empty((origin.size, Esft.shape[1]), np.float64)
    s = origin >= 0
    E[s] = Esft[origin[s]] * frac[s, None]
    E[~s] = Ebase[bidx[~s]]
    return dict(deleted=deleted, split=split, alpha=alpha, origin=origin, frac=frac, kind=kind, bidx=bidx, block=block), E


def k_diag(A, B):
    out = np.empty(A.shape[0])
    for i in range(0, A.shape[0], 16384):
        out[i:i + 16384] = tv64(torch.tensor(A[i:i + 16384], device=DEV), torch.tensor(B[i:i + 16384], device=DEV)).cpu().numpy()
    return out


def nearest_neighbour(P, idx):
    X32 = torch.tensor(np.asarray(P, np.float32), device=DEV)
    X64 = torch.tensor(np.asarray(P), device=DEV)
    nn, knn = np.empty(idx.size, np.int64), np.empty(idx.size)
    for c0 in range(0, idx.size, 256):
        q = torch.as_tensor(idx[c0:c0 + 256], device=DEV)
        d = torch.cdist(X32[q], X32, p=1.0).mul_(0.5)
        d[torch.arange(q.numel(), device=DEV), q] = float("inf")
        top = torch.topk(d, 8, largest=False).indices
        k = tv64(X64[q].repeat_interleave(8, 0), X64[top.reshape(-1)]).reshape(-1, 8)
        a = k.argmin(1)
        nn[c0:c0 + 256] = top[torch.arange(q.numel(), device=DEV), a].cpu().numpy()
        knn[c0:c0 + 256] = k[torch.arange(q.numel(), device=DEV), a].cpu().numpy()
    del X32, X64
    return nn, knn


def calibrate(E, tau, noise, Ebase_donor=None, donor=None):
    """Per-unit bisection: TV(role(E_t), role(base_t + s_t m_t dir_t)) = tau_t. Returns noisy vectors and achieved TV."""
    rng = np.random.default_rng(SEED_Z[noise])
    c = None
    if noise == "bootgauss":
        c = np.random.default_rng(SEED_BOOT).multinomial(E.shape[1], np.full(E.shape[1], 1.0 / E.shape[1])).astype(np.float64)
        ct = torch.tensor(c, device=DEV)
    En = np.empty_like(E); ach = np.empty(E.shape[0]); s_out = np.empty(E.shape[0])
    for i in range(0, E.shape[0], 8192):
        e = torch.tensor(E[i:i + 8192], device=DEV)
        n = e.shape[0]
        r0 = e / e.abs().sum(1, keepdim=True)
        base = e * ct if c is not None else e
        m = base.abs().sum(1, keepdim=True) / e.shape[1]
        if noise == "donor":
            dd = torch.tensor(Ebase_donor[donor[i:i + 8192]], device=DEV)
            dirn = dd / dd.abs().mean(1, keepdim=True)
        else:
            dirn = torch.tensor(rng.standard_normal((n, e.shape[1])), device=DEV)
        t = torch.tensor(tau[i:i + 8192], device=DEV)

        def tv(s):
            x = base + s[:, None] * m * dirn
            return 0.5 * (r0 - x / x.abs().sum(1, keepdim=True)).abs().sum(1)
        lo = torch.zeros(n, dtype=torch.float64, device=DEV); hi = torch.full_like(lo, 64.0)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            below = tv(mid) < t
            lo = torch.where(below, mid, lo); hi = torch.where(below, hi, mid)
        s = 0.5 * (lo + hi)
        if c is not None:
            s = torch.where(tv(torch.zeros_like(s)) >= t, torch.zeros_like(s), s)
        x = base + s[:, None] * m * dirn
        En[i:i + 8192] = x.cpu().numpy(); ach[i:i + 8192] = tv(s).cpu().numpy(); s_out[i:i + 8192] = s.cpu().numpy()
    return En, ach, s_out


def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    runs = sys.argv[1:] or ["A_gauss", "B_gauss"]
    _doc, scores, _ = load_v3_cell(TAG)
    _cell, ((bids, Mb, Fb), (sids, M0, F0)), banks = load_endpoints(TAG)
    assert list(bids) == list(sids)
    layer = np.asarray(scores["atom_layer"]).astype(np.int64)
    cls = (np.asarray(scores["atom_class"]) == "attention_head").astype(np.int64)
    block = layer * 2 + cls
    P0, Pb = np.asarray(F0.profiles), np.asarray(Fb.profiles)
    Esft = P0 * np.asarray(F0.totals)[:, None]
    Ebase = Pb * np.asarray(Fb.totals)[:, None]
    kd = k_diag(Pb, P0)
    ref = {f"q{q:02d}": float(np.percentile(kd, q)) for q in (1, 10, 25, 50, 75, 90, 99)}
    print(json.dumps({"K_diag_quantiles": ref, "t": round(time.time() - t0)}), flush=True)
    truthA, EA = construct(Esft, Ebase, block, block)
    app = truthA["kind"] == 3
    j = truthA["bidx"][app]
    nn, knn = nearest_neighbour(P0, j) if any(r.startswith("B") for r in runs) else (None, None)
    for run in runs:
        if (OUT / f"{run}.npz").exists():
            continue
        variant, noise = run.split("_")
        t1 = time.time()
        E = EA.copy(); truth = dict(truthA)
        locus = np.where(truth["origin"] >= 0, truth["origin"], truth["bidx"])
        if variant == "B":
            E[app] = Esft[nn]
            locus = locus.copy(); locus[app] = nn
        tau = kd[locus]
        donor = None
        if noise == "donor":
            rng = np.random.default_rng(SEED_Z["donor"])
            donor = rng.integers(0, len(sids) - 1, E.shape[0]); donor = donor + (donor >= locus)  # w != u
        En, ach, s = calibrate(E, tau, noise, Ebase - Esft if noise == "donor" else None, donor)
        R1, tot1 = roles(En)
        M1 = tot1 / tot1.sum()
        del En
        Y32 = torch.tensor(R1.astype(np.float32), device=DEV)
        if os.environ.get("X18B_PROBE"):
            src = np.sort(np.random.default_rng(1).choice(len(sids), 512, replace=False))
            d = torch.cdist(torch.tensor(P0[src], dtype=torch.float32, device=DEV), Y32, p=1.0).mul_(0.5)
            dn = d.cpu().numpy(); del d
            org = truth["origin"]
            img = {o: [] for o in src}
            for t in np.flatnonzero(np.isin(org, src)):
                img[org[t]].append(t)
            tk, nt2, nt5 = [], [], []
            for a, o in enumerate(src):
                if not img[o]:
                    continue
                kt = dn[a, img[o]].min(); oth = np.delete(dn[a], img[o])
                tk.append(kt); nt2.append((oth <= kt + .02).sum()); nt5.append((oth <= kt + .05).sum())
            srt = np.sort(dn, 1)
            print(json.dumps({"probe": run, "edges_per_source_lt": {str(k): float((dn < k).sum(1).mean()) for k in (.6, .65, .7, .75, .8)},
                              "true_K_q": [float(np.percentile(tk, q)) for q in (10, 50, 90)],
                              "frac_true_neartie_02": float(np.mean(np.array(nt2) >= 1)), "frac_true_neartie_05": float(np.mean(np.array(nt5) >= 1)),
                              "x22_second_within_02": float(np.mean(srt[:, 1] - srt[:, 0] <= .02)),
                              "achieved_tv_q50": float(np.median(ach))}), flush=True)
            continue
        Y64 = torch.tensor(R1, device=DEV)
        X32 = torch.tensor(np.asarray(P0, np.float32), device=DEV)
        n = X32.shape[0]
        org = truth["origin"]
        img = np.full((n, 2), -1, np.int64)
        tt = np.flatnonzero(org >= 0)
        first = np.ones(tt.size, bool)
        o_sorted = np.argsort(org[tt], kind="stable")
        so = org[tt][o_sorted]
        dup = np.r_[False, so[1:] == so[:-1]]
        img[so[~dup], 0] = tt[o_sorted][~dup]
        img[so[dup], 1] = tt[o_sorted][dup]
        imgT = torch.tensor(img, device=DEV)
        R, C, K, Rt, Ct, Kt, NT, GAP = [], [], [], [], [], [], [], []

        def refine(rr, cc, X64, lim):
            k64 = torch.cat([tv64(X64[rr[i:i + 32768]], Y64[cc[i:i + 32768]]) for i in range(0, rr.numel(), 32768)]) \
                if rr.numel() else torch.zeros(0, dtype=torch.float64, device=DEV)
            keep = k64 < lim
            return rr[keep], cc[keep], k64[keep]
        for c0 in range(0, n, 256):
            X64 = torch.tensor(P0[c0:c0 + 256], device=DEV)
            d = torch.cdist(X32[c0:c0 + 256], Y32, p=1.0).mul_(0.5)
            nb = d.shape[0]
            r, c = torch.nonzero(d < KFULL + 1e-4, as_tuple=True)
            r, c, k = refine(r, c, X64, KFULL)
            R.append((c0 + r).cpu().numpy().astype(np.int32)); C.append(c.cpu().numpy().astype(np.int32)); K.append(k.cpu().numpy())
            v, ix = torch.topk(d, TOPK, largest=False)
            ok = v < KTRUNC + 1e-4
            r = torch.arange(nb, device=DEV)[:, None].expand(-1, TOPK)[ok]; c = ix[ok]
            r, c, k = refine(r, c, X64, KTRUNC)
            Rt.append((c0 + r).cpu().numpy().astype(np.int32)); Ct.append(c.cpu().numpy().astype(np.int32)); Kt.append(k.cpu().numpy())
            GAP.append((v[:, 1] - v[:, 0]).cpu().numpy())
            im = imgT[c0:c0 + nb]
            dt = torch.where(im >= 0, d.gather(1, im.clamp(min=0)), torch.full(im.shape, float("inf"), device=DEV))
            for j in range(2):
                valid = (im[:, j] >= 0) & (dt[:, j] <= 0.75)
                if not bool(valid.any()):
                    continue
                cnt = []
                for delta in (0.02, 0.05):
                    thr = dt[:, j] + delta
                    tot = (d <= thr[:, None]).sum(1)
                    selfimg = (dt <= thr[:, None]).sum(1)
                    cnt.append(tot - selfimg)
                vv = torch.nonzero(valid).squeeze(1)
                NT.append(np.stack([(c0 + vv).cpu().numpy(), im[vv, j].cpu().numpy(), dt[vv, j].double().cpu().numpy(),
                                    cnt[0][vv].cpu().numpy(), cnt[1][vv].cpu().numpy()], 1))
            del d
            if (c0 // 256) % 200 == 0:
                print(f"[x18b {run}] {c0}/{n} full={sum(x.size for x in R)} trunc={sum(x.size for x in Rt)} t={time.time() - t1:.0f}s", flush=True)
        rows, cols, costs = (np.concatenate(x) for x in (R, C, K))
        rows_t, cols_t, costs_t = (np.concatenate(x) for x in (Rt, Ct, Kt))
        neartie = np.concatenate(NT); gap = np.concatenate(GAP)
        del Y32, Y64, X32
        torch.cuda.empty_cache()
        extra = dict(nn=nn, knn=knn) if variant == "B" else {}
        np.savez(OUT / f"{run}.npz", rows=rows, cols=cols, costs=costs, M0=M0, M1=M1, n=n, m=R1.shape[0], rows_t=rows_t, cols_t=cols_t, costs_t=costs_t,
                 neartie=neartie, gap12=gap, tau=tau, tv_achieved=ach, s=s, **truth, **extra)
        mk = ~app
        info = {"run": run, "n_edges_full_lt_.65": int(rows.size), "n_edges_trunc32_lt_.70": int(rows_t.size), "seconds": time.time() - t1, "n_target": int(R1.shape[0]),
                "K_diag_reference_quantiles": ref,
                "achieved_tv_quantiles_nonappear": {f"q{q:02d}": float(np.percentile(ach[mk], q)) for q in (1, 10, 25, 50, 75, 90, 99)},
                "max_abs_calibration_error": float(np.abs(ach - tau).max()),
                "n_units_tau_below_bootstrap_floor": int(((s == 0) & (ach > tau + 1e-6)).sum()),
                "s_quantiles": {f"q{q:02d}": float(np.percentile(s, q)) for q in (10, 50, 90)},
                "effects_banks": banks}
        if variant == "B":
            info["nn_K_quantiles"] = {f"q{q:02d}": float(np.percentile(knn, q)) for q in (10, 50, 90)}
        (OUT / f"{run}.json").write_text(json.dumps(info, indent=1))
        print(json.dumps({k: v for k, v in info.items() if k != "effects_banks"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
