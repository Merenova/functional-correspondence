#!/usr/bin/env python3
# ruff: noqa: E402, E501
"""Joint-capacity test, fit side, step 2: per-source linear-CKA top-N_r targets for every packet source (D_func axis,
features of run_cka_comparison_top5.py).

CKA(x, y) = ||Xc^T Yc||_F^2 / (||Xc^T Xc||_F ||Yc^T Yc||_F), X = [n items, T tokens] of one MLP hidden channel (fc2
pre-hook), item-centred.  Exact identity used for speed: Xc is replaced by Xc~ = V sqrt(L) (eigh of Xc Xc^T) when
T > n, which preserves Xc Xc^T and hence every term.  fp32 matmuls (TF32 off), fp64 accumulation; no fp64 recheck
(unlike run_cka_comparison_top5.py).  Writes work/cka_<tag>.npz.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.sec6_crossarch.load_joint_capacity_inputs import DIRS, ROOT, TAG, WORK, byte_rank, factors, npz_bytes, sides, write_once
from experiments.sec6_crossarch.run_cka_comparison_initial import ITEM_BATCH, _as_ntc, _Capture, _gram_fro, _site_groups

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
ELEMS = 1.2e9


def main() -> int:
    import timm

    from functional_correspondence.experiments.image_models import D1A_ENDPOINTS, _d1a_v2_image_tensor, _d1a_v2_manifest, _load_d1a_endpoint
    from experiments.sec6_crossarch.run_cka_comparison_initial import d_func_axis

    ap = argparse.ArgumentParser()
    ap.add_argument("--directions", default=",".join(DIRS))
    a = ap.parse_args()
    dev = torch.device("cuda")
    item_ids = d_func_axis()
    n = len(item_ids)
    _m, image_root, _c = _d1a_v2_manifest(ROOT)
    images = {s: _d1a_v2_image_tensor(image_root, item_ids, s) for s in ("base", "derivative")}
    models = {s: _load_d1a_endpoint(timm, D1A_ENDPOINTS[s]).to(dtype=torch.float32, device=dev).eval() for s in ("base", "derivative")}
    F = factors()

    def capture(side, site):
        out = None
        with torch.no_grad(), _Capture(models[side], (site,)) as cap:
            for st in range(0, n, ITEM_BATCH):
                models[side](images[side][st:st + ITEM_BATCH].to(dev))
                b = _as_ntc(cap[site]).detach().float()
                if out is None:
                    out = torch.empty((n, *b.shape[1:]), dtype=torch.float32, device=dev)
                out[st:st + b.shape[0]] = b
                cap.clear()
        return out

    for direction in a.directions.split(","):
        t0 = time.time()
        tag = TAG[direction]
        ss, ts = sides(direction)
        z = np.load(WORK / f"fit_{tag}.npz", allow_pickle=False)
        pool, Nr = z["pool"], z["N_r"]
        members = sorted(set(z["comp_packets"].ravel().tolist()) | set(z["unc_packets"].ravel().tolist()))  # pool positions
        src = pool[members]
        sids, tids = F[ss]["ids"], F[ts]["ids"]
        # ---- source features
        feats = [None] * len(src)
        xnorm = np.zeros(len(src))
        zero_src = np.zeros(len(src), bool)
        for site, entries in sorted(_site_groups([sids[r] for r in src]).items()):
            Y = capture(ss, site)
            for j, ch in entries:
                x = Y[:, :, ch].double()
                if bool((x.amax(0) == x.amin(0)).all()):
                    zero_src[j] = True
                xc = x - x.mean(0, keepdim=True)
                if xc.shape[1] > n:
                    lam, V = torch.linalg.eigh(xc @ xc.T)
                    keep = lam > lam.max() * 1e-12
                    xt = V[:, keep] * lam[keep].sqrt()
                else:
                    xt = xc
                xnorm[j] = float(torch.linalg.norm(xt.T @ xt))
                feats[j] = xt.float()
            del Y
            torch.cuda.empty_cache()
        widths = np.asarray([f.shape[1] for f in feats])
        Xall = torch.cat(feats, 1).contiguous()
        seg = torch.as_tensor(np.repeat(np.arange(len(src)), widths), device=dev)
        del feats
        R = Xall.shape[1]
        print(f"[x19 cka] {tag} sources={len(src)} R={R} zero_var_src={int(zero_src.sum())} {time.time() - t0:.0f}s", flush=True)
        # ---- target sweep
        screen = np.full((len(src), len(tids)), np.nan, np.float64)
        const_t = np.zeros(len(tids), bool)
        for gi, (site, entries) in enumerate(sorted(_site_groups(tids).items())):
            tsite = time.time()
            Y = capture(ts, site)
            chans = torch.as_tensor([ch for _, ch in entries], device=dev)
            aidx = np.asarray([i for i, _ in entries])
            Y = Y.index_select(2, chans)
            cst = (Y.amax(0) == Y.amin(0)).all(0).cpu().numpy()
            Y -= Y.mean(0, keepdim=True)
            yn = _gram_fro(torch, Y)
            t, C = Y.shape[1], Y.shape[2]
            rchunk = min(R, max(1, int(ELEMS // t)))
            cc = max(1, min(C, int(ELEMS // (rchunk * t))))
            num = torch.zeros((len(src), C), dtype=torch.float64, device=dev)
            for c0 in range(0, C, cc):
                flat = Y[:, :, c0:c0 + cc].contiguous().reshape(n, -1)
                w = flat.shape[1] // t
                for r0 in range(0, R, rchunk):
                    cross = Xall[:, r0:r0 + rchunk].T @ flat
                    part = cross.square_().reshape(cross.shape[0], t, w).sum(1, dtype=torch.float64)
                    num[:, c0:c0 + w].index_add_(0, seg[r0:r0 + rchunk], part)
                    del cross, part
            sc = (num / (torch.as_tensor(xnorm, device=dev)[:, None] * yn[None, :])).cpu().numpy()
            sc[:, cst] = np.nan
            screen[:, aidx] = sc
            const_t[aidx] = cst
            del Y, num
            torch.cuda.empty_cache()
            print(f"[x19 cka] {tag} site {gi + 1} {site} T={t} C={C} {time.time() - tsite:.1f}s", flush=True)
        # ---- top-N_r among M1>0 & non-constant targets, ties target-ID bytes
        M1 = F[ts]["mass"]
        trank = byte_rank(tids)
        elig = (M1 > 0) & ~const_t
        top_idx, top_sc, gap = [], [], []
        for j, pos in enumerate(members):
            N = int(Nr[pos])
            s = np.where(elig & np.isfinite(screen[j]), screen[j], -np.inf)
            o = np.lexsort((trank, -s))
            top_idx.append(o[:N])
            top_sc.append(s[o[:N]])
            gap.append(float(s[o[N - 1]] - s[o[N]]))
        offs = np.concatenate([[0], np.cumsum([len(x) for x in top_idx])])
        payload = {"pool_positions": np.asarray(members, np.int64), "source_index": src, "top_offsets": offs,
                   "top_targets": np.concatenate(top_idx).astype(np.int64), "top_scores": np.concatenate(top_sc),
                   "boundary_gap": np.asarray(gap), "zero_var_source": zero_src, "target_constant": const_t}
        p = WORK / f"cka_{tag}.npz"
        write_once(p, npz_bytes(payload))
        print(json.dumps({"direction": direction, "n_sources": len(src), "min_boundary_gap": float(np.min(gap)),
                          "n_gap_lt_1e-5": int(np.sum(np.asarray(gap) < 1e-5)), "seconds": time.time() - t0}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
