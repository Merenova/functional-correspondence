#!/usr/bin/env python3
"""CKA-nearest SFT unit for the 16 activation sources per setting of the single-target comparison (Appendix F.2),
judged by held-out role distance (definitions of measure_same_location_roles.py). Section 4.2, Appendix E.1. CPU.

CKA scores: results/sec5_prediction/single_target_cka/<Cell>/streaming_scores.npz, cka_scores (16, N): centered linear
CKA between the Base source's own feature (MLP: down_proj input, a scalar per token; head: o_proj input slice) and
every SFT unit's feature, over the 209,700 scored token positions of the 768 fitting items; rows follow
metadata source_atom_ids. selection.json next to it lists the sources and their (depth half, mass quartile) strata.
Usage: find_cka_nearest_units.py <PAIR> <lens>
Writes results/sec4_finetuning/same_location_roles/cka_nearest/<PAIR>__<lens>.{parquet,json}.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.sec4_finetuning import measure_same_location_roles as W  # noqa: E402

CKA = ROOT / "results/sec5_prediction/single_target_cka"
OUT = W.OUT / "cka_nearest"
CELLMAP = {("E4_OLMO_7B_BASE_TO_SFT", "general"): "OLMo_general", ("E4_OLMO_7B_BASE_TO_SFT", "instruction"): "OLMo_instruction",
           ("E4_TULU_8B_BASE_TO_SFT", "general"): "Tulu_general", ("E4_TULU_8B_BASE_TO_SFT", "instruction"): "Tulu_instruction"}
TOP = 5


def canonical_rank(scores, defined, ids_b):
    """descending CKA, ties by atom-id bytes (as in the single-target CKA ranking)."""
    s = np.where(defined, scores.astype(np.float64), -np.inf)
    o = np.lexsort((ids_b, -s))
    return o


def run(pair, lens):
    t0 = time.time()
    cname = CELLMAP[(pair, lens)]
    z = np.load(CKA / cname / "streaming_scores.npz")
    meta = json.loads(str(z["metadata_json"]))
    src = list(meta["source_atom_ids"])
    tgt = np.array(meta["target_atom_ids"])
    cka, cdef = z["cka_scores"], z["cka_defined"]
    sel = json.load(open(CKA / cname / "selection.json"))["selection"]
    assert sel["atom_ids"] == src
    strata = {a: (s["depth_half"], s["mass_quartile"]) for s in sel["strata"] for a in s["atom_ids"]}
    Gb, Gs, Eb, Es, ids, axb = W.load_act(pair, lens)
    assert np.array_equal(tgt, ids), "CKA target axis != effect-bank axis"
    pos = {a: i for i, a in enumerate(ids)}
    q = np.array([pos[a] for a in src])
    a_ = W.amounts(Gb)
    mass = a_ / a_.sum()
    ids_b = np.array([s.encode() for s in ids])
    A_items, B_items = W.halves(pair)
    rows = []
    for j, a in enumerate(src):
        o = canonical_rank(cka[j], cdef[j], ids_b)
        rankA = int(np.where(o == q[j])[0][0])
        rows.append({"cell": f"{pair}__{lens}", "source": a, "unit": int(q[j]), "mass": float(mass[q[j]]),
                     "mass_rank_pct": float((mass > mass[q[j]]).mean()),
                     "depth_half": strata[a][0], "mass_quartile": strata[a][1],
                     "B_cka": int(o[0]), "B_cka_id": ids[o[0]], "cka_B": float(cka[j, o[0]]), "cka_A": float(cka[j, q[j]]),
                     "cka_rank_A": rankA, "top5": [int(x) for x in o[:TOP]],
                     "cka_top5": [float(cka[j, x]) for x in o[:TOP]],
                     "cka_2nd_gap": float(cka[j, o[0]] - cka[j, o[1]])})
    df = pd.DataFrame(rows)
    val = {}
    for sname, (F, H) in {"AB": (A_items, B_items), "BA": (B_items, A_items)}.items():
        Xt, bad = W.profile_all_f32(Gs, F, "role")
        Q = W.role64(Gb, q, F)
        cand, _ = W.search(torch.from_numpy(Q.astype(np.float32)), Xt, bad, "l1")
        C, _ = W.refine(Gb, Gs, q, cand, F, "role")
        del Xt
        # brute-force float64 check of C for all 16 sources
        X64 = np.empty((Gs.shape[0], 2 * len(F)))
        for i in range(0, Gs.shape[0], 65536):
            X64[i:i + 65536] = W.role64(Gs, np.arange(i, min(Gs.shape[0], i + 65536)), F)
        bf = np.array([int(np.argmin(np.where(np.isnan(d := 0.5 * np.abs(X64 - Q[k]).sum(1)), np.inf, d))) for k in range(len(q))])
        del X64
        val[sname] = {"C_bruteforce_agree": int((bf == C).sum()), "n": len(q)}
        # activation-profile-cosine B of measure_same_location_roles.py (for comparison)
        Xt, bad = W.profile_all_f32(Es, F, "rcos")
        Qe = W.rep_cos64(Eb, q, F)
        cand, _ = W.search(torch.from_numpy(Qe.astype(np.float32)), Xt, bad, "cos")
        Bcos, _ = W.refine(Eb, Es, q, cand, F, "rcos")
        del Xt
        df[f"{sname}_C"] = C
        df[f"{sname}_Bcos"] = Bcos
        for X, tr in (("A", q), ("Bcka", df["B_cka"].to_numpy()), ("C", C), ("Bcos", Bcos)):
            df[f"{sname}_dFH_{X}"] = W.pair_dist(Gb, Gs, q, tr, H, "role")
            df[f"{sname}_dFF_{X}"] = W.pair_dist(Gb, Gs, q, tr, F, "role")
        t5 = np.array(df["top5"].tolist())
        d5 = W.pair_dist(Gb, Gs, np.repeat(q, TOP), t5.ravel(), H, "role").reshape(len(q), TOP)
        df[f"{sname}_dFH_top5"] = list(d5)
        df[f"{sname}_dFH_top5_min"] = np.nanmin(d5, 1)
        df[f"{sname}_dFH_top5_med"] = np.nanmedian(d5, 1)
        df[f"{sname}_cka_C"] = [float(cka[j, C[j]]) for j in range(len(q))]
    os.makedirs(OUT, exist_ok=True)
    df.to_parquet(OUT / f"{pair}__{lens}.parquet", index=False)
    json.dump({"validation_C_bruteforce": val,
               "runtime_s": time.time() - t0, "cka_meta": {k: meta[k] for k in ("schema", "observation_count", "producer_runtime")}},
              open(OUT / f"{pair}__{lens}.json", "w"), indent=1)
    W.log(f"{pair} {lens} done {time.time()-t0:.0f}s val={val}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pair", choices=sorted({p for p, _ in CELLMAP}))
    ap.add_argument("lens", choices=["general", "instruction"])
    a = ap.parse_args()
    run(a.pair, a.lens)
