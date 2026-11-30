#!/usr/bin/env python3
"""Exact check of the first-order same-location role distances (Appendix E.1), step 1: sampling plan and
first-order population statistics. CPU.

Per activation setting: 48 Base units from the mass sample of measure_same_location_roles.py (units.parquet,
in_mass_sample rows), stratified by unit type (mlp_channel / attention_head) x first-order same-location held-out
distance AB_dFH_A bin (<0.45, 0.45-0.60, 0.60-0.75, >=0.75). Equal allocation (6 per stratum); a stratum with
population <= allocation is taken whole (census) and its unused slots go, one at a time in fixed stratum order, to
strata that still have unsampled units. Empty strata are dropped (share 0 in both samples is checked).
Items: H = half B (384 columns). set1 = 64 random columns of H, set2 = the next 64 of the same permutation (disjoint),
seed 20261129. Reliability subset: 12 of the 48 units per setting (6 MLP + 6 heads where possible, random) also on set2.
Writes results/sec4_finetuning/exact_role_check/{plan.json, fo_population.json}.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.sec4_finetuning.same_location_inputs import (  # noqa: E402
    CELLS, PAIRS, atom_ids, cell_dir, checked_npy, effects_path, halves, item_ids)

SEED = 20261129
WORK = ROOT / "results/sec4_finetuning/exact_role_check"
POP = ROOT / "results/sec4_finetuning/same_location_roles"
BINS = [0.0, 0.45, 0.60, 0.75, 1.0000001]
BIN_NAMES = ["<0.45", "0.45-0.60", "0.60-0.75", ">=0.75"]
TYPES = ["mlp_channel", "attention_head"]
N_PER_CELL, N_REL, KAPPA = 48, 12, 0.6


def dF_rows(gb, gs, cols):
    a, b = gb[:, cols].astype(np.float64), gs[:, cols].astype(np.float64)
    sa, sb = np.abs(a).sum(1, keepdims=True), np.abs(b).sum(1, keepdims=True)
    return 0.5 * np.abs(a / sa - b / sb).sum(1)


def utype(aid):
    return aid.split("/")[2]


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    plan, fopop = {"meta": {"seed": SEED, "bins": BINS, "bin_names": BIN_NAMES, "types": TYPES, "kappa": KAPPA,
                            "n_per_cell": N_PER_CELL, "n_reliability": N_REL}, "cells": {}}, {}
    item_sets = {}
    for pair in ("OLMo", "Tulu"):
        F, H = halves(pair)
        perm = np.random.default_rng(SEED).permutation(H)
        item_sets[pair] = (sorted(int(x) for x in perm[:64]), sorted(int(x) for x in perm[64:128]))
        assert not set(item_sets[pair][0]) & set(item_sets[pair][1]) and set(item_sets[pair][0]) <= set(H.tolist())
    for pair, lens in CELLS:
        cell = f"{PAIRS[pair]}__{lens}"
        rng = np.random.default_rng([SEED, CELLS.index((pair, lens))])
        df = pd.read_parquet(POP / cell / "units.parquet")
        aids = atom_ids(pair, lens)
        assert (aids[df["unit"].to_numpy()] == df["atom_id"].to_numpy()).all()
        assert (df["AB_A"] == df["unit"]).all()
        ids_b = item_ids(pair, lens)
        ids_s = json.loads((cell_dir(pair, "sft", lens) / "metadata.json").read_text())["functional_item_ids"]
        assert list(ids_s) == ids_b
        df["type"] = [utype(a) for a in df["atom_id"]]
        df["bin"] = np.digitize(df["AB_dFH_A"].to_numpy(), BINS[1:-1])  # 0..3
        df["stratum"] = df["type"] + "|" + df["bin"].map(lambda b: BIN_NAMES[b])
        mass_df, unif_df = df[df.in_mass_sample].copy(), df[df.in_uniform_sample].copy()
        strata = [f"{t}|{b}" for t in TYPES for b in BIN_NAMES]
        pop = {s: mass_df.index[mass_df.stratum == s].to_numpy() for s in strata}
        share_m = {s: len(pop[s]) / len(mass_df) for s in strata}
        share_u = {s: float((unif_df.stratum == s).mean()) for s in strata}
        empty = [s for s in strata if len(pop[s]) == 0]
        for s in empty:
            assert share_u[s] < 0.01, (cell, s, share_u[s])  # dropped strata must be negligible in the uniform sample too
        live = [s for s in strata if len(pop[s]) > 0]
        alloc = {s: min(len(pop[s]), N_PER_CELL // len(strata)) for s in live}
        left = N_PER_CELL - sum(alloc.values())
        while left > 0:
            room = [s for s in live if alloc[s] < len(pop[s])]
            if not room: break
            for s in room:
                if left == 0: break
                alloc[s] += 1; left -= 1
        units = []
        for s in live:
            pick = rng.choice(pop[s], size=alloc[s], replace=False)
            for ix in sorted(pick, key=lambda i: int(df.loc[i, "unit"])):
                r = df.loc[ix]
                units.append({"row": int(r["unit"]), "atom_id": r["atom_id"], "type": r["type"], "stratum": s,
                              "mass": float(r["mass"]), "fo_dFH384": float(r["AB_dFH_A"]),
                              "fo_dFF384": float(r["AB_dFF_A"])})
        mlp_ix = [i for i, u in enumerate(units) if u["type"] == "mlp_channel"]
        head_ix = [i for i, u in enumerate(units) if u["type"] == "attention_head"]
        nh = min(N_REL // 2, len(head_ix))
        rel = sorted(rng.choice(head_ix, nh, replace=False).tolist() + rng.choice(mlp_ix, N_REL - nh, replace=False).tolist())
        for i, u in enumerate(units):
            u["reliability"] = i in rel
        # random Base/SFT pairs among measured units: base unit i vs SFT unit perm[i] (derangement), 16 pairs
        n = len(units)
        while True:
            p = rng.permutation(n)
            if (p != np.arange(n)).all(): break
        rand_pairs = [[int(i), int(p[i])] for i in rng.choice(n, 16, replace=False)]
        s1, s2 = item_sets[pair]
        plan["cells"][cell] = {"pair": pair, "lens": lens, "units": units, "strata": strata, "live_strata": live,
                               "empty_strata": empty, "alloc": alloc, "pop_mass": {s: len(pop[s]) for s in strata},
                               "share_mass": share_m, "share_uniform": share_u,
                               "n_mass_sample": len(mass_df), "n_uniform_sample": len(unif_df),
                               "set1_cols": s1, "set2_cols": s2,
                               "set1_item_ids": [ids_b[j] for j in s1], "set2_item_ids": [ids_b[j] for j in s2],
                               "random_pairs": rand_pairs}
        # first-order population stats on 384 (H) vs 64 (set1, set2) items, full mass + uniform samples
        gb, gs = checked_npy(effects_path(pair, "base", lens)), checked_npy(effects_path(pair, "sft", lens))
        F, H = halves(pair)
        res = {}
        for samp, sdf in (("mass", mass_df), ("uniform", unif_df)):
            rows = np.sort(sdf["unit"].to_numpy())
            B, S = np.asarray(gb[rows], np.float64), np.asarray(gs[rows], np.float64)
            d384 = dF_rows(B, S, H)
            chk = sdf.set_index("unit").loc[rows, "AB_dFH_A"].to_numpy()
            assert np.abs(d384 - chk).max() < 1e-9, np.abs(d384 - chk).max()
            r = {"n": len(rows)}
            for nm, cols in (("H384", H), ("set1_64", np.array(s1)), ("set2_64", np.array(s2))):
                d = dF_rows(B, S, cols)
                ok = np.isfinite(d)
                r[nm] = {"n_defined": int(ok.sum()), "frac_gt_kappa": float((d[ok] > KAPPA).mean()),
                         "median": float(np.median(d[ok])), "mean": float(d[ok].mean())}
                if nm == "set1_64":
                    dd = pd.Series(d, index=rows)
                    for t in TYPES:
                        m = sdf.set_index("unit").loc[rows, "type"].to_numpy() == t
                        r[nm][t] = {"n": int(m.sum()), "frac_gt_kappa": float((d[m & ok] > KAPPA).mean()) if (m & ok).any() else None,
                                    "median": float(np.median(d[m & ok])) if (m & ok).any() else None}
                    if samp == "mass":
                        df.loc[df.in_mass_sample, "fo_dF_set1"] = dd.loc[df.loc[df.in_mass_sample, "unit"]].to_numpy()
            # per stratum, first-order 384-item rates (weighted, these equal the mass-sample population values)
            r["H384_by_type"] = {t: {"n": int((sdf.type == t).sum()),
                                     "frac_gt_kappa": float((sdf.loc[sdf.type == t, "AB_dFH_A"] > KAPPA).mean()) if (sdf.type == t).any() else None,
                                     "median": float(sdf.loc[sdf.type == t, "AB_dFH_A"].median()) if (sdf.type == t).any() else None}
                                 for t in TYPES}
            res[samp] = r
        fopop[cell] = res
        # per-stratum population FO set1 values (for difference estimator)
        md = df[df.in_mass_sample]
        plan["cells"][cell]["fo_set1_by_stratum_mass"] = {
            s: {"frac_gt_kappa": float((md.loc[md.stratum == s, "fo_dF_set1"] > KAPPA).mean()) if (md.stratum == s).any() else None,
                "mean": float(md.loc[md.stratum == s, "fo_dF_set1"].mean()) if (md.stratum == s).any() else None}
            for s in strata}
        print(cell, "n_mass", len(mass_df), "alloc", alloc, "empty", empty, flush=True)
        print("   share_mass", {k: round(v, 3) for k, v in share_m.items()})
        print("   FO mass: H384 >k %.3f med %.3f | set1 >k %.3f med %.3f | set2 >k %.3f" % (
            res["mass"]["H384"]["frac_gt_kappa"], res["mass"]["H384"]["median"], res["mass"]["set1_64"]["frac_gt_kappa"],
            res["mass"]["set1_64"]["median"], res["mass"]["set2_64"]["frac_gt_kappa"]))
    (WORK / "plan.json").write_text(json.dumps(plan, indent=1))
    (WORK / "fo_population.json").write_text(json.dumps(fopop, indent=1))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    main()
