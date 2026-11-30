#!/usr/bin/env python3
"""Exact check of the first-order same-location role distances (Appendix E.1), step 3: scores (float64). CPU.

Reads results/sec4_finetuning/exact_role_check/{plan.json, fo_population.json, exact_<endpoint>.jsonl, timing.jsonl}
and the population sample (same_location_roles/<setting>/units.parquet). Writes per_unit.json (one record per measured
unit, with its exact and first-order effects on the items) and summary.json: exact vs first-order agreement by unit
type and stratum, post-stratified population estimates (mass and uniform samples), the model-assisted (smearing)
estimates of the exact rate and median on the 384 held-out items, random pairs under exact removal, and the
set1 / set2 reliability.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

WORK = ROOT / "results/sec4_finetuning/exact_role_check"
POP = ROOT / "results/sec4_finetuning/same_location_roles"
SEED, KAPPA, NBOOT = 20261129, 0.6, 4000
SHORT = {"E4_OLMO_7B_BASE_TO_SFT__general": "OLMo-general", "E4_OLMO_7B_BASE_TO_SFT__instruction": "OLMo-instruction",
         "E4_TULU_8B_BASE_TO_SFT__general": "Tulu-general", "E4_TULU_8B_BASE_TO_SFT__instruction": "Tulu-instruction"}


def dF(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    sa, sb = np.abs(a).sum(), np.abs(b).sum()
    if sa == 0 or sb == 0: return float("nan")
    return float(0.5 * np.abs(a / sa - b / sb).sum())


def pos(g):
    g = np.asarray(g, np.float64); return float(np.clip(g, 0, None).sum() / np.abs(g).sum())


def side_stats(ex, fo):
    ex, fo = np.asarray(ex, np.float64), np.asarray(fo, np.float64)
    return {"sign_agree": float(np.mean(np.sign(ex) == np.sign(fo))), "pearson": float(np.corrcoef(ex, fo)[0, 1]),
            "pos_exact": pos(ex), "pos_fo": pos(fo), "absratio": float(np.abs(ex).mean() / np.abs(fo).mean()),
            "med_abs_exact": float(np.median(np.abs(ex))), "med_abs_fo": float(np.median(np.abs(fo))),
            "mean_signed_resid_over_meanabs": float((ex - fo).mean() / np.abs(fo).mean())}


def wmedian(x, w):
    o = np.argsort(x); x, w = np.asarray(x)[o], np.asarray(w)[o]
    c = np.cumsum(w) / w.sum()
    return float(x[np.searchsorted(c, 0.5)])


def load_jobs():
    J = {}
    for ek in ("tulu_base", "tulu_sft", "olmo_base", "olmo_sft"):
        f = WORK / f"exact_{ek}.jsonl"
        if not f.is_file(): continue
        for line in f.read_text().splitlines():
            r = json.loads(line)
            J[(r["cell"], r["atom_id"], r["set"], ek.split("_")[1])] = r
    return J


class Strat:
    """Post-stratified estimator over the sampled units of one cell with stratified bootstrap.
    Strata sampled in full (alloc == population) are not resampled (finite-population census)."""

    def __init__(self, units, c, weights_key):
        self.units = units
        have = {u["stratum"] for u in units}
        self.missing = [s for s in c["live_strata"] if s not in have]  # only non-empty on partial data
        c = {**c, "live_strata": [s for s in c["live_strata"] if s in have]}
        self.W = {s: c[weights_key][s] for s in c["live_strata"]}
        tot = sum(self.W.values()); self.W = {s: w / tot for s, w in self.W.items()}  # renormalise over live strata
        self.ix = {s: np.array([i for i, u in enumerate(units) if u["stratum"] == s]) for s in c["live_strata"]}
        self.census = {s: c["alloc"][s] == c["pop_mass"][s] for s in c["live_strata"]}

    def unit_w(self, idx_by_s):
        w = np.zeros(sum(len(v) for v in idx_by_s.values())); ii = np.zeros_like(w, dtype=int); k = 0
        for s, v in idx_by_s.items():
            w[k:k + len(v)] = self.W[s] / len(v); ii[k:k + len(v)] = v; k += len(v)
        return ii, w

    def est(self, f, idx_by_s=None):
        ii, w = self.unit_w(idx_by_s or self.ix)
        return f(ii, w)

    def boot(self, f, n=NBOOT, seed=SEED):
        rng = np.random.default_rng(seed); out = []
        for _ in range(n):
            ib = {s: (v if self.census[s] else rng.choice(v, len(v), replace=True)) for s, v in self.ix.items()}
            out.append(self.est(f, ib))
        out = np.array(out)
        return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))

    def summary(self, f):
        lo, hi = self.boot(f)
        return {"est": self.est(f), "ci95": [lo, hi]}


def bayes_rates(st, ex_ind, fo_ind, n=20000, seed=SEED):
    """Stratified Jeffreys/Dirichlet(1/2) posterior for the > kappa rates. The stratified bootstrap gives zero-width
    intervals when a sampled stratum has 0/n or n/n events; this does not. Per sampled stratum, the 4 joint cells
    (fo>k, ex>k) get a Dirichlet(counts + 1/2) draw; census strata (whole population measured) are fixed."""
    rng = np.random.default_rng(seed)
    ex_r, fo_r = np.zeros(n), np.zeros(n)
    for s, ix in st.ix.items():
        e, f = ex_ind[ix].astype(int), fo_ind[ix].astype(int)
        cnt = np.array([np.sum((f == a) & (e == b)) for a in (0, 1) for b in (0, 1)], float)  # (f0e0,f0e1,f1e0,f1e1)
        p = np.tile(cnt / cnt.sum(), (n, 1)) if st.census[s] else rng.dirichlet(cnt + 0.5, n)
        ex_r += st.W[s] * (p[:, 1] + p[:, 3]); fo_r += st.W[s] * (p[:, 2] + p[:, 3])
    q = lambda x: [float(np.quantile(x, .025)), float(np.quantile(x, .975))]
    return {"ex64_rate_ci95": q(ex_r), "fo64_rate_ci95": q(fo_r), "diff_ci95": q(ex_r - fo_r)}


def population_fo(cell, c):
    """FO d_F for every unit of the mass and uniform samples: on 384 H items (parquet) and on set1 (from the banks)."""
    import pandas as pd
    from experiments.sec4_finetuning.plan_exact_role_check import BIN_NAMES, BINS, dF_rows, utype
    from experiments.sec4_finetuning.same_location_inputs import checked_npy, effects_path
    df = pd.read_parquet(POP / cell / "units.parquet")
    df["stratum"] = [utype(a) + "|" + BIN_NAMES[b] for a, b in zip(df.atom_id, np.digitize(df.AB_dFH_A.to_numpy(), BINS[1:-1]))]
    gb, gs = checked_npy(effects_path(c["pair"], "base", c["lens"])), checked_npy(effects_path(c["pair"], "sft", c["lens"]))
    rows = df["unit"].to_numpy()
    df["fo64"] = dF_rows(np.asarray(gb[rows], np.float64), np.asarray(gs[rows], np.float64), np.array(c["set1_cols"]))
    return {"mass": df[df.in_mass_sample], "uniform": df[df.in_uniform_sample]}


def smearing(pop, units, live, ex, fo, base_col, nboot=1000, seed=SEED):
    """Model-assisted estimate: every population unit u in stratum s gets exact-hat = base_col(u) + r, r drawn from the
    observed residuals ex64 - fo64 of the sampled units of s (all residuals, equal weight). Assumes the residual is
    independent of the unit's FO value within its stratum. CI: residuals resampled within strata."""
    strat = np.array([u["stratum"] for u in units]); res = ex - fo
    P = {s: pop.loc[pop.stratum == s, base_col].to_numpy() for s in live}
    R = {s: res[strat == s] for s in live}
    N = sum(len(v) for v in P.values())

    def est(Rs):
        vals, ws = [], []
        for s in live:
            if len(P[s]) == 0 or len(Rs[s]) == 0: continue
            v = (P[s][:, None] + Rs[s][None, :]).ravel()
            vals.append(v); ws.append(np.full(v.size, len(P[s]) / N / v.size))
        v, w = np.concatenate(vals), np.concatenate(ws); w = w / w.sum()
        return float((w * (v > KAPPA)).sum()), wmedian(v, w)
    r0, m0 = est(R)
    rng = np.random.default_rng(seed); bs = []
    for _ in range(nboot):
        bs.append(est({s: (rng.choice(v, len(v)) if len(v) else v) for s, v in R.items()}))
    bs = np.array(bs)
    q = lambda x: [float(np.quantile(x, .025)), float(np.quantile(x, .975))]
    return {"rate": {"est": r0, "ci95": q(bs[:, 0])}, "median": {"est": m0, "ci95": q(bs[:, 1])},
            "fo_rate_pop": float((pop[base_col] > KAPPA).mean()), "fo_median_pop": float(pop[base_col].median())}


def main():
    P = json.loads((WORK / "plan.json").read_text())
    FOP = json.loads((WORK / "fo_population.json").read_text())
    J = load_jobs()
    per_unit, summary = {}, {"meta": {"kappa": KAPPA, "nboot": NBOOT, "seed": SEED,
                                      "estimand": "unit-level fraction / median over the unique units of the analysis "
                                                  "population sample (mass sample primary; uniform via post-stratification)",
                                      "items": "set1 = 64 random items of held-out half H (X14 B), same for all units of a cell"},
                             "cells": {}}
    for cell, c in P["cells"].items():
        units = []
        for u in c["units"]:
            kb, ks = (cell, u["atom_id"], "set1", "base"), (cell, u["atom_id"], "set1", "sft")
            if kb not in J or ks not in J: continue
            b, s = J[kb], J[ks]
            assert b["cols"] == c["set1_cols"] == s["cols"]
            rec = {**u, "cell": cell,
                   "ex_dF64": dF(b["exact"], s["exact"]), "fo_dF64": dF(b["first_order"], s["first_order"]),
                   "base": side_stats(b["exact"], b["first_order"]), "sft": side_stats(s["exact"], s["first_order"]),
                   "ex_corr_base_sft": float(np.corrcoef(b["exact"], s["exact"])[0, 1]),
                   "fo_corr_base_sft": float(np.corrcoef(b["first_order"], s["first_order"])[0, 1]),
                   "items": {"cols": b["cols"], "base_exact": b["exact"], "base_fo": b["first_order"],
                             "sft_exact": s["exact"], "sft_fo": s["first_order"],
                             "base_natural": b["natural"], "sft_natural": s["natural"]}}
            k2b, k2s = (cell, u["atom_id"], "set2", "base"), (cell, u["atom_id"], "set2", "sft")
            if k2b in J and k2s in J:
                rec["set2"] = {"ex_dF64": dF(J[k2b]["exact"], J[k2s]["exact"]),
                               "fo_dF64": dF(J[k2b]["first_order"], J[k2s]["first_order"]),
                               "base": side_stats(J[k2b]["exact"], J[k2b]["first_order"]),
                               "sft": side_stats(J[k2s]["exact"], J[k2s]["first_order"])}
            units.append(rec)
        if not units: continue
        per_unit[cell] = units
        n = len(units)
        ex = np.array([u["ex_dF64"] for u in units]); fo = np.array([u["fo_dF64"] for u in units])
        fo384 = np.array([u["fo_dFH384"] for u in units])
        typ = np.array([u["type"] for u in units]); strat = np.array([u["stratum"] for u in units])
        cs = {"short": SHORT[cell], "n_units": n, "n_planned": len(c["units"]), "alloc": c["alloc"],
              "empty_strata": c["empty_strata"], "share_mass": c["share_mass"], "share_uniform": c["share_uniform"]}
        # --- unit-level agreement (unweighted over the stratified sample) ---
        def agree(m):
            if m.sum() < 3: return None
            d = ex[m] - fo[m]
            rng = np.random.default_rng(SEED); bs = [d[rng.integers(0, m.sum(), m.sum())].mean() for _ in range(NBOOT)]
            bb = np.array([u["base"]["pos_exact"] - u["base"]["pos_fo"] for u in np.array(units)[m]])
            sb = np.array([u["sft"]["pos_exact"] - u["sft"]["pos_fo"] for u in np.array(units)[m]])
            return {"n": int(m.sum()), "pearson": float(stats.pearsonr(ex[m], fo[m])[0]),
                    "spearman": float(stats.spearmanr(ex[m], fo[m])[0]),
                    "bias_mean": float(d.mean()), "bias_ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                    "bias_median": float(np.median(d)), "mean_abs_diff": float(np.abs(d).mean()),
                    "pearson_ex64_vs_fo384": float(stats.pearsonr(ex[m], fo384[m])[0]),
                    "bias_ex64_minus_fo384": float((ex[m] - fo384[m]).mean()),
                    "sign_agree_base_median": float(np.median([u["base"]["sign_agree"] for u in np.array(units)[m]])),
                    "sign_agree_sft_median": float(np.median([u["sft"]["sign_agree"] for u in np.array(units)[m]])),
                    "item_pearson_base_median": float(np.median([u["base"]["pearson"] for u in np.array(units)[m]])),
                    "item_pearson_sft_median": float(np.median([u["sft"]["pearson"] for u in np.array(units)[m]])),
                    "pos_shift_base_mean": float(bb.mean()), "pos_shift_sft_mean": float(sb.mean()),
                    "absratio_base_median": float(np.median([u["base"]["absratio"] for u in np.array(units)[m]])),
                    "absratio_sft_median": float(np.median([u["sft"]["absratio"] for u in np.array(units)[m]]))}
        cs["agreement"] = {"all": agree(np.ones(n, bool)),
                           **{t: agree(typ == t) for t in ("mlp_channel", "attention_head")}}
        cs["bias_by_stratum"] = {}
        for s in c["live_strata"]:
            m = strat == s
            if m.sum() == 0: continue
            d = ex[m] - fo[m]
            rng = np.random.default_rng(SEED); bs = [d[rng.integers(0, m.sum(), m.sum())].mean() for _ in range(NBOOT)]
            cs["bias_by_stratum"][s] = {"n": int(m.sum()), "fo64_mean": float(fo[m].mean()), "ex64_mean": float(ex[m].mean()),
                                        "fo384_mean": float(fo384[m].mean()), "bias_mean": float(d.mean()),
                                        "bias_ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                                        "frac_ex_gt_k": float((ex[m] > KAPPA).mean()), "frac_fo64_gt_k": float((fo[m] > KAPPA).mean())}
        # bias regressed on fo64 within type: separates regression to the mean (slope<1) from a level shift
        cs["bias_regression"] = {}
        for t in ("mlp_channel", "attention_head"):
            m = typ == t
            if m.sum() < 4: continue
            lr = stats.linregress(fo[m], ex[m])
            cs["bias_regression"][t] = {"slope_ex_on_fo64": float(lr.slope), "intercept": float(lr.intercept),
                                        "pred_bias_at_0.45": float(lr.intercept + lr.slope * .45 - .45),
                                        "pred_bias_at_0.60": float(lr.intercept + lr.slope * .60 - .60),
                                        "pred_bias_at_0.75": float(lr.intercept + lr.slope * .75 - .75)}
        # confusion table of > kappa (unweighted counts and mass-weighted proportions)
        st = Strat(units, c, "share_mass")
        cf = {}
        for a in (0, 1):
            for b_ in (0, 1):
                m = ((fo > KAPPA) == bool(a)) & ((ex > KAPPA) == bool(b_))
                cf[f"fo{'>' if a else '<='}k_ex{'>' if b_ else '<='}k"] = {
                    "count": int(m.sum()), "mass_weighted_prop": st.est(lambda ii, w, m=m: float((w * m[ii]).sum()))}
        cs["confusion_fo64_vs_ex64"] = cf
        # --- post-stratified population estimates ---
        pops = {}
        popfo = population_fo(cell, c)
        for wk, samp in (("share_mass", "mass"), ("share_uniform", "uniform")):
            st = Strat(units, c, wk)
            fp = FOP[cell][samp]
            d_hat384 = fo384 + (ex - fo)
            r = {
                "ex64_rate": st.summary(lambda ii, w: float((w * (ex[ii] > KAPPA)).sum())),
                "fo64_rate_sample": st.summary(lambda ii, w: float((w * (fo[ii] > KAPPA)).sum())),
                "fo384_rate_sample": st.summary(lambda ii, w: float((w * (fo384[ii] > KAPPA)).sum())),
                "rate_diff_ex64_minus_fo64": st.summary(lambda ii, w: float((w * ((ex[ii] > KAPPA).astype(float) - (fo[ii] > KAPPA))).sum())),
                "ex64_median": st.summary(lambda ii, w: wmedian(ex[ii], w)),
                "fo64_median_sample": st.summary(lambda ii, w: wmedian(fo[ii], w)),
                "fo384_median_sample": st.summary(lambda ii, w: wmedian(fo384[ii], w)),
                "mean_bias_ex64_minus_fo64": st.summary(lambda ii, w: float((w * (ex[ii] - fo[ii])).sum())),
                "fo64_rate_population": fp["set1_64"]["frac_gt_kappa"], "fo64_median_population": fp["set1_64"]["median"],
                "fo384_rate_population": fp["H384"]["frac_gt_kappa"], "fo384_median_population": fp["H384"]["median"],
                "fo64set2_rate_population": fp["set2_64"]["frac_gt_kappa"],
            }
            # difference estimators (use the known population FO values; CI from the sampled difference only)
            dd = r["rate_diff_ex64_minus_fo64"]
            r["ex64_rate_diffest"] = {"est": fp["set1_64"]["frac_gt_kappa"] + dd["est"],
                                      "ci95": [fp["set1_64"]["frac_gt_kappa"] + dd["ci95"][0], fp["set1_64"]["frac_gt_kappa"] + dd["ci95"][1]]}
            adj = st.summary(lambda ii, w: float((w * ((d_hat384[ii] > KAPPA).astype(float) - (fo384[ii] > KAPPA))).sum()))
            r["exact384_rate_adjusted"] = {"est": fp["H384"]["frac_gt_kappa"] + adj["est"],
                                           "ci95": [fp["H384"]["frac_gt_kappa"] + adj["ci95"][0], fp["H384"]["frac_gt_kappa"] + adj["ci95"][1]],
                                           "how": "first-order 384-item population rate + post-stratified mean of 1[fo384+(ex64-fo64)>k] - 1[fo384>k]"}
            br = bayes_rates(st, ex > KAPPA, fo > KAPPA)
            ba = bayes_rates(st, d_hat384 > KAPPA, fo384 > KAPPA)
            live = [x for x in c["live_strata"] if x in set(strat)]
            pdf = popfo[samp]
            r["smearing_ex64"] = smearing(pdf, units, live, ex, fo, "fo64")
            r["smearing_exact384"] = smearing(pdf, units, live, ex, fo, "AB_dFH_A")
            r["frac_pop_in_dropped_strata"] = float((~pdf.stratum.isin(live)).mean())
            r["jeffreys"] = {"ex64_rate_ci95": br["ex64_rate_ci95"], "fo64_rate_sample_ci95": br["fo64_rate_ci95"],
                             "rate_diff_ex64_minus_fo64_ci95": br["diff_ci95"],
                             "ex64_rate_diffest_ci95": [fp["set1_64"]["frac_gt_kappa"] + x for x in br["diff_ci95"]],
                             "exact384_rate_adjusted_ci95": [fp["H384"]["frac_gt_kappa"] + x for x in ba["diff_ci95"]]}
            mb = st.summary(lambda ii, w: wmedian(d_hat384[ii], w) - wmedian(fo384[ii], w))
            r["exact384_median_adjusted"] = {"est": fp["H384"]["median"] + mb["est"],
                                             "ci95": [fp["H384"]["median"] + mb["ci95"][0], fp["H384"]["median"] + mb["ci95"][1]]}
            # per type (post-stratified within type)
            r["by_type"] = {}
            for t in ("mlp_channel", "attention_head"):
                cc = dict(c); cc["live_strata"] = [s for s in c["live_strata"] if s.startswith(t)]
                if not cc["live_strata"] or not (typ == t).any(): continue
                stt = Strat(units, cc, wk)
                r["by_type"][t] = {"ex64_rate": stt.summary(lambda ii, w: float((w * (ex[ii] > KAPPA)).sum())),
                                   "fo64_rate_sample": stt.summary(lambda ii, w: float((w * (fo[ii] > KAPPA)).sum())),
                                   "ex64_median": stt.summary(lambda ii, w: wmedian(ex[ii], w)),
                                   "fo64_median_sample": stt.summary(lambda ii, w: wmedian(fo[ii], w)),
                                   "mean_bias": stt.summary(lambda ii, w: float((w * (ex[ii] - fo[ii])).sum())),
                                   "share_of_sample": sum(c[wk][s] for s in cc["live_strata"])}
            pops[samp] = r
        cs["population"] = pops
        # --- random pairs under exact removal (Base unit i vs SFT unit of a different sampled unit j) ---
        byid = {u["atom_id"]: u for u in units}
        rp = []
        for i, j in c["random_pairs"]:
            ui, uj = c["units"][i], c["units"][j]
            if ui["atom_id"] not in byid or uj["atom_id"] not in byid: continue
            bi, sj = byid[ui["atom_id"]]["items"], byid[uj["atom_id"]]["items"]
            rp.append({"base": ui["atom_id"], "sft": uj["atom_id"], "ex_dF64": dF(bi["base_exact"], sj["sft_exact"]),
                       "fo_dF64": dF(bi["base_fo"], sj["sft_fo"])})
        cs["random_pairs"] = {"n": len(rp), "ex_median": float(np.median([r["ex_dF64"] for r in rp])),
                              "fo_median": float(np.median([r["fo_dF64"] for r in rp])),
                              "ex_min": float(min(r["ex_dF64"] for r in rp)), "ex_frac_gt_k": float(np.mean([r["ex_dF64"] > KAPPA for r in rp])),
                              "pairs": rp}
        # --- reliability: set1 vs set2 (disjoint 64-item sets of H) ---
        rel = [u for u in units if "set2" in u]
        if len(rel) >= 3:
            e1 = np.array([u["ex_dF64"] for u in rel]); e2 = np.array([u["set2"]["ex_dF64"] for u in rel])
            f1 = np.array([u["fo_dF64"] for u in rel]); f2 = np.array([u["set2"]["fo_dF64"] for u in rel])
            cs["reliability"] = {"n": len(rel), "ex_set1_vs_set2_pearson": float(stats.pearsonr(e1, e2)[0]),
                                 "fo_set1_vs_set2_pearson": float(stats.pearsonr(f1, f2)[0]),
                                 "ex_sd_item_sampling_64": float(np.std(e1 - e2, ddof=1) / np.sqrt(2)),
                                 "fo_sd_item_sampling_64": float(np.std(f1 - f2, ddof=1) / np.sqrt(2)),
                                 "bias_set1": float((e1 - f1).mean()), "bias_set2": float((e2 - f2).mean()),
                                 "ex_minus_fo_set1_vs_set2_pearson": float(stats.pearsonr(e1 - f1, e2 - f2)[0]),
                                 "fo384_vs_fo64_mean_abs": float(np.abs(np.array([u["fo_dFH384"] for u in rel]) - f1).mean())}
        # precision diagnostic: agreement vs effect size
        mags = np.array([min(u["base"]["med_abs_exact"], u["sft"]["med_abs_exact"]) for u in units])
        cs["precision"] = {"min_med_abs_exact": float(mags.min()), "median_med_abs_exact": float(np.median(mags)),
                           "spearman_mag_vs_item_pearson_base": float(stats.spearmanr(mags, [u["base"]["pearson"] for u in units])[0]),
                           "min_item_pearson": float(min(min(u["base"]["pearson"], u["sft"]["pearson"]) for u in units))}
        summary["cells"][cell] = cs
    # pooled across cells, per type (unweighted, stratified sample)
    allu = [u for us in per_unit.values() for u in us]
    pooled = {}
    for t in ("mlp_channel", "attention_head"):
        uu = [u for u in allu if u["type"] == t]
        d = np.array([u["ex_dF64"] - u["fo_dF64"] for u in uu])
        rng = np.random.default_rng(SEED); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(NBOOT)]
        byb = {}
        for bn in ("<0.45", "0.45-0.60", "0.60-0.75", ">=0.75"):
            m = np.array([u["stratum"].endswith(bn) for u in uu])
            if m.sum():
                db = d[m]; rr = np.random.default_rng(SEED); bb = [db[rr.integers(0, len(db), len(db))].mean() for _ in range(NBOOT)]
                byb[bn] = {"n": int(m.sum()), "bias_mean": float(db.mean()), "ci95": [float(np.quantile(bb, .025)), float(np.quantile(bb, .975))]}
        pooled[t] = {"n": len(uu), "bias_mean": float(d.mean()), "bias_ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                     "pearson": float(stats.pearsonr([u["ex_dF64"] for u in uu], [u["fo_dF64"] for u in uu])[0]),
                     "pos_shift_base_mean": float(np.mean([u["base"]["pos_exact"] - u["base"]["pos_fo"] for u in uu])),
                     "pos_shift_sft_mean": float(np.mean([u["sft"]["pos_exact"] - u["sft"]["pos_fo"] for u in uu])),
                     "sign_agree_median": float(np.median([min(u["base"]["sign_agree"], u["sft"]["sign_agree"]) for u in uu])),
                     "absratio_median": float(np.median([u["base"]["absratio"] for u in uu] + [u["sft"]["absratio"] for u in uu])),
                     "by_fo_bin": byb}
    summary["pooled_by_type"] = pooled
    timing = [json.loads(l) for l in (WORK / "timing.jsonl").read_text().splitlines()]
    summary["timing"] = timing
    (WORK / "per_unit.json").write_text(json.dumps(per_unit))
    (WORK / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    S = main()
    for cell, cs in S["cells"].items():
        p = cs["population"]["mass"]
        print(f"{cs['short']:17s} n={cs['n_units']} | FO384 >k {p['fo384_rate_population']:.3f} med {p['fo384_median_population']:.3f}"
              f" | FO64pop >k {p['fo64_rate_population']:.3f} | FO64samp {p['fo64_rate_sample']['est']:.3f} "
              f"| EX64 >k {p['ex64_rate']['est']:.3f} {np.round(p['ex64_rate']['ci95'], 3)} diffest {p['ex64_rate_diffest']['est']:.3f} {np.round(p['ex64_rate_diffest']['ci95'], 3)}"
              f" | adj384 {p['exact384_rate_adjusted']['est']:.3f} {np.round(p['exact384_rate_adjusted']['ci95'], 3)}"
              f" | med EX64 {p['ex64_median']['est']:.3f} FO64 {p['fo64_median_sample']['est']:.3f} adj384 {p['exact384_median_adjusted']['est']:.3f}")
        a = cs["agreement"]
        for t in ("all", "mlp_channel", "attention_head"):
            if a[t]: print(f"   {t:15s} n={a[t]['n']} r={a[t]['pearson']:.3f} rho={a[t]['spearman']:.3f} bias={a[t]['bias_mean']:+.3f} {np.round(a[t]['bias_ci95'], 3)} "
                           f"agreeB/S {a[t]['sign_agree_base_median']:.2f}/{a[t]['sign_agree_sft_median']:.2f} posshift B/S {a[t]['pos_shift_base_mean']:+.3f}/{a[t]['pos_shift_sft_mean']:+.3f}")
        for s, v in cs["bias_by_stratum"].items():
            print(f"     {s:26s} n={v['n']:2d} fo64 {v['fo64_mean']:.3f} ex64 {v['ex64_mean']:.3f} bias {v['bias_mean']:+.3f} {np.round(v['bias_ci95'], 3)}")
        print("   random pairs", {k: v for k, v in cs["random_pairs"].items() if k != "pairs"})
        print("   reliability", cs.get("reliability")); print("   precision", cs["precision"])
        print("   confusion", {k: v["count"] for k, v in cs["confusion_fo64_vs_ex64"].items()})
    print(json.dumps(S["pooled_by_type"], indent=1))
