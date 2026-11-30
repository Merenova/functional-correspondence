#!/usr/bin/env python3
"""Same-location roles (Section 4.2, Figure 3, Appendix E.1): for a sample of Base units, the role distance on
held-out items to the SFT unit at the same location (A), to the activation-profile-nearest SFT unit (B), to the
role-nearest SFT unit (C) and to a random SFT unit at another location. CPU.

Definitions (float64 for all reductions), for a unit u and an item set S:
- amount a_u = mean over all 768 items of |g_u(x)|; mass m_u = a_u / sum a (the paper's mass).
- signed role on S: r_u^S = ([g_u]_+, [-g_u]_+) on S divided by sum_{x in S} |g_u(x)|; undefined if that sum is 0.
- role distance d_F^S(u, v) = 1/2 ||r_u^S - r_v^S||_1 (the paper's K).
- activation profile e_u^S = per-item mean squared write norm on S; distance d_R^S(u, v) = 1 - cos(e_u^S, e_v^S)
  ("rcos"), and the TV distance of e / sum(e) ("rtv").
Candidates for a Base unit u, over all SFT units: A = same location (same row); Bcos / Btv = argmin d_R on the fit
half F; C = argmin d_F on F. All are evaluated on the held-out half H. The halves are those of the half-item refit
(F = half A, H = half B: split "AB"; and the swap "BA").
Samples per cell: 2,000 draws in proportion to mass (unique units kept) and 2,000 uniform units, seed 20261129.
The search is exhaustive: a float32 screen for the top 16 candidates, then the exact float64 argmin among them.

Usage: measure_same_location_roles.py {act,weight,validate} <PAIR> <lens>
  act       activation units (all candidates); writes results/sec4_finetuning/same_location_roles/<PAIR>__<lens>/
  weight    16-slice weight groups (A and C only); writes .../<PAIR>__<lens>__weight_coarse16/
  validate  the screened search against a float64 brute force on 50 units; writes .../validation/<PAIR>__<lens>.json
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
BANKS = ROOT / "results/method/effect_banks"
AXES = ROOT / "results/method/effect_bank_axes"
SPLITS = ROOT / "results/sec4_finetuning/half_item_couplings"
W16 = ROOT / "results/method/weight_groups/effect_banks"
OUT = ROOT / "results/sec4_finetuning/same_location_roles"

SEED = 20261129
KAPPA = 0.6
NSAMP = 2000
TOPK = 16
QCH = 256          # query chunk for exhaustive search
NBINS = 100000     # histogram bins on [0,1] for all-pairs d_R quantiles
NRAND_GLOBAL = 1_000_000
THREADS = int(os.environ.get("NUM_THREADS", "96"))
torch.set_num_threads(THREADS)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- io
def load_npy_checked(path, into_ram=True):
    with open(path, "rb") as f:
        ver = np.lib.format.read_magic(f)
        if ver == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        else:
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        off = f.tell()
    size = os.path.getsize(path)
    exp = off + int(np.prod(shape)) * dtype.itemsize
    if size != exp:
        raise RuntimeError(f"{path}: file size {size} != header-implied {exp} (shape {shape})")
    if fortran or dtype != np.float32:
        raise RuntimeError(f"{path}: unexpected layout fortran={fortran} dtype={dtype}")
    mm = np.load(path, mmap_mode="r")
    if not into_ram:
        return mm
    a = np.empty(mm.shape, np.float32)
    ch = 65536
    for i in range(0, mm.shape[0], ch):
        a[i:i + ch] = mm[i:i + ch]
    if not np.isfinite(a).all():
        raise RuntimeError(f"{path}: non-finite values")
    return a


def act_paths(pair, side, lens):
    cell = BANKS / f"{pair}__{side}__{lens}"
    return cell / "activation_effects_atom_by_item_f32.npy", cell / "activation_representation_atom_by_item_f32.npy"


def halves(pair):
    k = "olmo" if "OLMO" in pair else "tulu"
    A = json.load(open(SPLITS / f"{k}_A/x14_run_meta.json"))["items"]
    B = json.load(open(SPLITS / f"{k}_B/x14_run_meta.json"))["items"]
    A, B = np.array(sorted(A)), np.array(sorted(B))
    assert len(A) == len(B) == 384 and len(np.intersect1d(A, B)) == 0
    assert np.array_equal(np.union1d(A, B), np.arange(768))
    return A, B


# ----------------------------------------------------------------------------- profiles (float64)
def role64(G, rows, S):
    g = G[rows][:, S].astype(np.float64)
    s = np.abs(g).sum(1)
    r = np.concatenate([np.clip(g, 0, None), np.clip(-g, 0, None)], 1)
    ok = s > 0
    r[ok] /= s[ok, None]
    r[~ok] = np.nan
    return r


def rep_cos64(E, rows, S):
    e = E[rows][:, S].astype(np.float64)
    n = np.sqrt((e * e).sum(1))
    ok = n > 0
    e[ok] /= n[ok, None]
    e[~ok] = np.nan
    return e


def rep_tv64(E, rows, S):
    e = E[rows][:, S].astype(np.float64)
    s = e.sum(1)
    ok = s > 0
    e[ok] /= s[ok, None]
    e[~ok] = np.nan
    return e


def d_l1half(a, b):
    return 0.5 * np.abs(a - b).sum(1)


def d_cos(a, b):
    return 1.0 - (a * b).sum(1)


PROFILES = {"role": (role64, d_l1half), "rcos": (rep_cos64, d_cos), "rtv": (rep_tv64, d_l1half)}


def profile_all_f32(M, S, kind, ch=65536):
    """float32 copy (for search) of float64-normalized profiles for all rows; returns tensor, bad-mask."""
    fn = PROFILES[kind][0]
    n = M.shape[0]
    width = 2 * len(S) if kind == "role" else len(S)
    out = np.empty((n, width), np.float32)
    bad = np.zeros(n, bool)
    for i in range(0, n, ch):
        rows = np.arange(i, min(n, i + ch))
        p = fn(M, rows, S)
        b = np.isnan(p[:, 0])
        p[b] = 0.0
        out[rows] = p
        bad[rows] = b
    return torch.from_numpy(out), torch.from_numpy(bad)


def pair_dist(Mq, Mt, qrows, trows, S, kind, ch=100000):
    fn, dfn = PROFILES[kind]
    out = np.empty(len(qrows))
    for i in range(0, len(qrows), ch):
        out[i:i + ch] = dfn(fn(Mq, qrows[i:i + ch], S), fn(Mt, trows[i:i + ch], S))
    return out


# ----------------------------------------------------------------------------- search
def search(Qt, Xt, bad, metric, k=TOPK, hist_rows=None):
    """Exhaustive search, float32 screen -> top-k candidate indices per query.
    metric 'l1': 0.5*L1; 'cos': 1-dot (rows pre-normalized).  Optionally accumulate a histogram of
    all distances for query rows hist_rows (bool mask over queries) against all non-bad targets."""
    q = Qt.shape[0]
    idx = np.empty((q, k), np.int64)
    hist = torch.zeros(NBINS, dtype=torch.float64) if hist_rows is not None else None
    good = ~bad
    anybad = bool(bad.any())
    for i in range(0, q, QCH):
        qq = Qt[i:i + QCH]
        if metric == "l1":
            d = torch.cdist(qq, Xt, p=1).mul_(0.5)
        else:
            d = torch.mm(qq, Xt.T).neg_().add_(1.0)
        if hist is not None:
            hr = torch.from_numpy(hist_rows[i:i + QCH])
            if hr.any():
                dd = d[hr][:, good] if anybad else d[hr]
                hist += torch.histc(dd.clamp_(0.0, 1.0), bins=NBINS, min=0.0, max=1.0).double()
        if anybad:
            d[:, bad] = float("inf")
        idx[i:i + QCH] = torch.topk(d, k, dim=1, largest=False).indices.numpy()
    return idx, hist


def full_hist(Qt, Xt, bad, metric):
    _, h = search(Qt, Xt, bad, metric, k=1, hist_rows=np.ones(Qt.shape[0], bool))
    return h


def refine(Mq, Mt, qrows, cand, S, kind):
    """Exact float64 argmin among the top-k float32 candidates; ties -> lowest index."""
    q, k = cand.shape
    d = pair_dist(Mq, Mt, np.repeat(qrows, k), cand.ravel(), S, kind).reshape(q, k)
    d = np.where(np.isnan(d), np.inf, d)
    best = np.empty(q, np.int64)
    gap = np.empty(q)
    for j in range(q):
        o = np.lexsort((cand[j], d[j]))
        best[j] = cand[j, o[0]]
        gap[j] = d[j, o[1]] - d[j, o[0]]
    return best, gap


def hist_quantile(h, q):
    c = np.cumsum(h.numpy())
    c /= c[-1]
    b = int(np.searchsorted(c, q))
    return (b + 1) / NBINS  # upper edge of bin: d <= this covers >= q of pairs


# ----------------------------------------------------------------------------- samples
def draw_samples(mass, valid, rng):
    n = len(mass)
    p = mass.copy()
    draws = rng.choice(n, size=NSAMP, replace=True, p=p / p.sum())
    ms = np.unique(draws)
    us = np.sort(rng.choice(n, size=NSAMP, replace=False))
    info = {"mass_draws": NSAMP, "mass_unique": int(len(ms)), "uniform": NSAMP,
            "mass_invalid_dropped": int((~valid[ms]).sum()), "uniform_invalid_dropped": int((~valid[us]).sum()),
            "mass_sample_mass_share": float(mass[ms].sum())}
    return ms[valid[ms]], us[valid[us]], info


def amounts(G, ch=65536):
    a = np.empty(G.shape[0])
    for i in range(0, G.shape[0], ch):
        a[i:i + ch] = np.abs(G[i:i + ch].astype(np.float64)).mean(1)
    return a


def defined_on(M, S, ch=65536, absval=True):
    ok = np.empty(M.shape[0], bool)
    for i in range(0, M.shape[0], ch):
        x = M[i:i + ch][:, S].astype(np.float64)
        ok[i:i + ch] = (np.abs(x) if absval else x).sum(1) > 0
    return ok


# ----------------------------------------------------------------------------- stats
def qs(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"n": 0}
    return {"n": int(len(x)), "q25": float(np.quantile(x, .25)), "median": float(np.median(x)),
            "q75": float(np.quantile(x, .75)), "mean": float(x.mean())}


def mw(x, m):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    return float((m[ok] * x[ok]).sum() / m[ok].sum()) if ok.any() else float("nan")


def frac(b, m=None):
    b = np.asarray(b)
    return {"frac": float(b.mean()), "mass_frac": float((m * b).sum() / m.sum()) if m is not None else None}


def cell_stats(df, split, cands, rand_med, thr, has_rep=True):
    """df: per-unit rows for the sample; split suffix 'AB' or 'BA'; thr: all-pairs closest-1% d_R thresholds."""
    m = df["mass"].to_numpy()
    s = {"n_units": int(len(df))}
    H = lambda X: df[f"{split}_dFH_{X}"].to_numpy()
    Fv = lambda X: df[f"{split}_dFF_{X}"].to_numpy()
    s["dFH"] = {X: {**qs(H(X)), "mass_weighted_mean": mw(H(X), m)} for X in cands + ["rand"]}
    s["dFF"] = {X: {**qs(Fv(X)), "mass_weighted_mean": mw(Fv(X), m)} for X in cands + ["rand"]}
    s["selection_optimism"] = {X: float(np.nanmedian(H(X) - Fv(X))) for X in cands}
    s["differs_from_A"] = {X: frac(df[f"{split}_{X}"].to_numpy() != df["unit"].to_numpy(), m) for X in cands if X != "A"}
    s["fail_kappa"] = {X: frac(H(X) > KAPPA, m) for X in cands + ["rand"]}
    s["worse_than_C"] = {X: {f"gt{t}": frac(H(X) - H("C") > t, m) for t in (0.1, 0.2)} for X in cands if X != "C"}
    s["A_better_than_C_heldout"] = frac(H("A") < H("C"), m)
    s["median_gap_vs_C"] = {X: float(np.nanmedian(H(X) - H("C"))) for X in cands if X != "C"}
    s["as_bad_as_random"] = {X: frac(H(X) > rand_med, m) for X in cands}
    s["undefined_heldout"] = {X: int(np.isnan(H(X)).sum()) for X in cands}
    if has_rep:
        rr = {}
        for X in cands:
            for v in ("rcos", "rtv"):
                for half in ("F", "H"):
                    rr[f"{X}_{v}_{half}"] = qs(df[f"{split}_{v}{half}_{X}"].to_numpy())
        s["dR"] = rr
        lsad = {}
        for v, B in (("rcos", "Bcos"), ("rtv", "Btv")):
            for half in ("H", "F"):
                close = df[f"{split}_{v}{half}_{B}"].to_numpy() <= thr[f"{v}{half}"]
                bad = H(B) > KAPPA
                lsad[f"{B}_{v}{half}"] = {"close1pct": frac(close, m), "close1pct_and_dFH_gt_kappa": frac(close & bad, m),
                                          "P(dFH>kappa | close1pct)": float(bad[close].mean()) if close.any() else None}
            # A pair
            for half in ("H", "F"):
                close = df[f"{split}_{v}{half}_A"].to_numpy() <= thr[f"{v}{half}"]
                bad = H("A") > KAPPA
                lsad[f"A_{v}{half}"] = {"close1pct": frac(close, m), "close1pct_and_dFH_gt_kappa": frac(close & bad, m),
                                        "P(dFH>kappa | close1pct)": float(bad[close].mean()) if close.any() else None}
        s["looks_similar_acts_different"] = lsad
        sp = {}
        for v in ("rcos", "rtv"):
            for X in ("A", "Bcos" if v == "rcos" else "Btv"):
                x, y = df[f"{split}_{v}H_{X}"].to_numpy(), H(X)
                ok = np.isfinite(x) & np.isfinite(y)
                sp[f"{X}_{v}H_vs_dFH"] = float(spearmanr(x[ok], y[ok]).statistic)
            # across all candidate pairs pooled
        s["spearman"] = sp
    return s


# ----------------------------------------------------------------------------- activation cell
def load_act(pair, lens):
    t0 = time.time()
    Gb = load_npy_checked(act_paths(pair, "base", lens)[0])
    Gs = load_npy_checked(act_paths(pair, "sft", lens)[0])
    Eb = load_npy_checked(act_paths(pair, "base", lens)[1])
    Es = load_npy_checked(act_paths(pair, "sft", lens)[1])
    assert Gb.shape == Gs.shape == Eb.shape == Es.shape and Gb.shape[1] == 768
    if (Eb < 0).any() or (Es < 0).any():
        raise RuntimeError("negative representation energy")
    axb = np.load(AXES / f"{pair}__base__{lens}.npz")
    axs = np.load(AXES / f"{pair}__sft__{lens}.npz")
    ids = axb["activation_atom_ids"]
    assert np.array_equal(ids, axs["activation_atom_ids"]) and len(ids) == Gb.shape[0]
    log(f"loaded {pair} {lens} shape {Gb.shape} in {time.time()-t0:.0f}s")
    return Gb, Gs, Eb, Es, ids, axb


def run_split(Gb, Gs, Eb, Es, F, H, qrows, unif_mask, rng, has_rep=True, tag=""):
    """Returns dict of per-query arrays + all-pairs thresholds + global random reference."""
    n = Gs.shape[0]
    res = {}
    t0 = time.time()
    # C: function-nearest on F
    Xt, bad = profile_all_f32(Gs, F, "role")
    Q = role64(Gb, qrows, F)
    assert not np.isnan(Q).any()
    cand, _ = search(torch.from_numpy(Q.astype(np.float32)), Xt, bad, "l1")
    res["C"], res["C_gap"] = refine(Gb, Gs, qrows, cand, F, "role")
    res["C_cand"] = cand
    res["n_sft_role_undef_F"] = int(bad.sum())
    del Xt
    log(f"{tag} C search {time.time()-t0:.0f}s")
    thr = {}
    if has_rep:
        for kind, metric, B in (("rcos", "cos", "Bcos"), ("rtv", "l1", "Btv")):
            t1 = time.time()
            fn = PROFILES[kind][0]
            Xt, bad = profile_all_f32(Es, F, kind)
            Q = fn(Eb, qrows, F)
            assert not np.isnan(Q).any()
            cand, h = search(torch.from_numpy(Q.astype(np.float32)), Xt, bad, metric, hist_rows=unif_mask)
            res[B], res[B + "_gap"] = refine(Eb, Es, qrows, cand, F, kind)
            res[B + "_cand"] = cand
            thr[kind + "F"] = hist_quantile(h, 0.01)
            del Xt
            # all-pairs histogram on H (uniform queries x all SFT)
            Xt, bad = profile_all_f32(Es, H, kind)
            Qu = fn(Eb, qrows[unif_mask], H)
            h = full_hist(torch.from_numpy(Qu.astype(np.float32)), Xt, bad, metric)
            thr[kind + "H"] = hist_quantile(h, 0.01)
            thr[kind + "H_median"] = hist_quantile(h, 0.5)
            del Xt
            log(f"{tag} {B} search+hist {time.time()-t1:.0f}s thr={thr}")
    # random partner per query (uniform over SFT rows, != own row)
    rp = rng.integers(0, n - 1, size=len(qrows))
    rp = rp + (rp >= qrows)
    res["rand"] = rp
    # global random reference pairs (uniform Base x uniform SFT, r != s)
    gu = rng.integers(0, n, size=NRAND_GLOBAL)
    gv = rng.integers(0, n - 1, size=NRAND_GLOBAL)
    gv = gv + (gv >= gu)
    gd = pair_dist(Gb, Gs, gu, gv, H, "role")
    res["global_rand_dFH"] = qs(gd)
    res["global_rand_dFH"]["frac_undefined"] = float(np.isnan(gd).mean())
    gdF = pair_dist(Gb, Gs, gu, gv, F, "role")
    res["global_rand_dFF"] = qs(gdF)
    res["thr"] = thr
    log(f"{tag} split done {time.time()-t0:.0f}s; global random dFH median {res['global_rand_dFH']['median']:.4f}")
    return res


def eval_pairs(Gb, Gs, Eb, Es, F, H, qrows, trows, has_rep=True):
    out = {"dFF": pair_dist(Gb, Gs, qrows, trows, F, "role"), "dFH": pair_dist(Gb, Gs, qrows, trows, H, "role")}
    if has_rep:
        for kind in ("rcos", "rtv"):
            out[kind + "F"] = pair_dist(Eb, Es, qrows, trows, F, kind)
            out[kind + "H"] = pair_dist(Eb, Es, qrows, trows, H, kind)
    return out


def do_cell(pair, lens, kind="act"):
    t_start = time.time()
    has_rep = kind == "act"
    if kind == "act":
        Gb, Gs, Eb, Es, ids, axb = load_act(pair, lens)
        cell = f"{pair}__{lens}"
    else:
        Gb = load_npy_checked(W16 / f"{pair}__{lens}/base/weight_effects_atom_by_item_coarse16_contiguous_f32.npy")
        Gs = load_npy_checked(W16 / f"{pair}__{lens}/sft/weight_effects_atom_by_item_coarse16_contiguous_f32.npy")
        assert Gb.shape == Gs.shape
        Eb = Es = None
        ids = np.array([f"coarse16/{i}" for i in range(Gb.shape[0])])
        cell = f"{pair}__{lens}__weight_coarse16"
    od = OUT / cell
    os.makedirs(od, exist_ok=True)
    A_items, B_items = halves(pair)
    a = amounts(Gb)
    mass = a / a.sum()
    meta = {"cell": cell, "n_units": int(Gb.shape[0]), "seed": SEED, "kappa": KAPPA, "topk": TOPK,
            "threads": THREADS}
    if kind == "act":
        meta["mass_check_max_rel_diff_vs_axes"] = float(np.max(np.abs(mass - axb["activation_masses"]) /
                                                               np.maximum(axb["activation_masses"], 1e-300)))
    # validity: role defined on both halves; representation defined on both halves
    vb = defined_on(Gb, A_items) & defined_on(Gb, B_items)
    if has_rep:
        vb &= defined_on(Eb, A_items, absval=False) & defined_on(Eb, B_items, absval=False)
    meta["base_units_invalid"] = int((~vb).sum())
    rng = np.random.default_rng(SEED)
    ms, us, sinfo = draw_samples(mass, vb, rng)
    if kind != "act":
        us = np.array([], np.int64)
    meta["samples"] = sinfo
    qrows = np.union1d(ms, us)
    unif_mask = np.isin(qrows, us)
    log(f"{cell}: {len(ms)} mass-sample units, {len(us)} uniform, {len(qrows)} queries")
    df = pd.DataFrame({"unit": qrows, "atom_id": ids[qrows], "mass": mass[qrows],
                       "in_mass_sample": np.isin(qrows, ms), "in_uniform_sample": unif_mask})
    splits = {"AB": (A_items, B_items), "BA": (B_items, A_items)}
    stats = {"meta": meta, "splits": {}}
    cands = ["A", "Bcos", "Btv", "C"] if has_rep else ["A", "C"]
    for sname, (F, H) in splits.items():
        rng_s = np.random.default_rng([SEED, 1 if sname == "AB" else 2])
        res = run_split(Gb, Gs, Eb, Es, F, H, qrows, unif_mask, rng_s, has_rep=has_rep, tag=f"{cell}/{sname}")
        res["A"] = qrows.copy()
        for X in cands + ["rand"]:
            df[f"{sname}_{X}"] = res[X]
            ev = eval_pairs(Gb, Gs, Eb, Es, F, H, qrows, res[X], has_rep=has_rep)
            for k, v in ev.items():
                df[f"{sname}_{k}_{X}"] = v
        for X in [c for c in cands if c != "A"]:
            df[f"{sname}_{X}_gap"] = res[X + "_gap"]
        rand_med = res["global_rand_dFH"]["median"]
        ss = {"F_half": "A" if sname == "AB" else "B", "global_random": {"dFH": res["global_rand_dFH"], "dFF": res["global_rand_dFF"]},
              "all_pairs_dR_closest1pct_threshold": res["thr"]}
        if has_rep:
            ss["n_sft_role_undef_F"] = res["n_sft_role_undef_F"]
        for samp, mask in (("mass", df["in_mass_sample"].to_numpy()), ("uniform", df["in_uniform_sample"].to_numpy())):
            if mask.sum() == 0:
                continue
            ss[samp] = cell_stats(df[mask], sname, cands, rand_med, res["thr"], has_rep=has_rep)
        stats["splits"][sname] = ss
        np.savez_compressed(od / f"candidates_{sname}.npz", qrows=qrows,
                            **{f"{X}_top{TOPK}": res[X + "_cand"] for X in cands if X != "A"})
    df.to_parquet(od / "units.parquet", index=False)
    meta["runtime_s"] = time.time() - t_start
    json.dump(stats, open(od / "stats.json", "w"), indent=1)
    log(f"{cell} done in {meta['runtime_s']:.0f}s")


# ----------------------------------------------------------------------------- validation
def do_validate(pair, lens, n=50):
    """Compare float32-screen + float64-refine search against float64 numpy brute force."""
    Gb, Gs, Eb, Es, ids, axb = load_act(pair, lens)
    A_items, B_items = halves(pair)
    F, H = A_items, B_items
    a = amounts(Gb)
    mass = a / a.sum()
    rng = np.random.default_rng(SEED)
    vb = defined_on(Gb, A_items) & defined_on(Gb, B_items)
    ms, us, _ = draw_samples(mass, vb, rng)
    q = np.sort(np.concatenate([ms[:n // 2], us[:n - n // 2]]))
    res = {}
    for kind, metric, M_b, M_s in (("role", "l1", Gb, Gs), ("rcos", "cos", Eb, Es), ("rtv", "l1", Eb, Es)):
        t0 = time.time()
        fn, dfn = PROFILES[kind]
        Xt, bad = profile_all_f32(M_s, F, kind)
        Q = fn(M_b, q, F)
        cand, _ = search(torch.from_numpy(Q.astype(np.float32)), Xt, bad, metric)
        best, gap = refine(M_b, M_s, q, cand, F, kind)
        t_fast = time.time() - t0
        del Xt
        # brute force float64 numpy
        t0 = time.time()
        X64 = np.empty((M_s.shape[0], Q.shape[1]))
        for i in range(0, M_s.shape[0], 65536):
            X64[i:i + 65536] = fn(M_s, np.arange(i, min(M_s.shape[0], i + 65536)), F)
        bf = np.empty(len(q), np.int64)
        bfd = np.empty(len(q))
        for j in range(len(q)):
            d = dfn(X64, np.broadcast_to(Q[j], X64.shape)) if kind != "rcos" else 1.0 - X64 @ Q[j]
            d = np.where(np.isnan(d), np.inf, d)
            bf[j] = int(np.argmin(d))
            bfd[j] = d[bf[j]]
        t_bf = time.time() - t0
        fast_d = pair_dist(M_b, M_s, q, best, F, kind)
        res[kind] = {"n": len(q), "argmin_agree": int((bf == best).sum()),
                     "max_abs_dist_diff": float(np.max(np.abs(fast_d - bfd))),
                     "min_gap_top2": float(gap.min()), "t_fast_s": t_fast, "t_bruteforce_s": t_bf}
        log("validate", kind, res[kind])
        del X64
    os.makedirs(OUT / "validation", exist_ok=True)
    json.dump(res, open(OUT / "validation" / f"{pair}__{lens}.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validate", "act", "weight"])
    ap.add_argument("pair", choices=["E4_OLMO_7B_BASE_TO_SFT", "E4_TULU_8B_BASE_TO_SFT"])
    ap.add_argument("lens", choices=["general", "instruction"])
    ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    if a.mode == "validate":
        do_validate(a.pair, a.lens, a.n)
    else:
        do_cell(a.pair, a.lens, a.mode)
