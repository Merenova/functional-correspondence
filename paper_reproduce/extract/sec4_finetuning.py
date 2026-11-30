"""Extract for Section 4 (fine-tuning keeps locations, not roles) and Figures 2, 3 and 4.

Writes data/sec4_finetuning/:
  mass_decomposition.json  Figure 2, Sections 4.1 and 4.3: for each of the 8 settings and each tolerance rung,
                           the transported mass T of the coupling split into same-location and relocated mass;
                           the reporting tolerance kappa* = argmin |T - 1/2| over the grid.
  same_location_roles.json Figure 3, Section 4.2, Appendix E.1: role distance on the held-out item half from each
                           mass-sampled Base activation unit to the SFT unit at the same location and at a random
                           other location (measure_same_location_roles.py, split AB).
  similarity_nearest.json  Section 4.2, Appendix E.1: how often the activation-profile-, weight- and CKA-nearest SFT
                           unit is the same-location unit; median similarities of same-location pairs; rank
                           correlations of activation-profile and weight change with role distance.
  exact_role_check.json    Appendix E.1: exact against first-order same-location role distances (48 units per setting).
  sft_trajectory.json      Figure 4, Section 4.2: Base -> OLMo SFT checkpoint couplings (Instruction lens,
                           activations, tolerance 0.6): same-location / relocated / unmatched mass, identity
                           capacity, and role distances at the same and at different locations.
  resampling.json          Section 4.2: change of same-location role distance K(r) = TV(Base role, SFT role)
                           when both roles are recomputed on bootstrap-reweighted items (3 replicates).
  head_16_14.json          Section 4.2: attention head 16/14 in the OLMo Instruction activation coupling.
  half_items.json          Section 4.3: weight relocation share when the coupling is refit on either half of the items.
  planted_noise.json       Section 4.3: wrong-target share of matched mass in the planted-at-scale test.
  setup.json               Section 4 intro: components per level, fitting items, intervention items.

Same location (Figure 2): for activations, the same unit; for weight groups, the same tied block (same layer,
same coordinate set, same tied family gate/up/down | q/k | v/o), since removing the up, gate or down slices of
the same MLP channels removes the same channels. Relocated mass R = T - same-location mass; unmatched = 1 - T
(both endpoint masses sum to one).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1]))

import pandas as pd  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402

from common import DATA, coupling_rung, results_root, write_json  # noqa: E402
from functional_correspondence.target_sets import select_kappa_star  # noqa: E402

OUT = DATA / "sec4_finetuning"
EDGE = {"OLMo": "E4_OLMO_7B_BASE_TO_SFT", "Tulu": "E4_TULU_8B_BASE_TO_SFT"}
CELLS = [(lin, lens, lev) for lin in ("OLMo", "Tulu") for lens in ("general", "instruction")
         for lev in ("weight", "activation")]
GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
TIE_FAMILY = {"gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp", "q_proj": "qk", "k_proj": "qk",
              "v_proj": "vo", "o_proj": "vo"}
N_ITEMS = 768
CHECKPOINTS = ["1k", "5k", "10k", "21k", "32k", "Final"]
TRAJECTORY_KAPPA = 0.6
PLANTED_RUNS = ("A_gauss", "B_gauss", "B_bootgauss", "A_gauss_amtclean", "A_gauss_amtreal")
PLANTED_KAPPA = 0.65
SEED = 20260925  # resampling seed of the reliability analysis


def fs(x) -> float:
    return math.fsum(np.asarray(x, dtype=np.float64).tolist())


# ---------------------------------------------------------------- couplings and unit identities
def coupling_path(lineage: str, lens: str, level: str, kappa: float) -> Path:
    """The coupling at one rung: the certified one, or where the run stopped without a certificate, the kept one."""
    cell = f"{lineage}_{lens}_activation" if level == "activation" else f"{EDGE[lineage]}__{lens}"
    return results_root() / coupling_rung(level, cell, kappa)["coupling"]


def load_coupling(path: Path):
    with np.load(path, allow_pickle=False) as z:
        n = tuple(int(x) for x in z["shape"].tolist())
        rows = np.asarray(z["rows"], dtype=np.int64)
        cols = np.asarray(z["columns"], dtype=np.int64)
        vals = np.asarray(z["values"], dtype=np.float64)
    assert n[0] == n[1] and not np.any(vals < 0), path
    return n[0], rows, cols, vals


def tied_block_keys(edge: str) -> np.ndarray:
    """Weight group -> tied block id (same layer, tied family and coordinate set)."""
    path = results_root() / "results/sec6_rollback/raw_change/prepass" / edge / "weight_group_stats.npz"
    with np.load(path, allow_pickle=False) as z:
        cls = np.asarray(z["group_class"]).astype(str)
        layer = np.asarray(z["group_layer"], dtype=np.int64)
        coords = np.asarray(z["group_coordinates"], dtype=np.int64)
    keys: dict = {}
    key = np.empty(cls.size, dtype=np.int64)
    for g in range(cls.size):
        key[g] = keys.setdefault((int(layer[g]), TIE_FAMILY[cls[g]], coords[g].tobytes()), len(keys))
    return key


def activation_unit_ids(edge: str) -> np.ndarray:
    path = results_root() / "results/sec6_rollback/raw_change/prepass" / edge / "activation_energy.npz"
    with np.load(path, allow_pickle=False) as z:
        return np.asarray(z["atom_ids"]).astype(str)


def decompose(rows, cols, vals, key) -> dict:
    """T = same-location + relocated (float64, math.fsum), as in the identity-equivalent decomposition."""
    T = fs(vals)
    same = key[rows] == key[cols]
    out = {"T": T, "same_unit": fs(vals[rows == cols]), "same_location": fs(vals[same]), "relocated": fs(vals[~same])}
    assert abs(T - (out["same_location"] + out["relocated"])) <= 1e-15
    return out


def mass_decomposition() -> dict:
    cells = []
    for lineage, lens, level in CELLS:
        edge = EDGE[lineage]
        path = {}
        key = tied_block_keys(edge) if level == "weight" else None
        n = None
        for k in GRID:
            n_k, rows, cols, vals = load_coupling(coupling_path(lineage, lens, level, k))
            n = n or n_k
            assert n_k == n
            path[f"{k:.1f}"] = decompose(rows, cols, vals, key if key is not None else np.arange(n, dtype=np.int64))
        kstar = select_kappa_star({k: path[f"{k:.1f}"]["T"] for k in GRID})
        d = path[f"{kstar:.1f}"]
        cells.append({"label": f"{lineage}_{lens}_{level}", "lineage": lineage, "lens": lens, "level": level,
                      "n_components": n, "kappa_star": kstar, "path": path,
                      "at_kappa_star": {"T": d["T"], "same_location": d["same_location"], "relocated": d["relocated"],
                                        "unmatched": 1.0 - d["T"], "same_location_share": d["same_location"] / d["T"],
                                        "relocated_share": d["relocated"] / d["T"]}})
        print(cells[-1]["label"], kstar, {k: round(v, 4) for k, v in cells[-1]["at_kappa_star"].items()}, flush=True)
    return {"grid": list(GRID), "cells": cells}


# ---------------------------------------------------------------- same-location roles (Figure 3)
SAME_LOCATION = "results/sec4_finetuning/same_location_roles"
LINEAGE_NAME = {"OLMo": "OLMo", "Tulu": "Tülu"}
SPLIT = "AB"  # F = half A (nearest-unit search), H = half B (role distances of Figure 3)


def mass_sample(lineage: str, lens: str) -> pd.DataFrame:
    """The mass-proportional sample of Base activation units (unique units of 2,000 draws)."""
    u = pd.read_parquet(results_root() / SAME_LOCATION / f"{EDGE[lineage]}__{lens}/units.parquet")
    return u[u.in_mass_sample].reset_index(drop=True)


def same_location_roles() -> dict:
    cells = {}
    for lineage in ("OLMo", "Tulu"):
        for lens in ("general", "instruction"):
            m = mass_sample(lineage, lens)
            st = json.loads((results_root() / SAME_LOCATION / f"{EDGE[lineage]}__{lens}/stats.json").read_text())
            a, r = m[f"{SPLIT}_dFH_A"].to_numpy(), m[f"{SPLIT}_dFH_rand"].to_numpy()
            cells[f"{LINEAGE_NAME[lineage]}/{lens}"] = {
                "n_draws": st["meta"]["samples"]["mass_draws"], "n_units": int(len(a)),
                "same_location": a.tolist(), "random_location": r.tolist(),
                "same_location_median": float(np.median(a)), "random_location_median": float(np.median(r)),
                "same_location_above_tolerance": float((a > 0.6).mean())}
    return {"split": SPLIT, "kappa": 0.6, "cells": cells}


def partial_spearman(x, y, covs):
    X = np.c_[np.ones(len(x))] if not covs else np.c_[np.ones(len(x)), *[rankdata(c) for c in covs]]
    res = lambda v: rankdata(v) - X @ np.linalg.lstsq(X, rankdata(v), rcond=None)[0]
    return float(np.corrcoef(res(x), res(y))[0, 1])


def qd(v, qs=(0.05, 0.25, 0.5, 0.75, 0.95)):
    return {f"q{int(round(q * 100)):02d}": float(np.quantile(v, q)) for q in qs}


def similarity_nearest() -> dict:
    """Nearest SFT unit by activation profile, weights and CKA, and change-vs-role rank correlations."""
    root = results_root() / SAME_LOCATION
    cells, cka_hits, cka_n = {}, 0, 0
    for lineage in ("OLMo", "Tulu"):
        for lens in ("general", "instruction"):
            c = f"{EDGE[lineage]}__{lens}"
            m = mass_sample(lineage, lens)
            w = pd.read_parquet(root / f"weight_nearest/{c}__eval.parquet")
            assert len(w) == len(m) and set(w.unit) == set(m.unit)
            m = m.merge(w[["unit", "cosA", "layer", "kind", "Bsame", "Bx"]], on="unit", validate="1:1")
            st = json.loads((root / c / "stats.json").read_text())
            ck = pd.read_parquet(root / f"cka_nearest/{c}.parquet")
            cka_hits += int((ck.B_cka == ck.unit).sum()); cka_n += len(ck)
            is_head = (m.kind == "attention_head").to_numpy().astype(float)
            wch = 1.0 - m.cosA.to_numpy()
            e = {"n_units": int(len(m)), "n_heads": int(is_head.sum())}
            for s in ("AB", "BA"):
                y = m[f"{s}_dFH_A"].to_numpy(); xr = m[f"{s}_rcosH_A"].to_numpy(); yr = m[f"{s}_dFH_rand"].to_numpy()
                g = st["splits"][s]
                thr = g["all_pairs_dR_closest1pct_threshold"]
                e[s] = {
                    "dFH_A": {**qd(y), "mean": float(y.mean()), "frac_gt_kappa": float((y > 0.6).mean()),
                              "frac_gt_global_random_median": float((y > g["global_random"]["dFH"]["median"]).mean())},
                    "dFH_rand_sample_matched": {**qd(yr), "mean": float(yr.mean()), "frac_gt_kappa": float((yr > 0.6).mean())},
                    "global_random_dFH_median": g["global_random"]["dFH"]["median"],
                    "rep_change_1mcos_A": qd(xr),
                    "rep_cos_A_median": float(1 - np.median(xr)),
                    "all_pairs_rep_change_median": thr["rcosH_median"],
                    "all_pairs_rep_change_closest1pct_threshold": thr["rcosH"],
                    "frac_A_rep_in_closest1pct_of_all_pairs": float((xr <= thr["rcosH"]).mean()),
                    "spearman_rep_change_vs_dFH_A": float(spearmanr(xr, y).statistic),
                    "partial_spearman_rep_change_given_mass_layer": partial_spearman(xr, y, [m.mass, m.layer]),
                    "partial_spearman_rep_change_given_mass_layer_head": partial_spearman(xr, y, [m.mass, m.layer, is_head]),
                    "spearman_weight_change_vs_dFH_A": float(spearmanr(wch, y).statistic),
                    "partial_spearman_weight_change_given_mass_layer": partial_spearman(wch, y, [m.mass, m.layer]),
                    "partial_spearman_weight_change_given_mass_layer_head": partial_spearman(wch, y, [m.mass, m.layer, is_head]),
                    "baseline_picks_A": {"rep_cos_nearest_Bcos": float((m[f"{s}_Bcos"] == m[f"{s}_A"]).mean()),
                                         "rep_tv_nearest_Btv": float((m[f"{s}_Btv"] == m[f"{s}_A"]).mean()),
                                         "function_nearest_C_on_F": float((m[f"{s}_C"] == m[f"{s}_A"]).mean())},
                }
            e["weight_change_1mcos_A"] = qd(wch)
            e["weight_cos_A_median"] = float(1 - np.median(wch))
            e["weight_nearest_is_A_same_layer"] = float((m.Bsame == m.unit).mean())
            e["weight_nearest_is_A_any_layer"] = float((m.Bx == m.unit).mean())
            e["cka"] = {"n_sources": int(len(ck)), "B_cka_is_A": int((ck.B_cka == ck.unit).sum()),
                        "median_cka_A": float(ck.cka_A.median())}
            cells[f"{LINEAGE_NAME[lineage]}/{lens}"] = e
            print("similarity", c, e["weight_nearest_is_A_any_layer"], e["AB"]["baseline_picks_A"]["rep_cos_nearest_Bcos"], flush=True)
    return {"kappa": 0.6, "cells": cells, "cka_all": {"n_sources": cka_n, "B_cka_is_A": cka_hits}}


def exact_role_check() -> dict:
    """Appendix E.1: exact single-unit removal vs first order, from the scores of score_exact_role_check.py."""
    root = results_root() / "results/sec4_finetuning/exact_role_check"
    s = json.loads((root / "summary.json").read_text())
    plan = json.loads((root / "plan.json").read_text())
    pooled = {t: {k: v[k] for k in ("n", "bias_mean", "bias_ci95")} for t, v in s["pooled_by_type"].items()}
    cells = {}
    for c, cs in s["cells"].items():
        p = cs["population"]["mass"]
        share = plan["cells"][c]["share_mass"]
        cells[c] = {"n_units": cs["n_units"],
                    "head_share_of_mass_sample": sum(v for k, v in share.items() if k.startswith("attention_head")),
                    "first_order_median": p["fo384_median_population"],
                    "exact_median_difference_estimator": p["exact384_median_adjusted"]["est"],
                    "exact_median_model_assisted": p["smearing_exact384"]["median"]["est"]}
    return {"n_items": 64, "exact_minus_first_order_by_type": pooled, "cells": cells}


# ---------------------------------------------------------------- SFT trajectory
def weighted_median(x: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, 0.5 * c[-1])])


def sft_trajectory() -> dict:
    out = {}
    for label in CHECKPOINTS:
        d = results_root() / "results/sec4_finetuning/checkpoint_trajectory/couplings" / f"Base__{label}"
        with np.load(d / "edges.npz") as e:
            r, c = e["rows"].astype(np.int64), e["cols"].astype(np.int64)
            M0, M1, n, m = e["M0"], e["M1"], int(e["n"]), int(e["m"])  # noqa: F841
        x = np.load(d / "coupling.npz")["x"]
        T = float(x.sum())
        same = float(x[r == c].sum())
        rs = np.bincount(r, weights=x, minlength=n)
        C = float(np.minimum(M0, M1).sum())
        with np.load(d / "same_locus.npz") as z:
            both, k_same, k_off, ra, rb = z["both"], z["k_same"], z["k_off"], z["ra"], z["rb"]
        w_same = 0.5 * (M0[both] + M1[both])
        q_same = np.quantile(k_same, [.25, .5, .75]).tolist()
        out[label] = {
            "T": T, "same_location": same, "relocated": T - same, "unmatched": float(M0.sum() - rs.sum()),
            "identity_capacity": C, "relocated_share": (T - same) / T,
            "role_distance_same_location": {"median": float(np.median(k_same)), "mass_weighted_median": weighted_median(k_same, w_same),
                                            "q25": q_same[0], "q75": q_same[2], "n_units": int(both.size)},
            "role_distance_different_location": {"median": float(np.median(k_off)),
                                                 "mass_weighted_median": weighted_median(k_off, 0.5 * (M0[ra] + M1[rb])),
                                                 "n_pairs": int(k_off.size)}}
        print("trajectory", label, round(T, 4), round(T - same, 4), round(out[label]["role_distance_same_location"]["median"], 4), flush=True)
    return {"kappa": TRAJECTORY_KAPPA, "lens": "instruction", "level": "activation", "checkpoints": CHECKPOINTS, "base_to": out}


# ---------------------------------------------------------------- role-distance resampling
def bank_paths(lineage: str, lens: str, level: str) -> dict:
    root, edge = results_root() / "results/method", EDGE[lineage]
    if level == "activation":
        return {s: root / f"effect_banks/{edge}__{s}__{lens}/activation_effects_atom_by_item_f32.npy" for s in ("base", "sft")}
    return {s: root / f"weight_groups/effect_banks/{edge}__{lens}/{s}/weight_effects_atom_by_item_coarse16_contiguous_f32.npy"
            for s in ("base", "sft")}


def sub_tv(E0, E1, idx):
    a, b = E0[:, idx], E1[:, idx]
    ta, tb = np.abs(a).sum(1), np.abs(b).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 0.5 * np.abs(a / ta[:, None] - b / tb[:, None]).sum(1)


def boot_pair_tv(E0, E1, idx, counts):
    """K of the same row with Base and SFT roles both computed on the same bootstrap-reweighted items."""
    a, b = E0[:, idx] * counts, E1[:, idx] * counts
    ta, tb = np.abs(a).sum(1), np.abs(b).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 0.5 * np.abs(a / ta[:, None] - b / tb[:, None]).sum(1)


def resampling(chunk: int = 16384) -> dict:
    """Median over components of |K_b(r) - K(r)| per bootstrap replicate, all 768 items.

    Components are those whose role is defined at both endpoints on all items and on both item halves
    (the halves are those of the split-half analysis, seed + 1); the 3 bootstrap count vectors use seed + 2.
    """
    S = np.arange(N_ITEMS)
    perm = np.random.default_rng(SEED + 1).permutation(S)
    A, B = np.sort(perm[: S.size // 2]), np.sort(perm[S.size // 2:])
    brng = np.random.default_rng(SEED + 2)
    counts = [np.bincount(brng.integers(0, S.size, S.size), minlength=S.size).astype(np.float64) for _ in range(3)]
    cells = []
    for lineage, lens, level in CELLS:
        p = bank_paths(lineage, lens, level)
        banks = {s: np.load(p[s], mmap_mode="r", allow_pickle=False) for s in p}
        n = banks["base"].shape[0]
        assert banks["base"].shape == banks["sft"].shape == (n, N_ITEMS) and banks["base"].dtype == np.float32
        KA, KB, Kfull = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
        kboot = np.full((3, n), np.nan)
        for s in range(0, n, chunk):
            sl = slice(s, s + chunk)
            E0 = np.asarray(banks["base"][sl], np.float64)
            E1 = np.asarray(banks["sft"][sl], np.float64)
            KA[sl], KB[sl], Kfull[sl] = sub_tv(E0, E1, A), sub_tv(E0, E1, B), sub_tv(E0, E1, S)
            for b in range(3):
                kboot[b, sl] = boot_pair_tv(E0, E1, S, counts[b])
        ok = np.isfinite(KA) & np.isfinite(KB) & np.isfinite(Kfull) & np.all(np.isfinite(kboot), 0)
        reps = [float(np.median(np.abs(kboot[b, ok] - Kfull[ok]))) for b in range(3)]
        cells.append({"label": f"{lineage}_{lens}_{level}", "n_components": int(ok.sum()),
                      "median_abs_change_by_replicate": reps, "median_role_distance": float(np.median(Kfull[ok]))})
        print("resampling", cells[-1]["label"], [round(v, 4) for v in reps], flush=True)
    return {"n_items": N_ITEMS, "replicates": 3, "cells": cells}


# ---------------------------------------------------------------- head 16/14
def head_16_14(kappa: float) -> dict:
    unit = "native/16/attention_head/14"
    edge = EDGE["OLMo"]
    ids = activation_unit_ids(edge)
    i = int(np.flatnonzero(ids == unit)[0])
    p = bank_paths("OLMo", "instruction", "activation")
    role = {}
    for side in ("base", "sft"):
        e = np.asarray(np.load(p[side], mmap_mode="r", allow_pickle=False)[i], np.float64)
        role[side] = e / np.abs(e).sum(axis=-1, keepdims=True)
    pb, pt = role["base"], role["sft"]
    tv = float(0.5 * np.abs(pb - pt).sum())
    flip = np.sign(pb) != np.sign(pt)
    tv_flip = float(0.5 * np.abs(pt - pb)[flip].sum())
    n, rows, cols, vals = load_coupling(coupling_path("OLMo", "instruction", "activation", kappa))
    assert n == ids.size
    flow = float(vals[(rows == i) & (cols == i)].sum())
    j = int(np.argsort(-np.abs(pt - pb), kind="stable")[0])
    return {"unit": unit, "kappa": kappa, "self_flow": flow, "edges_with_larger_flow": int((vals > flow).sum()),
            "n_edges": int(vals.size), "role_distance": tv, "role_distance_from_sign_flipped_items": tv_flip,
            "sign_flipped_share": tv_flip / tv,
            "largest_change_item": {"item_index": j, "base_role": float(pb[j]), "sft_role": float(pt[j])}}


# ---------------------------------------------------------------- half items
def half_items(dec: dict) -> dict:
    by = {c["label"]: c for c in dec["cells"]}
    out = {}
    for short, lineage in (("tulu", "Tulu"), ("olmo", "OLMo")):
        label = f"{lineage}_instruction_weight"
        key = tied_block_keys(EDGE[lineage])
        rec = {"all": by[label]["path"]["0.6"]}
        for half in ("A", "B"):
            path = results_root() / f"results/sec4_finetuning/half_item_couplings/{short}_{half}/kappa-0.6/pinned_coupling.npz"
            _, rows, cols, vals = load_coupling(path)
            rec[half] = decompose(rows, cols, vals, key)
        out[label] = {s: {"T": d["T"], "relocated_share": d["relocated"] / d["T"]} for s, d in rec.items()}
    return {"kappa": 0.6, "halves": "seeded permutation (20260926) of the 768 items, 384 / 384", "cells": out}


# ---------------------------------------------------------------- planted relations at scale
def planted_noise() -> dict:
    out = {}
    work = results_root() / "results/sec4_finetuning/planted_at_scale"
    for run in PLANTED_RUNS:
        with np.load(work / f"{run}.npz") as z:
            rows, cols, costs, origin = z["rows"].astype(np.int64), z["cols"].astype(np.int64), z["costs"], z["origin"]
        with np.load(work / f"lp_{run}_k{PLANTED_KAPPA}.npz") as lz:
            x_all = np.zeros(rows.size)
            x_all[lz["sel"]] = lz["x"]
        keep = costs < PLANTED_KAPPA
        idx0 = np.flatnonzero(keep)
        rows, cols = rows[keep], cols[keep]
        o = np.lexsort((cols, rows))
        rows, cols, x = rows[o], cols[o], x_all[idx0[o]]
        true_edge = origin[cols] == rows
        T = float(x.sum())
        out[run] = {"T": T, "wrong_target_share": 1.0 - float(x[true_edge].sum()) / T}
    # The noise floor is the range over the variants with per-unit Gaussian role noise and noisy amounts
    # (Appendix: 3.5-12%); A_gauss_amtclean keeps the target amounts exact.
    return {"kappa": PLANTED_KAPPA, "floor_variants": ["A_gauss", "B_gauss", "B_bootgauss", "A_gauss_amtreal"], "runs": out}


# ---------------------------------------------------------------- setup
def setup(dec: dict) -> dict:
    items = {}
    for lineage, lens, level in CELLS:
        for side, p in bank_paths(lineage, lens, level).items():
            items[f"{lineage}_{lens}_{level}_{side}"] = int(np.load(p, mmap_mode="r").shape[1])
    cases = sorted((results_root() / "results/sec5_prediction/target_sets/outcomes").glob("*/cases/*.npz"))
    per_case = [int(np.load(c)["item_ids"].size) for c in cases]
    return {"n_settings": len(dec["cells"]), "n_components": {c["label"]: c["n_components"] for c in dec["cells"]},
            "fitting_items_per_bank": items, "intervention_items_per_e5_case": per_case}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dec = mass_decomposition()
    write_json(OUT / "mass_decomposition.json", dec)
    write_json(OUT / "setup.json", setup(dec))
    write_json(OUT / "half_items.json", half_items(dec))
    write_json(OUT / "sft_trajectory.json", sft_trajectory())
    kstar = next(c["kappa_star"] for c in dec["cells"] if c["label"] == "OLMo_instruction_activation")
    write_json(OUT / "head_16_14.json", head_16_14(kstar))
    write_json(OUT / "planted_noise.json", planted_noise())
    write_json(OUT / "same_location_roles.json", same_location_roles())
    write_json(OUT / "similarity_nearest.json", similarity_nearest())
    write_json(OUT / "exact_role_check.json", exact_role_check())
    write_json(OUT / "resampling.json", resampling())


if __name__ == "__main__":
    main()
