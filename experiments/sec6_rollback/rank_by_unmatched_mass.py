#!/usr/bin/env python3
"""Materialize the rollback selections ranked by unmatched mass (kappa* with T nearest 1/2).

Per cell x level, kappa* = argmin_kappa |T(kappa) - 0.5| over the accepted nine-rung
grid, exact ties to the smaller kappa.  T(kappa) = total mass of the retained
section 2 coupling.

Arms, each top-k_b decreasing with canonical atom-ID ties:
  unmatched  c^unm_s = u_1,s(kappa*) = M_1,s - sum_r Pi_rs(kappa*)
  remapped   c^rem_s = sum_{r != r_id(s)} Pi_rs(kappa*)
  native     c^W / c^A = M_1 * D (fp32 prepass of measure_raw_change.py, unchanged definition)
  mass       M_1,s
  random     mass-stratified: matches the unmatched arm's histogram over M_1 deciles of
             the full inventory (rank-based deciles, ascending M_1 then atom ID),
             seed 1701, namespace e6-diff/v3/<cell_id>/<budget>

Inputs are selection-side only: section 2 couplings, their target masses, and the fp32
native prepass.  No held-out item is read.  Qualitative archetypes
(unmatched-high/native-low and native-high/unmatched-low) are fixed here, before
any outcome.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.sec6_rollback import rank_by_raw_change as v2sel  # noqa: E402

from functional_correspondence.rollback_selection import (  # noqa: E402
    BUDGET_FRACTIONS,
    E6_SEED,
    budget_count,
    composition,
    descending_order,
    hash_order,
    overlap,
    select_top_k,
    weight_union_parameter_count,
)
from functional_correspondence.inputs import derive_seed  # noqa: E402

V2 = ROOT / "results/sec6_rollback/raw_change"
OUT = ROOT / "results/sec6_rollback/rankings"
ARMS = ("unmatched_A", "remapped_A", "unmatched_B", "remapped_B", "native", "mass", "random_A", "random_B")
VARIANTS = ("A", "B")


def rel(path: Path) -> str:
    return v2sel.rel(path)


def select_kstar(kappas: list[float], transported: list[float]) -> tuple[float, dict]:
    distance = [abs(t - 0.5) for t in transported]
    best = min(range(len(kappas)), key=lambda i: (distance[i], kappas[i]))
    ordered = sorted(distance)
    return kappas[best], {
        "rule": "argmin |T(kappa) - 0.5|, exact ties -> smaller kappa",
        "T_by_kappa": dict(zip([f"{k:.1f}" for k in kappas], transported, strict=True)),
        "abs_T_minus_half": distance[best],
        "runner_up_margin": ordered[1] - ordered[0],
    }


def mass_deciles(mass: np.ndarray, ids: list[str]) -> np.ndarray:
    order = sorted(range(len(ids)), key=lambda i: (float(mass[i]), ids[i].encode()))
    decile = np.empty(len(ids), dtype=np.int64)
    n = len(ids)
    for rank, index in enumerate(order):
        decile[index] = (rank * 10) // n
    return decile


def stratified_random(unmatched_idx: np.ndarray, deciles: np.ndarray, ids: list[str], namespace: str):
    seed = derive_seed(E6_SEED, namespace).to_bytes(8, "big")
    need = Counter(int(deciles[i]) for i in unmatched_idx)
    chosen: list[int] = []
    for d in sorted(need):
        members = [int(i) for i in np.flatnonzero(deciles == d)]
        if len(members) < need[d]:
            return "TYPED_CONTROL_MATCHING_FAILURE_INSUFFICIENT_MASS_DECILE", None, need
        chosen.extend(hash_order(members, ids, seed)[: need[d]])
    realized = Counter(int(deciles[i]) for i in chosen)
    state = "MATCHED" if realized == need else "TYPED_CONTROL_MATCHING_FAILURE_INSUFFICIENT_MASS_DECILE"
    return state, np.asarray(chosen, dtype=np.int64), need


def cell(tag: str) -> dict:
    edge, level = v2sel.CELLS[tag]
    cell_id = f"{edge}/instruction/{level}"
    v2doc = json.loads((V2 / "selection" / tag / "selection.json").read_text())
    scores_path = V2 / "selection" / tag / "scores.npz"
    v2 = np.load(scores_path, allow_pickle=False)
    ids = [str(v) for v in v2["atom_ids"].tolist()]
    n = len(ids)
    mass = np.asarray(v2["target_mass"], dtype=np.float64)
    rungs = v2sel._rungs(tag, edge, level)
    transported = []
    per_rung: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for r in rungs:
        rows, cols, vals = v2sel._load_coupling(r["payload"], n)
        transported.append(float(vals.sum()))
        inc = np.bincount(cols, weights=vals, minlength=n).astype(np.float64)
        ide = np.bincount(cols[rows == cols], weights=vals[rows == cols], minlength=n).astype(np.float64)
        if np.any(inc > mass + 1e-9):
            raise SystemExit("COUPLING_CAPACITY_VIOLATION")
        per_rung[r["kappa"]] = (inc, ide)
    kappas = [r["kappa"] for r in rungs]
    kstar, kinfo = select_kstar(kappas, transported)
    rung = next(r for r in rungs if r["kappa"] == kstar)
    incoming, identity = per_rung[kstar]
    unmatched = np.maximum(mass - incoming, 0.0)
    remapped = incoming - identity
    # Variant B: T-integrated, w_k = [T(k) - T(k-1)] / T(k_max), T(k_0) = 0; consequential
    # score = M_1 * sum_k w_k x_s(k) = sum_k w_k u_s(k) (resp. remapped flow).
    t = np.array(transported)
    weights = np.diff(np.concatenate(([0.0], t))) / t[-1]
    unmatched_b = np.zeros(n)
    remapped_b = np.zeros(n)
    for w, kap in zip(weights, kappas, strict=True):
        inc, ide = per_rung[kap]
        unmatched_b += w * np.maximum(mass - inc, 0.0)
        remapped_b += w * (inc - ide)
    variant_b_info = {
        "definition": "score_s = M_1,s * sum_k w_k x_s(kappa_k); w_k = [T(k) - T(k-1)] / T(kappa_max); T(k_0)=0",
        "weights": dict(zip([f"{k:.1f}" for k in kappas], weights.tolist(), strict=True)),
        "T_kappa_max": float(t[-1]),
        "negative_weights": [f"{k:.1f}" for k, w in zip(kappas, weights, strict=True) if w < 0],
        "negative_weight_note": "formula applied literally; a non-monotone T path yields a negative weight (not clipped)",
    }
    native = np.asarray(v2["native_consequential"], dtype=np.float64)
    native_ok = np.asarray(v2["native_defined"], dtype=bool)
    classes = [str(v) for v in v2["atom_class"].tolist()]
    layers = np.asarray(v2["atom_layer"], dtype=np.int64)
    orient = [str(v) for v in v2["atom_orientation"].tolist()]
    every = np.ones(n, dtype=bool)
    scored = {
        "unmatched_A": (unmatched, every),
        "remapped_A": (remapped, every),
        "unmatched_B": (unmatched_b, every),
        "remapped_B": (remapped_b, every),
        "native": (native, native_ok),
        "mass": (mass, every),
    }
    orders = {arm: descending_order(s, ok, ids) for arm, (s, ok) in scored.items()}
    deciles = mass_deciles(mass, ids)
    if level == "weight":
        stats = np.load(ROOT / v2doc["parents"]["weight_group_stats"]["path"], allow_pickle=False)
        names = [str(v) for v in stats["parameter_names"].tolist()]
        shapes = {nm: tuple(int(x) for x in sh) for nm, sh in zip(names, stats["parameter_shapes"])}
        gparam = np.asarray(stats["group_parameter_index"], dtype=np.int64)
        coords = np.asarray(stats["group_coordinates"], dtype=np.int64)
    arrays: dict[str, np.ndarray] = {}
    budgets: dict[str, dict] = {}
    for fraction in BUDGET_FRACTIONS:
        k = budget_count(fraction, n)
        entry: dict = {"fraction": fraction, "k": k, "inventory_count": n, "arms": {}}
        chosen_sets: dict[str, np.ndarray] = {}
        for arm, (s, _ok) in scored.items():
            pick = select_top_k(orders[arm], s, k)
            chosen_sets[arm] = pick.indices
            arrays[f"{fraction}__{arm}__indices"] = pick.indices
            arrays[f"{fraction}__{arm}__margins"] = pick.margins
            b = dict(pick.boundary)
            for key in ("last_selected_index", "first_excluded_index"):
                if b[key] is not None:
                    b[key.replace("index", "atom_id")] = ids[int(b[key])]
            entry["arms"][arm] = {"state": "SELECTED", "boundary": b, "score_sum": float(s[pick.indices].sum())}
        for variant in VARIANTS:
            namespace = f"e6-diff/v3/{cell_id}/{fraction}" + ("" if variant == "A" else "/variant-B")
            state, rnd, need = stratified_random(chosen_sets[f"unmatched_{variant}"], deciles, ids, namespace)
            arm = f"random_{variant}"
            entry["arms"][arm] = {
                "state": "SELECTED" if state == "MATCHED" else state,
                "control_matching": state,
                "matched_on": f"M_1 decile histogram of the unmatched_{variant} arm (rank deciles over full inventory)",
                "seed": E6_SEED,
                "namespace": namespace,
                "required_decile_counts": {str(d): c for d, c in sorted(need.items())},
            }
            if rnd is not None:
                chosen_sets[arm] = rnd
                arrays[f"{fraction}__{arm}__indices"] = rnd
                entry["arms"][arm]["realized_decile_counts"] = {
                    str(d): c for d, c in sorted(Counter(int(deciles[i]) for i in rnd).items())
                }
        for arm, idx in chosen_sets.items():
            a = entry["arms"][arm]
            a["composition"] = composition(idx, classes, layers, orient)
            a["target_mass_sum"] = float(mass[idx].sum())
            a["unmatched_sum"] = float(unmatched[idx].sum())
            a["mass_decile_histogram"] = {str(d): c for d, c in sorted(Counter(int(deciles[i]) for i in idx).items())}
            if level == "weight":
                groups = [{"parameter_name": names[int(gparam[i])], "axis": orient[i], "coordinates": coords[i].tolist()} for i in idx]
                counts = weight_union_parameter_count(groups, shapes)
                a["weightdiff_union_parameters"] = {kk: vv for kk, vv in counts.items() if kk != "per_matrix_union_count"}
        entry["overlap"] = {
            f"{x}__{y}": overlap(chosen_sets[x], chosen_sets[y])
            for i, x in enumerate(chosen_sets) for y in list(chosen_sets)[i + 1:]
        }
        entry["representative_stability"] = "NOT_AVAILABLE_FROM_FROZEN_PARENT"
        budgets[fraction] = entry
    # Pre-outcome qualitative archetypes (5% union of all arms, z within the union), per variant.
    union = sorted(set().union(*[set(map(int, arrays[f"0.05__{a}__indices"])) for a in ARMS if f"0.05__{a}__indices" in arrays]) & set(np.flatnonzero(native_ok).tolist()))
    u = np.array(union)
    unm_scores = {"A": unmatched, "B": unmatched_b}
    rank = {}
    for arm in ("unmatched_A", "unmatched_B", "native"):
        rank[arm] = np.full(n, -1, dtype=np.int64)
        rank[arm][orders[arm]] = np.arange(1, orders[arm].size + 1)
    archetypes: dict = {
        "rule": "union of all v3 arms' 5% selections; z standardized within the union; largest +/- z(c^unm_variant) - z(c^native)",
        "union_size": len(union),
    }
    zn = (native[u] - native[u].mean()) / native[u].std()
    for variant, us in unm_scores.items():
        zu = (us[u] - us[u].mean()) / us[u].std()
        gap = zu - zn

        def arche(pos: int, kind: str, zu=zu, gap=gap, variant=variant, us=us) -> dict:
            i = int(u[pos])
            return {
                "archetype": kind, "atom_id": ids[i], "layer": int(layers[i]), "operator": classes[i],
                "orientation": orient[i], "M1": float(mass[i]), f"unmatched_{variant}_score": float(us[i]),
                "unmatched_u1_kstar": float(unmatched[i]), "remapped_kstar": float(remapped[i]),
                "identity_flow_kstar": float(identity[i]), "c_native": float(native[i]),
                "D_native": float(v2["native_fractional"][i]), "z_unmatched": float(zu[pos]), "z_native": float(zn[pos]),
                "z_gap": float(gap[pos]), "unmatched_rank": int(rank[f"unmatched_{variant}"][i]),
                "native_rank": int(rank["native"][i]),
                "identity_fraction_path_v2": [None if not np.isfinite(x) else float(x) for x in v2["identity_fraction"][i]],
            }

        archetypes[variant] = {
            "unmatched_high_native_low": arche(int(np.argmax(gap)), "largest_positive_z_unm_minus_z_native"),
            "native_high_unmatched_low": arche(int(np.argmin(gap)), "largest_negative_z_unm_minus_z_native"),
        }
    rho = {
        "rho_unmatched_A_M1": float(spearmanr(unmatched, mass).statistic),
        "rho_remapped_A_M1": float(spearmanr(remapped, mass).statistic),
        "rho_unmatched_B_M1": float(spearmanr(unmatched_b, mass).statistic),
        "rho_remapped_B_M1": float(spearmanr(remapped_b, mass).statistic),
        "rho_native_M1": float(spearmanr(native[native_ok], mass[native_ok]).statistic),
        "rho_unmatched_A_native": float(spearmanr(unmatched[native_ok], native[native_ok]).statistic),
        "rho_unmatched_B_native": float(spearmanr(unmatched_b[native_ok], native[native_ok]).statistic),
    }
    cdir = OUT / "selection" / tag
    cdir.mkdir(parents=True, exist_ok=True)
    np.savez(cdir / "scores.npz", atom_ids=np.array(ids), atom_class=np.array(classes), atom_layer=layers,
             atom_orientation=np.array(orient), target_mass=mass, unmatched_A=unmatched, remapped_A=remapped,
             unmatched_B=unmatched_b, remapped_B=remapped_b, variant_B_weights=weights,
             identity_flow=identity, incoming=incoming, native_consequential=native, native_defined=native_ok,
             native_fractional=v2["native_fractional"], mass_decile=deciles,
             **{f"order_{a}": o for a, o in orders.items()})
    np.savez(cdir / "selections.npz", **arrays)
    doc = {
        "cell_id": cell_id, "tag": tag, "level": level, "lens": "instruction", "inventory_count_N": n,
        "kappa_star": kstar, "kappa_star_selection": kinfo, "variant_B": variant_b_info,
        "kappa_star_rung": {kk: vv for kk, vv in rung.items() if kk != "payload"},
        "spearman": rho, "budgets": budgets, "qualitative_archetypes_pre_outcome": archetypes,
        "parents": {
            "v2_selection": {"path": rel(V2 / "selection" / tag / "selection.json")},
            "v2_scores": {"path": rel(scores_path)},
            **({"weight_group_stats": v2doc["parents"]["weight_group_stats"]} if level == "weight" else {}),
        },
        "artifacts": {
            "scores": {"path": rel(cdir / "scores.npz")},
            "selections": {"path": rel(cdir / "selections.npz")},
        },
    }
    v2sel.write_json(cdir / "selection.json", doc)
    return doc


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    for tag in v2sel.CELLS:
        doc = cell(tag)
        print(json.dumps({tag: {"kappa_star": doc["kappa_star"], "negative_B_weights": doc["variant_B"]["negative_weights"], **{k: round(v, 3) for k, v in doc["spearman"].items()}}}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
