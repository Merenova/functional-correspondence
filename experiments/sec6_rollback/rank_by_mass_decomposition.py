#!/usr/bin/env python3
"""Rollback ranking by mass decomposition (functional diffing by correspondence decomposition): decomposition + selection.

Per cell (instruction lens; same four cells and couplings as rank_by_unmatched_mass.py):
  target modes  I_s = Pi_{id(s),s},  Rin_s = sum_{r != id(s)} Pi_rs,  G_s = M1_s - sum_r Pi_rs
  source modes  I_r = Pi_{r,id(r)},  Rout_r = sum_{s != id(r)} Pi_rs, L_r = M0_r - sum_s Pi_rs
with M1 = I + Rin + G and M0 = I + Rout + L asserted in float64.  id = native identity
(the Coarse16 group index for WeightDiff).  The primary resolution is kappa* (variant A,
rank_by_unmatched_mass.py selection); the T-integrated variant B (its weights) is a sensitivity analysis.

New arms (top-k_b over the full SFT inventory, k_b = max(1, ceil(b n)), canonical-ID ties):
  C      = M1 - I (= Rin + G) at kappa*
  L      = L_{id(s)} at kappa* (restores Base at the coordinate that lost Base-side support)
  D_raw  = native_fractional D of rank_by_raw_change.py (no M1 factor), defined atoms only
  I      = I_s at kappa* (negative control)
  C_B, L_B = T-integrated sensitivity versions
Reused rank_by_unmatched_mass.py arms (G = unmatched_A, Rin = remapped_A, M1 = mass, M1xD = native, random_A, and the
B arms) are verified by recomputation; they are not rerun.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.sec6_rollback import rank_by_raw_change as v2sel  # noqa: E402

from functional_correspondence.geometry.l1_tv.certified_runner import signed_factors_and_mass  # noqa: E402
from functional_correspondence.geometry.l1_tv.coarse16_certified_runner import (  # noqa: E402
    coarse16_signed_factors_and_mass,
)
from functional_correspondence.rollback_selection import (  # noqa: E402
    BUDGET_FRACTIONS,
    budget_count,
    composition,
    descending_order,
    overlap,
    select_top_k,
    weight_union_parameter_count,
)

V3 = ROOT / "results/sec6_rollback/rankings"
OUT = ROOT / "results/sec6_rollback/rankings_decomposed"
REUSED = {"G": "unmatched_A", "Rin": "remapped_A", "M1": "mass", "M1xD": "native", "random_A": "random_A",
          "G_B": "unmatched_B", "Rin_B": "remapped_B", "random_B": "random_B"}
TOL = 1e-12


def rel(p: Path) -> str:
    return v2sel.rel(p)


def source_mass(edge: str, level: str) -> tuple[np.ndarray, dict]:
    """Base mass M0 of the cell's sources, as the coupling fits computed it from the Base Instruction bank."""
    if level == "weight":
        bank = ROOT / f"results/method/weight_groups/effect_banks/{edge}__instruction/base/weight_effects_atom_by_item_coarse16_contiguous_f32.npy"
        values = np.load(bank, mmap_mode="r", allow_pickle=False)
        _f, m0 = coarse16_signed_factors_and_mass(np.asarray(values.T, dtype=np.float64))
    else:
        bank = ROOT / f"results/method/effect_banks/{edge}__base__instruction/activation_effects_atom_by_item_f32.npy"
        values = np.load(bank, mmap_mode="r", allow_pickle=False)
        _f, m0 = signed_factors_and_mass(values.T)
    parent = {"path": rel(bank)}
    m0 = np.asarray(m0, dtype=np.float64)
    return m0, parent


def cell(tag: str) -> dict:
    edge, level = v2sel.CELLS[tag]
    v3sel_path = V3 / "selection" / tag / "selection.json"
    v3 = json.loads(v3sel_path.read_text())
    v3scores = np.load(ROOT / v3["artifacts"]["scores"]["path"], allow_pickle=False)
    v3sels = np.load(ROOT / v3["artifacts"]["selections"]["path"], allow_pickle=False)
    ids = [str(v) for v in v3scores["atom_ids"].tolist()]
    n = len(ids)
    m1 = np.asarray(v3scores["target_mass"], dtype=np.float64)
    rungs = v2sel._rungs(tag, edge, level)
    kstar = float(v3["kappa_star"])
    m0, m0_parent = source_mass(edge, level)
    shares = {}
    per = {}
    transported = []
    for r in rungs:
        rows, cols, vals = v2sel._load_coupling(r["payload"], n)
        diag = np.bincount(cols[rows == cols], weights=vals[rows == cols], minlength=n).astype(np.float64)
        inc = np.bincount(cols, weights=vals, minlength=n).astype(np.float64)
        out = np.bincount(rows, weights=vals, minlength=n).astype(np.float64)
        I_t, Rin, G = diag, inc - diag, m1 - inc
        I_s, Rout, L = diag, out - diag, m0 - out
        for name, arr in (("G", G), ("L", L), ("Rin", Rin), ("Rout", Rout)):
            if np.any(arr < -1e-9):
                raise SystemExit(f"NEGATIVE_MODE:{tag}:{r['kappa']}:{name}:{arr.min()}")
        if np.max(np.abs(m1 - (I_t + Rin + G))) > TOL or np.max(np.abs(m0 - (I_s + Rout + L))) > TOL:
            raise SystemExit(f"DECOMPOSITION_IDENTITY_FAILED:{tag}:{r['kappa']}")
        per[r["kappa"]] = {"I": diag, "Rin": Rin, "G": G, "Rout": Rout, "L": L}
        transported.append(float(vals.sum()))
        shares[f"{r['kappa']:.1f}"] = {
            "target": {"I": float(I_t.sum() / m1.sum()), "Rin": float(Rin.sum() / m1.sum()), "G": float(G.sum() / m1.sum())},
            "source": {"I": float(I_s.sum() / m0.sum()), "Rout": float(Rout.sum() / m0.sum()), "L": float(L.sum() / m0.sum())},
            "T": float(vals.sum()), "certification": r["certification"],
        }
    k = per[kstar]
    # Consistency: G and Rin at kappa* reproduce rank_by_unmatched_mass.py's unmatched_A / remapped_A scores exactly.
    if not (np.array_equal(np.maximum(k["G"], 0.0), v3scores["unmatched_A"]) and np.array_equal(k["Rin"], v3scores["remapped_A"])):
        raise SystemExit(f"V3_SCORE_REPRODUCTION_FAILED:{tag}")
    weights = np.array([float(v) for v in v3["variant_B"]["weights"].values()])
    kappas = [r["kappa"] for r in rungs]
    C_B = sum(w * (m1 - per[kk]["I"]) for w, kk in zip(weights, kappas, strict=True))
    L_B = sum(w * np.maximum(per[kk]["L"], 0.0) for w, kk in zip(weights, kappas, strict=True))
    native_ok = np.asarray(v3scores["native_defined"], dtype=bool)
    every = np.ones(n, dtype=bool)
    scored = {
        "C": (m1 - k["I"], every),
        "L": (np.maximum(k["L"], 0.0), every),
        "D_raw": (np.asarray(v3scores["native_fractional"], dtype=np.float64), native_ok),
        "I": (k["I"], every),
        "C_B": (C_B, every),
        "L_B": (L_B, every),
    }
    orders = {a: descending_order(s, ok, ids) for a, (s, ok) in scored.items()}
    classes = [str(v) for v in v3scores["atom_class"].tolist()]
    layers = np.asarray(v3scores["atom_layer"], dtype=np.int64)
    orient = [str(v) for v in v3scores["atom_orientation"].tolist()]
    deciles = np.asarray(v3scores["mass_decile"], dtype=np.int64)
    if level == "weight":
        stats = np.load(ROOT / v3["parents"]["weight_group_stats"]["path"], allow_pickle=False)
        names = [str(v) for v in stats["parameter_names"].tolist()]
        shapes = {nm: tuple(int(x) for x in shp) for nm, shp in zip(names, stats["parameter_shapes"])}
        gparam = np.asarray(stats["group_parameter_index"], dtype=np.int64)
        coords = np.asarray(stats["group_coordinates"], dtype=np.int64)
    arrays: dict[str, np.ndarray] = {}
    budgets = {}
    for fraction in BUDGET_FRACTIONS:
        kb = budget_count(fraction, n)
        if kb != v3["budgets"][fraction]["k"]:
            raise SystemExit("BUDGET_MISMATCH_WITH_V3")
        entry: dict = {"fraction": fraction, "k": kb, "inventory_count": n, "arms": {}, "reused_arms": {}}
        sets = {}
        for arm, (s, _ok) in scored.items():
            pick = select_top_k(orders[arm], s, kb)
            idx = pick.indices
            sets[arm] = idx
            arrays[f"{fraction}__{arm}__indices"] = idx
            arrays[f"{fraction}__{arm}__margins"] = pick.margins
            b = dict(pick.boundary)
            for key in ("last_selected_index", "first_excluded_index"):
                if b[key] is not None:
                    b[key.replace("index", "atom_id")] = ids[int(b[key])]
            a = {"state": "SELECTED", "boundary": b, "score_sum": float(s[idx].sum()),
                 "composition": composition(idx, classes, layers, orient), "target_mass_sum": float(m1[idx].sum()),
                 "mode_sums": {m: float(k[m][idx].sum()) for m in ("I", "Rin", "G", "L")},
                 "mass_decile_histogram": {str(d): int(c) for d, c in zip(*np.unique(deciles[idx], return_counts=True))}}
            if level == "weight":
                groups = [{"parameter_name": names[int(gparam[i])], "axis": orient[i], "coordinates": coords[i].tolist()} for i in idx]
                cnt = weight_union_parameter_count(groups, shapes)
                a["weightdiff_union_parameters"] = {kk: vv for kk, vv in cnt.items() if kk != "per_matrix_union_count"}
            entry["arms"][arm] = a
        for v4name, v3name in REUSED.items():
            idx = np.asarray(v3sels[f"{fraction}__{v3name}__indices"], dtype=np.int64)
            sets[v4name] = idx
            entry["reused_arms"][v4name] = {
                "v3_arm": v3name, "state": "REUSED_FROM_V3",
                "v3_outcome": rel(V3 / "outcomes_r1" / tag / fraction / f"{v3name}.json"),
                "target_mass_sum": float(m1[idx].sum()),
                "mode_sums": {m: float(k[m][idx].sum()) for m in ("I", "Rin", "G", "L")},
            }
        # Recomputed G/Rin orderings must reproduce rank_by_unmatched_mass.py's selections.
        for v4name, score in (("G", np.maximum(k["G"], 0.0)), ("Rin", k["Rin"])):
            again = select_top_k(descending_order(score, every, ids), score, kb).indices
            if not np.array_equal(again, sets[v4name]):
                raise SystemExit(f"V3_SELECTION_REPRODUCTION_FAILED:{tag}:{fraction}:{v4name}")
        entry["overlap"] = {f"{x}__{y}": overlap(sets[x], sets[y]) for i, x in enumerate(sets) for y in list(sets)[i + 1:]}
        budgets[fraction] = entry
    rho = {f"rho_{a}_M1": float(spearmanr(s[ok], m1[ok]).statistic) for a, (s, ok) in scored.items()}
    cdir = OUT / "selection" / tag
    cdir.mkdir(parents=True, exist_ok=True)
    np.savez(cdir / "scores.npz", atom_ids=np.array(ids), atom_class=np.array(classes), atom_layer=layers,
             atom_orientation=np.array(orient), target_mass=m1, source_mass=m0, mass_decile=deciles,
             native_defined=native_ok, native_consequential=v3scores["native_consequential"],
             native_fractional=v3scores["native_fractional"],
             **{f"kstar_{m}": k[m] for m in ("I", "Rin", "G", "Rout", "L")}, C_B=C_B, L_B=L_B,
             **{f"order_{a}": o for a, o in orders.items()})
    np.savez(cdir / "selections.npz", **arrays)
    doc = {
        "cell_id": f"{edge}/instruction/{level}", "tag": tag, "level": level,
        "role": "PRIMARY" if level == "activation" else "LIMITED_ASSAY",
        "inventory_count_N": n, "kappa_star": kstar, "resolution": "kappa* primary; T-integrated B sensitivity",
        "decomposition_shares_by_kappa": shares, "decomposition_shares_kstar": shares[f"{kstar:.1f}"],
        "variant_B_weights": v3["variant_B"]["weights"],
        "identity_checks": {"M1_eq_I_Rin_G_max_abs": "<= 1e-12 at every rung", "M0_eq_I_Rout_L_max_abs": "<= 1e-12 at every rung",
                            "v3_G_Rin_reproduced": True},
        "spearman": rho, "budgets": budgets,
        "parents": {"v3_selection": {"path": rel(v3sel_path)}, "source_mass": m0_parent,
                    **({"weight_group_stats": v3["parents"]["weight_group_stats"]} if level == "weight" else {})},
        "artifacts": {"scores": {"path": rel(cdir / "scores.npz")},
                      "selections": {"path": rel(cdir / "selections.npz")}},
    }
    v2sel.write_json(cdir / "selection.json", doc)
    return doc


def main() -> int:
    for tag in v2sel.CELLS:
        d = cell(tag)
        print(json.dumps({tag: {"shares_kstar": d["decomposition_shares_kstar"], "rho": {k: round(v, 3) for k, v in d["spearman"].items()}}}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
