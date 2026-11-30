#!/usr/bin/env python3
"""Image-model target sets: top-20 sources per direction at kappa*=0.3, ActDiff only.

--select   CKA independent top-N for the 15 new sources/direction (CKA banks of run_cka_comparison_initial.py and
           run_cka_comparison_top5.py reused where scored); selection.json (the first 5 per direction reuse the
           top-5 supports unchanged).
--seal     doses for new cases (reused cases: top-5 doses unchanged) + nearest-mass Random for all 40
           cases (seed 1701, namespace d1a/v9/random_nearest_mass/<case_id>); dose.json.
--execute  source (full dose + amount-matched dose d0=B_eval/M0) for all 40 (bit check vs the top-5 run for reused), F + CKA for new, Random for all; one process.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from functional_correspondence.inputs import derive_seed  # noqa: E402
from experiments.sec6_crossarch.run_cka_comparison_top5 import _choose, score_new_sources  # noqa: E402
from experiments.sec6_crossarch.run_cka_comparison_initial import canonical, npz_bytes, sides, write_once  # noqa: E402

OUT = ROOT / "results/sec6_crossarch/target_set_comparison"
V6 = ROOT / "results/sec6_crossarch/cka_comparison_top5"
V3 = ROOT / "results/sec6_crossarch/cka_comparison_initial"
PARENTS = {
    "plan_b2d": "results/sec6_crossarch/target_set_comparison/plans/activation_base_to_derivative.plan.json",
    "plan_d2b": "results/sec6_crossarch/target_set_comparison/plans/activation_derivative_to_base.plan.json",
    "v6_selection": "results/sec6_crossarch/cka_comparison_top5/selection.json",
    "v6_doses": "results/sec6_crossarch/cka_comparison_top5/dose.json",
    "v6_effects": "results/sec6_crossarch/cka_comparison_top5/held_out_effects.npz",
    "v6_new_bank": "results/sec6_crossarch/cka_comparison_top5/cka_bank_new_sources.npz",
    "v3_bank": "results/sec6_crossarch/cka_comparison_initial/cka_bank.npz",
    "v3_selection": "results/sec6_crossarch/cka_comparison_initial/selection.json",
    "factors_mass_bank": "results/sec6_crossarch/amounts_roles/factors.npz",
}
SEL, BANK, DOSE, EFFECTS, EXEC = OUT / "selection.json", OUT / "cka_bank_v9_new_sources.npz", OUT / "dose.json", OUT / "held_out_effects.npz", OUT / "held_out_execution.json"
TAG = {"base_to_derivative": "b2d", "derivative_to_base": "d2b"}
UNAVAIL = "TYPED_UNAVAILABLE_INSUFFICIENT_SUPPORT_CAPACITY"
NEAREST = 50


def inventory():
    with np.load(ROOT / PARENTS["factors_mass_bank"], allow_pickle=False) as z:
        return {s: (tuple(str(a) for a in z[f"{s}_activation_atom_ids"].tolist()), np.asarray(z[f"{s}_activation_amounts"], dtype=np.float64)) for s in ("base", "derivative")}


def select() -> int:
    inv = inventory()
    v6sel = {(c["direction"], c["source_atom_id"]): c for c in json.loads((V6 / "selection.json").read_text())["cases"] if c["level"] == "activation"}
    v3r = {(c["direction"], c["source_atom_id"]): c for c in json.loads((V3 / "selection.json").read_text())["cases"] if c["level"] == "activation"}
    b3 = np.load(ROOT / PARENTS["v3_bank"], allow_pickle=False)
    b6 = np.load(ROOT / PARENTS["v6_new_bank"], allow_pickle=False)
    rows, bank = [], {}
    for direction in ("base_to_derivative", "derivative_to_base"):
        tag = TAG[direction]
        plan = json.loads((ROOT / PARENTS[f"plan_{tag}"]).read_text())
        _ss, ts = sides(direction)
        tids, mass = inv[ts]
        cand = mass > 0
        known = {}
        for b in (b3, b6):
            if f"{tag}_source_atom_ids" in b.files:
                for s, a in enumerate(b[f"{tag}_source_atom_ids"].tolist()):
                    known.setdefault(str(a), (b, s))
        new = [c["source_atom_id"] for i, c in enumerate(plan["cases"]) if i >= 5 and c["source_atom_id"] not in known]
        scored = score_new_sources(direction, new, tids, cand) if new else None
        if scored is not None:
            bank[f"{tag}_source_atom_ids"] = np.asarray(new)
            bank[f"{tag}_screen_float32_scores"] = scored["screen"]
            bank[f"{tag}_target_zero_variance"] = scored["zero_var"]
            bank[f"{tag}_kplus1_bound"] = scored["kplus1"]
            for s in range(len(new)):
                bank[f"{tag}_exact64_src{s}_target_index"] = np.asarray(scored["ex_ids"][s], dtype=np.int64)
                bank[f"{tag}_exact64_src{s}_score"] = np.asarray(scored["ex_vals"][s])
        for i, c in enumerate(plan["cases"]):
            cid = f"{tag}_{i:02d}"
            base = {"case_id": cid, "rank": i, "direction": direction, "source_atom_id": c["source_atom_id"], "outgoing_flow": c["outgoing_flow"],
                    "functional_support_atom_ids": list(c["functional_support_atom_ids"]), "N": len(c["functional_support_atom_ids"])}
            if i < 5:
                v = v6sel[(direction, c["source_atom_id"])]
                if v["functional_support_atom_ids"] != base["functional_support_atom_ids"]:
                    raise ValueError("V9_REUSE_MISMATCH")
                rows.append({**base, "origin": "REUSED_V6", "v6_case_index": v["case_index"], "state": v["state"],
                             "cka_support_atom_ids": v["cka_support_atom_ids"], "cka_support_scores_float64": v["cka_support_scores_float64"], "screening": v["screening"]})
                continue
            if c["source_atom_id"] in known:
                b, s = known[c["source_atom_id"]]
                row_screen = b[f"{tag}_screen_float32_scores"][s]
                ids, vals = b[f"{tag}_exact64_src{s}_target_index"], b[f"{tag}_exact64_src{s}_score"]
                kp1 = (float(b[f"{tag}_kplus1_bound"][s]) if f"{tag}_kplus1_bound" in b.files
                       else v3r[(direction, c["source_atom_id"])]["screening"]["max_site_kplus1_float32_score"])
                origin = "REUSED_BANK_V3_OR_V6"
            else:
                s = new.index(c["source_atom_id"])
                row_screen, ids, vals, kp1 = scored["screen"][s], scored["ex_ids"][s], scored["ex_vals"][s], float(scored["kplus1"][s])
                origin = "NEW_V9_SAME_DEFINITION"
            chosen, _order, ids, vals, disc, margin = _choose(base["N"], ids, vals, row_screen, kp1, tids)
            rows.append({**base, "origin": origin, "state": "SELECTED" if margin > 0 else "INVALID_CKA_SCREENING_NOT_CERTIFIED",
                         "cka_support_atom_ids": [tids[ids[k]] for k in chosen], "cka_support_scores_float64": [float(vals[k]) for k in chosen],
                         "screening": {"rechecked_candidates": int(len(ids)), "max_abs_float32_minus_float64": disc, "max_group_kplus1_float32_score": kp1, "certificate_margin": margin}})
    bb = npz_bytes(bank)
    write_once(BANK, bb)
    doc = {"schema": "d1a-top20-selection/v9", "kappa": 0.3, "k_per_direction": 20, "level": "activation",
           "new_bank": {"path": str(BANK.relative_to(ROOT))}, "cases": rows}
    write_once(SEL, canonical(doc))
    print(json.dumps({"state": "SELECTED", "invalid": [r["case_id"] for r in rows if r["state"] != "SELECTED"]}))
    return 0


def nearest_mass_random(fsup, csup, tids, mass, namespace):
    elig = [i for i in np.flatnonzero(mass > 0)]
    order = sorted(elig, key=lambda i: (mass[i], tids[i].encode()))
    rank = {i: r for r, i in enumerate(order)}
    lookup = {a: i for i, a in enumerate(tids)}
    excluded = {lookup[a] for a in fsup} | {lookup[a] for a in csup}
    rng = np.random.default_rng(derive_seed(1701, namespace))
    picked = []
    for a in fsup:
        r0 = rank[lookup[a]]
        pool = sorted((i for i in order if i not in excluded), key=lambda i: (abs(rank[i] - r0), tids[i].encode()))[:NEAREST]
        pool = sorted(pool, key=lambda i: tids[i].encode())
        j = pool[int(rng.integers(len(pool)))]
        picked.append(tids[j])
        excluded.add(j)
    return picked


def seal() -> int:
    sel = json.loads(SEL.read_text())
    inv = inventory()
    v6dose = {(c["direction"], c["source_atom_id"]): c for c in json.loads((V6 / "dose.json").read_text())["cases"] if c["level"] == "activation"}
    rows = []
    for c in sel["cases"]:
        _ss, ts = sides(c["direction"])
        tids, mass = inv[ts]
        lookup = dict(zip(tids, mass))
        if c["origin"] == "REUSED_V6":
            d6 = v6dose[(c["direction"], c["source_atom_id"])]
            b_eval, binding = d6["B_eval"], d6["B_eval_binding"]
            arms = {a: {"support_atom_ids": d6["arms"][a]["support_atom_ids"], "C": d6["arms"][a]["C"], "dose": d6["arms"][a]["dose"], "state": "REUSE_V6_EFFECT"} for a in ("functional", "cka")}
        else:
            if c["state"] != "SELECTED":
                raise ValueError("V9_CKA_NOT_CERTIFIED")
            cap = {"functional": float(sum(lookup[a] for a in c["functional_support_atom_ids"])), "cka": float(sum(lookup[a] for a in c["cka_support_atom_ids"]))}
            terms = [("B_case", float(c["outgoing_flow"])), ("C_F", cap["functional"]), ("C_CKA", cap["cka"])]
            binding, b_eval = min(terms, key=lambda kv: kv[1])
            arms = {a: {"support_atom_ids": c[f"{'functional' if a == 'functional' else 'cka'}_support_atom_ids"], "C": cap[a], "dose": min(b_eval / cap[a], 1.0), "state": "READY_FOR_EXACT_D_TEST"}
                    for a in ("functional", "cka")}
        ns = f"d1a/v9/random_nearest_mass/{c['case_id']}"
        rsup = nearest_mass_random(c["functional_support_atom_ids"], c["cka_support_atom_ids"], tids, mass, ns)
        cr = float(sum(lookup[a] for a in rsup))
        dr = b_eval / cr
        arms["random"] = {"support_atom_ids": rsup, "C": cr, "dose": dr, "namespace": ns, "state": UNAVAIL if dr > 1.0 else "READY_FOR_EXACT_D_TEST"}
        ss_side, _t = sides(c["direction"])
        m0 = float(dict(zip(*inv[ss_side]))[c["source_atom_id"]])
        d0 = b_eval / m0
        if d0 > 1.0 + 1e-12:
            raise ValueError("V9_MATCHED_SOURCE_DOSE_ABOVE_ONE")
        rows.append({"case_id": c["case_id"], "rank": c["rank"], "direction": c["direction"], "source_atom_id": c["source_atom_id"], "origin": c["origin"],
                     "v6_case_index": c.get("v6_case_index"), "source_dose": 1.0, "M0_r": m0, "source_dose_matched": min(d0, 1.0), "B_case": float(c["outgoing_flow"]), "B_eval": b_eval, "B_eval_binding": binding, "arms": arms})
    doc = {"schema": "d1a-top20-doses/v9", "rule": "R13 (new cases); v6 verbatim (reused); Random nearest-mass: per Functional target, uniform over the 50 eligible targets nearest in M_1 rank (ties atom ID; excluding Functional, CKA and already drawn), seed 1701",
           "source_dose_rule": "amount_matched_B_eval_over_M0 (primary); frozen_full (secondary)", "cases": rows}
    write_once(DOSE, canonical(doc))
    print(json.dumps({"state": "DOSES_WRITTEN", "random_unavailable": [r["case_id"] for r in rows if r["arms"]["random"]["state"] != "READY_FOR_EXACT_D_TEST"]}))
    return 0


def execute() -> int:
    import torch

    from experiments.sec6_crossarch.remove_image_units_exactly import _TwoStageRuntime

    dose = json.loads(DOSE.read_text())
    z6 = np.load(ROOT / PARENTS["v6_effects"], allow_pickle=False)
    rt = _TwoStageRuntime(ROOT)
    exact = rt.materialize_test_runtime().exact_effect
    _t, _s, _i, man = rt._ensure_models()
    items, _ = rt._split_rows(man[0], "D_test")
    items = tuple(str(i) for i in items)
    vec: dict[str, np.ndarray] = {"item_ids": np.asarray(items)}
    rows = []
    for c in dose["cases"]:
        ss, ts = sides(c["direction"])
        k = c["case_id"]
        src = np.asarray(exact(ss, "activation", (c["source_atom_id"],), np.asarray((1.0,))), dtype=np.float64).reshape(-1)
        vec[f"{k}_source"] = src  # fixed full dose (secondary); bit-checked vs the top-5 run for reused cases
        vec[f"{k}_source_matched"] = np.asarray(exact(ss, "activation", (c["source_atom_id"],), np.asarray((c["source_dose_matched"],))), dtype=np.float64).reshape(-1)
        row = {"case_id": k}
        if c["origin"] == "REUSED_V6":
            k6 = f"case{c['v6_case_index']:02d}"
            row["source_bit_identical_to_v6"] = bool(np.array_equal(src, z6[f"{k6}_source"]))
            row["source_max_abs_dev_vs_v6"] = float(np.max(np.abs(src - z6[f"{k6}_source"])))
            vec[f"{k}_functional"] = z6[f"{k6}_functional"]
            vec[f"{k}_cka"] = z6[f"{k6}_cka"]
        for arm, a in c["arms"].items():
            if a["state"] == "READY_FOR_EXACT_D_TEST":
                vec[f"{k}_{arm}"] = np.asarray(exact(ts, "activation", tuple(a["support_atom_ids"]), np.full(len(a["support_atom_ids"]), a["dose"])), dtype=np.float64).reshape(-1)
                row[arm] = "EXECUTED"
            elif a["state"] == "REUSE_V6_EFFECT":
                row[arm] = "REUSED_V6_VECTOR"
            else:
                row[arm] = a["state"]
        rows.append(row)
        print(f"[v9] {k} {row}", flush=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, **vec)
    write_once(EFFECTS, buf.getvalue())
    doc = {"schema": "d1a-top20-execution/v9", "device": str(rt._device), "torch_cuda_visible": torch.cuda.is_available(),
           "runtime": "_TwoStageRuntime.materialize_test_runtime().exact_effect (float32)", "effects": {"path": str(EFFECTS.relative_to(ROOT))},
           "rows": rows}
    write_once(EXEC, canonical(doc))
    print(json.dumps({"state": "EXECUTED", "device": doc["device"]}))
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    for m in ("select", "seal", "execute"):
        g.add_argument(f"--{m}", action="store_true")
    a = p.parse_args()
    raise SystemExit(select() if a.select else seal() if a.seal else execute())
