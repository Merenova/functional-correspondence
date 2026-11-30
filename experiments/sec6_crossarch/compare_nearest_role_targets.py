#!/usr/bin/env python3
"""Nearest-role comparison: coupling-free nearest-signed-role arm added to the top-20 cases of compare_target_sets.py.

For every top-20 case (40, kappa*=0.3, ActDiff): NN = the N = |functional support| defined target units with positive
amount and the smallest signed-role TV to the source role (0.5 * L1 of the unified D_func roles in factors.npz; ties by
atom-ID bytes), chosen independently of every other source (no capacity). Dose = min(B_eval / C_NN, 1) with the top-20
B_eval; capped cases are flagged. Exact removal on the same D_test items with the same runtime. Primary: E_shape =
1 - max(cos(v0, v1), 0)^2 against the amount-matched source effect, functional vs NN, per direction; secondary E.

--seal     write nn_selection.json (fit side only)
--execute  exact D_test effects for the NN arm (one process)
--reduce   compare with the top-20 functional / CKA / random vectors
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

from experiments.sec6_crossarch.run_cka_comparison_initial import canonical, sides, write_once  # noqa: E402

V9 = ROOT / "results/sec6_crossarch/target_set_comparison"
OUT = ROOT / "results/sec6_crossarch/nearest_role_comparison"
FACTORS = ROOT / "results/sec6_crossarch/amounts_roles/factors.npz"
SEL, EFFECTS, EXEC = OUT / "nn_selection.json", OUT / "held_out_effects_nn.npz", OUT / "held_out_execution_nn.json"


def factors():
    with np.load(FACTORS, allow_pickle=False) as z:
        return {s: {"ids": tuple(str(a) for a in z[f"{s}_activation_atom_ids"].tolist()),
                    "mass": np.asarray(z[f"{s}_activation_amounts"], np.float64),
                    "roles": np.asarray(z[f"{s}_activation_roles"], np.float64),
                    "defined": np.asarray(z[f"{s}_activation_defined"], bool)} for s in ("base", "derivative")}


def seal() -> int:
    dose = json.loads((V9 / "dose.json").read_text())
    F = factors()
    rows = []
    for c in dose["cases"]:
        ss, ts = sides(c["direction"])
        src, tgt = F[ss], F[ts]
        r = src["ids"].index(c["source_atom_id"])
        elig = np.flatnonzero(tgt["defined"] & (tgt["mass"] > 0))
        tv = 0.5 * np.abs(tgt["roles"][elig] - src["roles"][r]).sum(1)
        n = len(c["arms"]["functional"]["support_atom_ids"])
        order = sorted(range(elig.size), key=lambda i: (tv[i], tgt["ids"][elig[i]].encode()))[:n]
        sup = [tgt["ids"][elig[i]] for i in order]
        cap = float(tgt["mass"][[elig[i] for i in order]].sum())
        d = c["B_eval"] / cap
        fsup = c["arms"]["functional"]["support_atom_ids"]
        f_idx = [tgt["ids"].index(a) for a in fsup]
        rows.append({"case_id": c["case_id"], "direction": c["direction"], "source_atom_id": c["source_atom_id"], "N": n,
                     "nn_support_atom_ids": sup, "nn_tv": [float(tv[i]) for i in order], "C_NN": cap, "B_eval": c["B_eval"],
                     "dose": min(d, 1.0), "dose_capped": bool(d > 1.0), "overlap_with_functional": len(set(sup) & set(fsup)),
                     "functional_tv": [float(0.5 * np.abs(tgt["roles"][i] - src["roles"][r]).sum()) for i in f_idx]})
    doc = {"schema": "d1a-nn-role-selection/v10", "cases": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    write_once(SEL, canonical(doc))
    print(json.dumps({"n": len(rows), "capped": sum(r["dose_capped"] for r in rows),
                      "mean_overlap_frac": float(np.mean([r["overlap_with_functional"] / r["N"] for r in rows]))}))
    return 0


def execute() -> int:
    import torch

    from experiments.sec6_crossarch.remove_image_units_exactly import _TwoStageRuntime

    sel = json.loads(SEL.read_text())
    rt = _TwoStageRuntime(ROOT)
    exact = rt.materialize_test_runtime().exact_effect
    _t, _s, _i, man = rt._ensure_models()
    items, _ = rt._split_rows(man[0], "D_test")
    items = tuple(str(i) for i in items)
    vec = {"item_ids": np.asarray(items)}
    z9 = np.load(V9 / "held_out_effects.npz", allow_pickle=False)
    dose9 = {c["case_id"]: c for c in json.loads((V9 / "dose.json").read_text())["cases"]}
    parity = {}
    for i, c in enumerate(sel["cases"]):
        ss, ts = sides(c["direction"])
        k = c["case_id"]
        vec[f"{k}_nn"] = np.asarray(exact(ts, "activation", tuple(c["nn_support_atom_ids"]), np.full(c["N"], c["dose"])), np.float64).reshape(-1)
        if i == 0:  # runtime parity: recompute one source vector of compare_target_sets.py
            src = np.asarray(exact(ss, "activation", (c["source_atom_id"],), np.asarray((dose9[k]["source_dose_matched"],))), np.float64).reshape(-1)
            parity[k] = {"source_matched_bit_identical_v9": bool(np.array_equal(src, z9[f"{k}_source_matched"])),
                         "max_abs_dev": float(np.max(np.abs(src - z9[f"{k}_source_matched"])))}
        print(f"[v10] {k} done", flush=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, **vec)
    write_once(EFFECTS, buf.getvalue())
    write_once(EXEC, canonical({"schema": "d1a-nn-role-execution/v10", "device": str(rt._device),
                                "cuda": torch.cuda.is_available(), "effects": {"path": str(EFFECTS.relative_to(ROOT))},
                                "parity": parity}))
    print(json.dumps({"state": "EXECUTED", "parity": parity}))
    return 0


def shape(v0, v1):
    n0, n1 = np.linalg.norm(v0), np.linalg.norm(v1)
    if n0 == 0:
        return None, None
    E = float(np.sum((v0 - v1) ** 2) / np.sum(v0 ** 2))
    cos = 0.0 if n1 == 0 else float(v0 @ v1 / (n0 * n1))
    return E, 1.0 - max(cos, 0.0) ** 2


def reduce() -> int:
    sel = json.loads(SEL.read_text())
    z9 = np.load(V9 / "held_out_effects.npz", allow_pickle=False)
    zn = np.load(EFFECTS, allow_pickle=False)
    rows = []
    for c in sel["cases"]:
        k = c["case_id"]
        v0 = z9[f"{k}_source_matched"]
        row = {"case_id": k, "direction": c["direction"], "dose_capped": c["dose_capped"], "overlap": c["overlap_with_functional"], "N": c["N"]}
        for arm, v in (("functional", z9.get(f"{k}_functional")), ("cka", z9.get(f"{k}_cka")),
                       ("random", z9[f"{k}_random"] if f"{k}_random" in z9.files else None), ("nn", zn[f"{k}_nn"])):
            row[arm] = None if v is None else dict(zip(("E", "E_shape"), shape(v0, np.asarray(v))))
        rows.append(row)
    summ = {}
    for d in ("base_to_derivative", "derivative_to_base", "pooled"):
        cs = [r for r in rows if d == "pooled" or r["direction"] == d]
        out = {"n": len(cs)}
        for m in ("E_shape", "E"):
            f = np.array([r["functional"][m] for r in cs])
            nn = np.array([r["nn"][m] for r in cs])
            out[m] = {"F_wins_vs_NN": int((f < nn).sum()), "ties": int((f == nn).sum()), "NN_wins": int((nn < f).sum()),
                      "median_F": float(np.median(f)), "median_NN": float(np.median(nn)), "mean_diff_NN_minus_F": float(np.mean(nn - f)),
                      "NN_wins_vs_CKA": int(sum(r["nn"][m] < r["cka"][m] for r in cs)),
                      "F_wins_vs_CKA": int(sum(r["functional"][m] < r["cka"][m] for r in cs))}
            unc = [r for r in cs if not r["dose_capped"]]
            out[m]["uncapped_F_wins_vs_NN"] = [int(sum(r["functional"][m] < r["nn"][m] for r in unc)), len(unc)]
        out["mean_overlap_frac"] = float(np.mean([r["overlap"] / r["N"] for r in cs]))
        summ[d] = out
    doc = {"schema": "d1a-nn-role-reduce/v10", "rows": rows, "summary": summ}
    (OUT / "reduce.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    for m in ("seal", "execute", "reduce"):
        g.add_argument(f"--{m}", action="store_true")
    a = p.parse_args()
    raise SystemExit(seal() if a.seal else execute() if a.execute else reduce())
