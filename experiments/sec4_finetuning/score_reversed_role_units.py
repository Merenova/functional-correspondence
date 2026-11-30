#!/usr/bin/env python3
"""Figure 1b, step 4: scores of the 16 exactly removed candidates (float64). CPU.

Primary score: the exact role distance d_F between the Base unit and its same-location SFT unit on the 64 shared
random items (with a 2,000-resample item bootstrap q05); the same on the 12 extra items and at first order; the share
of items with opposite signs; each side's positive share and its agreement with first order. Reference: the median
first-order d_F of 2,000 random Base/SFT pairs on the same 64 items. A candidate is robust when its exact d_F >= 0.75.

Reads results/sec4_finetuning/reversed_role_example/{plan.json, pool.json, weight_cos.json, exact_<endpoint>.json};
writes results_<candidate>.json (scores and per-item values, with a 90-character prompt excerpt per item) and
summary.json there. Figure 1b draws results_t_L13_h2.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.sec4_finetuning.same_location_inputs import checked_npy, effects_path, item_texts, rep_path  # noqa: E402

WORK = ROOT / "results/sec4_finetuning/reversed_role_example"
SEED = 20261129


def dF(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(0.5 * np.abs(a / np.abs(a).sum() - b / np.abs(b).sum()).sum())


def pos(g):
    g = np.asarray(g, np.float64); return float(np.clip(g, 0, None).sum() / np.abs(g).sum())


def rcos(a, b):
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def main():
    P = json.loads((WORK / "plan.json").read_text())
    jobs = {}; meta = {}
    for ek in ("tulu_base", "tulu_sft", "olmo_base", "olmo_sft"):
        f = WORK / f"exact_{ek}.json"
        if not f.is_file(): continue
        d = json.loads(f.read_text())
        meta[ek] = {k: d[k] for k in ("gpu_seconds_after_load", "wall_seconds_including_load", "peak_gpu_mem_gib")}
        for j in d["jobs"]:
            jobs[(j["candidate"], j["label"])] = j
    wc = {r["base_unit"] + "|" + r["sft_unit"] + "|" + r["pair"]: r for r in json.loads((WORK / "weight_cos.json").read_text())}
    pool = {(r["pair"], r["unit"]): r for r in json.loads((WORK / "pool.json").read_text())}
    texts = item_texts()
    refs = {}
    summary = []
    banks = {}
    for name, c in P.items():
        pair, cols = c["pair"], np.array(c["cols"])
        if (name, "u") not in jobs: continue
        if pair not in banks:
            banks[pair] = {k: checked_npy(f(pair, s, "instruction")) for k, f, s in
                           (("gb", effects_path, "base"), ("gs", effects_path, "sft"), ("eb", rep_path, "base"), ("es", rep_path, "sft"))}
            B = banks[pair]; r64 = cols[:64]; out = []
            rr = np.random.default_rng(SEED)
            while len(out) < 2000:
                i, j = rr.integers(B["gb"].shape[0]), rr.integers(B["gs"].shape[0])
                a, b = np.asarray(B["gb"][i], np.float64)[r64], np.asarray(B["gs"][j], np.float64)[r64]
                if np.abs(a).sum() > 0 and np.abs(b).sum() > 0: out.append(dF(a, b))
            refs[pair] = {"random_pair_fo_dF_rand64_median": float(np.median(out)),
                          "q05": float(np.quantile(out, .05)), "q95": float(np.quantile(out, .95))}
        B = banks[pair]; row = c["row"]
        eb, es = np.asarray(B["eb"][row], np.float64), np.asarray(B["es"][row], np.float64)
        u = jobs[(name, "u")]; R = slice(0, 64); X = slice(64, None)
        rec = {"name": name, "pair": pair, "base_unit": c["base_unit"], "pool": pool[(pair, c["base_unit"])],
               "rep_cos_all768": rcos(eb, es), "rep_cos_rand64": rcos(eb[cols[:64]], es[cols[:64]]),
               "reference": refs[pair], "comparisons": {}}
        exu, fou = np.array(u["exact"]), np.array(u["first_order"])
        rec["base"] = {"pos_exact_rand64": pos(exu[R]), "pos_fo_rand64": pos(fou[R]),
                       "sign_agree_rand64": float(np.mean(np.sign(exu[R]) == np.sign(fou[R]))),
                       "sign_agree_extra12": float(np.mean(np.sign(exu[X]) == np.sign(fou[X]))),
                       "pearson_rand64": float(np.corrcoef(exu[R], fou[R])[0, 1]),
                       "absratio_rand64": float(np.abs(exu[R]).mean() / np.abs(fou[R]).mean())}
        for lab, unit in c["sft_units"].items():
            if (name, lab) not in jobs: continue
            v = jobs[(name, lab)]; exv, fov = np.array(v["exact"]), np.array(v["first_order"])
            key = c["base_unit"] + "|" + unit + "|" + pair
            cmp = {"sft_unit": unit, "weight_cos": wc[key]["weight_cos"] if key in wc else None,
                   "weight_block_cos": wc[key]["block_cos"] if key in wc else None,
                   "sft": {"pos_exact_rand64": pos(exv[R]), "pos_fo_rand64": pos(fov[R]),
                           "sign_agree_rand64": float(np.mean(np.sign(exv[R]) == np.sign(fov[R]))),
                           "sign_agree_extra12": float(np.mean(np.sign(exv[X]) == np.sign(fov[X]))),
                           "pearson_rand64": float(np.corrcoef(exv[R], fov[R])[0, 1]),
                           "absratio_rand64": float(np.abs(exv[R]).mean() / np.abs(fov[R]).mean())}}
            for kind, a, b in (("exact", exu, exv), ("first_order", fou, fov)):
                boots = []
                br = np.random.default_rng(SEED)
                for _ in range(2000):
                    k = br.integers(0, 64, 64); boots.append(dF(a[R][k], b[R][k]))
                cmp[kind] = {"dF_rand64": dF(a[R], b[R]), "dF_rand64_boot_q05": float(np.quantile(boots, .05)),
                             "dF_extra12": dF(a[X], b[X]), "dF_all76": dF(a, b),
                             "opposite_frac_rand64": float(np.mean(a[R] * b[R] < 0)),
                             "corr_rand64": float(np.corrcoef(a[R], b[R])[0, 1])}
            cmp["robust"] = cmp["exact"]["dF_rand64"] >= 0.75
            rec["comparisons"][lab] = cmp
        items = []
        for k, col in enumerate(c["cols"]):
            t = texts[c["item_ids"][k]]
            if t.startswith("[user]\n"): t = t[len("[user]\n"):].split("\n[assistant]\n")[0]
            it = {"col": int(col), "kind": c["kind"][k], "item_id": c["item_ids"][k], "snippet": " ".join(t.split())[:90],
                  "base_u_exact": u["exact"][k], "base_u_fo": u["first_order"][k], "base_natural": u["natural"][k]}
            for lab in rec["comparisons"]:
                v = jobs[(name, lab)]
                it[f"sft_{lab}_exact"] = v["exact"][k]; it[f"sft_{lab}_fo"] = v["first_order"][k]; it["sft_natural"] = v["natural"][k]
            items.append(it)
        rec["items"] = items
        (WORK / f"results_{name}.json").write_text(json.dumps(rec, indent=1))
        A = rec["comparisons"]["A"]
        summary.append({"name": name, "unit": c["base_unit"], "pair": pair, "mass_rank": rec["pool"]["mass_rank"],
                        "sft_mass_rank": rec["pool"]["sft_mass_rank"], "rep_cos": rec["rep_cos_all768"],
                        "rep_cos_rand64": rec["rep_cos_rand64"], "weight_cos": A["weight_cos"],
                        "fo_dF_halves": [rec["pool"]["dF_F"], rec["pool"]["dF_H"]],
                        "ex_dF64": A["exact"]["dF_rand64"], "ex_dF64_q05": A["exact"]["dF_rand64_boot_q05"],
                        "fo_dF64": A["first_order"]["dF_rand64"], "ex_dF12": A["exact"]["dF_extra12"],
                        "ex_opp64": A["exact"]["opposite_frac_rand64"], "fo_opp64": A["first_order"]["opposite_frac_rand64"],
                        "pos_b_ex": rec["base"]["pos_exact_rand64"], "pos_b_fo": rec["base"]["pos_fo_rand64"],
                        "pos_s_ex": A["sft"]["pos_exact_rand64"], "pos_s_fo": A["sft"]["pos_fo_rand64"],
                        "agree_b": rec["base"]["sign_agree_rand64"], "agree_s": A["sft"]["sign_agree_rand64"],
                        "r_b": rec["base"]["pearson_rand64"], "r_s": A["sft"]["pearson_rand64"], "robust": A["robust"]})
    summary.sort(key=lambda s: -s["ex_dF64"])
    (WORK / "summary.json").write_text(json.dumps({"meta": meta, "refs": refs, "rows": summary}, indent=1))
    print(json.dumps(refs)); print(json.dumps(meta))
    print("name          mass  wcos    rcos   | FOdF64 exdF64 (q05) exdF12 | opp ex/fo | posB ex/fo | posS ex/fo | agreeB/S | rB/rS")
    for s in summary:
        print(f"{s['name']:13s} {s['mass_rank']:5d} {s['weight_cos']:.5f} {s['rep_cos']:.4f} | {s['fo_dF64']:.3f} {s['ex_dF64']:.3f} ({s['ex_dF64_q05']:.2f}) {s['ex_dF12']:.3f} | "
              f"{s['ex_opp64']:.2f}/{s['fo_opp64']:.2f} | {s['pos_b_ex']:.2f}/{s['pos_b_fo']:.2f} | {s['pos_s_ex']:.2f}/{s['pos_s_fo']:.2f} | "
              f"{s['agree_b']:.2f}/{s['agree_s']:.2f} | {s['r_b']:.2f}/{s['r_s']:.2f} {'ROBUST' if s['robust'] else ''}")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    main()
