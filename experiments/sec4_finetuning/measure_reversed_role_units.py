#!/usr/bin/env python3
"""Figure 1b, step 2: exact single-unit removal of 16 units of the pool (select_reversed_role_units.py), Instruction
lens: the Base unit removed in Base and the same-location unit in SFT. GPU for `run`.

Candidates (CANDS): 16 pool units chosen for high mass and effects of mostly one sign on both sides, both polarity
directions (Tulu 8 heads + 4 MLP channels, OLMo 4 heads).
Items: 64 random items shared by all candidates (seed 20261129, drawn from all 768 bank columns), plus per candidate
12 extra items = the 6 largest |first-order role| items of the Base unit and the 6 largest of the SFT unit (not in
the random set). Readout and removal: exact_unit_removal.py (float32, batch of 1).

Usage: measure_reversed_role_units.py plan | run <endpoint>   (endpoint: tulu_base | tulu_sft | olmo_base | olmo_sft)
Writes results/sec4_finetuning/reversed_role_example/plan.json (plan) and exact_<endpoint>.json (run).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["MC_MODEL_DTYPE"] = "float32"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from experiments.sec4_finetuning import exact_unit_removal as ER  # noqa: E402
from experiments.sec4_finetuning.same_location_inputs import atom_ids, checked_npy, effects_path, item_ids  # noqa: E402

SEED = 20261129
WORK = ROOT / "results/sec4_finetuning/reversed_role_example"
CANDS = [  # (name, pair, unit)
    ("t_L13_h16", "Tulu", "native/13/attention_head/16"),
    ("t_L7_h27", "Tulu", "native/7/attention_head/27"),
    ("t_L11_h23", "Tulu", "native/11/attention_head/23"),
    ("t_L11_h0", "Tulu", "native/11/attention_head/0"),
    ("t_L10_h3", "Tulu", "native/10/attention_head/3"),
    ("t_L12_h14", "Tulu", "native/12/attention_head/14"),
    ("t_L10_h2", "Tulu", "native/10/attention_head/2"),
    ("t_L13_h2", "Tulu", "native/13/attention_head/2"),
    ("t_L3_m10591", "Tulu", "native/3/mlp_channel/10591"),
    ("t_L7_m10615", "Tulu", "native/7/mlp_channel/10615"),
    ("t_L24_m8561", "Tulu", "native/24/mlp_channel/8561"),
    ("t_L1_m5017", "Tulu", "native/1/mlp_channel/5017"),
    ("o_L0_h8", "OLMo", "native/0/attention_head/8"),
    ("o_L0_h12", "OLMo", "native/0/attention_head/12"),
    ("o_L11_h5", "OLMo", "native/11/attention_head/5"),
    ("o_L7_h23", "OLMo", "native/7/attention_head/23"),
]


def random_cols():
    return sorted(int(x) for x in np.random.default_rng(SEED).choice(768, size=64, replace=False))


def plan() -> dict:
    rnd = random_cols()
    out = {}
    banks = {}
    for name, pair, u in CANDS:
        if pair not in banks:
            banks[pair] = (atom_ids(pair, "instruction"), checked_npy(effects_path(pair, "base", "instruction")),
                           checked_npy(effects_path(pair, "sft", "instruction")))
        aids, gb, gs = banks[pair]
        row = int(np.where(aids == u)[0][0])
        b, s = np.asarray(gb[row], np.float64), np.asarray(gs[row], np.float64)
        rb, rs = np.abs(b) / np.abs(b).sum(), np.abs(s) / np.abs(s).sum()
        rb[rnd] = -1; rs[rnd] = -1
        extra = []
        for j in np.argsort(-rb, kind="stable"):
            if len(extra) == 6: break
            extra.append(int(j))
        for j in np.argsort(-rs, kind="stable"):
            if len(extra) == 12: break
            if int(j) not in extra: extra.append(int(j))
        cols = rnd + extra
        ids = item_ids(pair, "instruction")
        out[name] = {"pair": pair, "row": row, "base_unit": u, "sft_units": {"A": u}, "cols": cols,
                     "kind": ["random"] * 64 + ["top_base"] * 6 + ["top_sft"] * 6,
                     "item_ids": [ids[j] for j in cols]}
    return out


def run(ek: str) -> None:
    import torch
    P = json.loads((WORK / "plan.json").read_text())
    pair, side = ER.ENDPOINTS[ek]
    jobs = []
    for name, c in P.items():
        if c["pair"] != pair: continue
        if side == "base":
            jobs.append((name, "u", c["base_unit"]))
        else:
            for lab, unit in c["sft_units"].items():
                jobs.append((name, lab, unit))
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    ep, atoms, make_item = ER.load(ek)
    item = make_item("instruction")
    t_loaded = time.time()
    cache: dict = {}
    res = {"endpoint_key": ek, "endpoint_id": f"{ER.PAIRS[pair]}:{side}", "jobs": []}
    for name, lab, unit in jobs:
        cols, iids = P[name]["cols"], P[name]["item_ids"]
        t0 = time.time()
        nat, rem, eff = ER.exact(ep, atoms, item, unit, iids, cache)
        fo = ER.first_order(pair, side, unit, cols)
        res["jobs"].append({"candidate": name, "label": lab, "unit": unit, "cols": cols, "item_ids": iids,
                            "natural": nat, "removed": rem, "exact": eff, "first_order": fo})
        e, f = np.array(eff[:64]), np.array(fo[:64])
        print(f"[{ek}] {name} {lab} {unit}: {len(iids)} items {time.time()-t0:.1f}s rand64 sign agree="
              f"{np.mean(np.sign(e)==np.sign(f)):.3f} pos exact={np.clip(e,0,None).sum()/np.abs(e).sum():.2f} "
              f"fo={np.clip(f,0,None).sum()/np.abs(f).sum():.2f}", flush=True)
    res["gpu_seconds_after_load"] = time.time() - t_loaded
    res["wall_seconds_including_load"] = time.time() - t_start
    res["peak_gpu_mem_gib"] = torch.cuda.max_memory_allocated() / 2**30
    print(f"[{ek}] compute {res['gpu_seconds_after_load']:.1f}s total {res['wall_seconds_including_load']:.1f}s "
          f"peak {res['peak_gpu_mem_gib']:.1f} GiB", flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / f"exact_{ek}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["plan", "run"])
    ap.add_argument("endpoint", nargs="?", choices=sorted(ER.ENDPOINTS))
    a = ap.parse_args()
    if a.mode == "plan":
        P = plan()
        WORK.mkdir(parents=True, exist_ok=True)
        json.dump(P, open(WORK / "plan.json", "w"), indent=1)
        for k, v in P.items(): print(k, v["row"], v["cols"][64:])
    else:
        if a.endpoint is None:
            ap.error("run needs an endpoint")
        run(a.endpoint)
