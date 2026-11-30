#!/usr/bin/env python3
"""Exact check of the first-order same-location role distances (Appendix E.1), step 2: exact single-unit removal
of the planned units (plan_exact_role_check.py) in Base and of their same-location units in SFT. GPU.

Readout and removal: exact_unit_removal.py (float32, batch of 1, no padding); effect = natural - removed (the sign
of the first-order bank). Both lenses of an endpoint are run in one call.

Usage: run_exact_role_check.py {validate,run} <endpoint>   (endpoint: tulu_base | tulu_sft | olmo_base | olmo_sft)
  validate  2 units per lens x 4 items, run twice (determinism), printed next to the first-order values
  run       all planned units of the endpoint; appends to results/sec4_finetuning/exact_role_check/exact_<endpoint>.jsonl
            (resumable: units already in the file are skipped) and a line to timing.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["MC_MODEL_DTYPE"] = "float32"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from experiments.sec4_finetuning import exact_unit_removal as ER  # noqa: E402
from experiments.sec4_finetuning.same_location_inputs import checked_npy, effects_path  # noqa: E402

WORK = ROOT / "results/sec4_finetuning/exact_role_check"


def jobs_for(ek: str, P: dict, validate: bool = False):
    pair, side = ER.ENDPOINTS[ek]
    jobs = []
    for cell, c in P["cells"].items():
        if c["pair"] != pair: continue
        units = c["units"]
        if validate:
            mlp = next(u for u in units if u["type"] == "mlp_channel")
            head = next(u for u in units if u["type"] == "attention_head")
            for u in (mlp, head):
                jobs.append((cell, c["lens"], u["atom_id"], u["row"], "set1", c["set1_cols"][:4], c["set1_item_ids"][:4]))
            continue
        for u in units:  # the same-location SFT unit has the same atom id / row as the Base unit
            jobs.append((cell, c["lens"], u["atom_id"], u["row"], "set1", c["set1_cols"], c["set1_item_ids"]))
        for u in units:
            if u["reliability"]:
                jobs.append((cell, c["lens"], u["atom_id"], u["row"], "set2", c["set2_cols"], c["set2_item_ids"]))
    return jobs


def main(mode: str, ek: str):
    import torch
    P = json.loads((WORK / "plan.json").read_text())
    pair, side = ER.ENDPOINTS[ek]
    jobs = jobs_for(ek, P, validate=(mode == "validate"))
    out = WORK / (f"validate_{ek}.jsonl" if mode == "validate" else f"exact_{ek}.jsonl")
    done = set()
    if mode == "run" and out.is_file():
        for line in out.read_text().splitlines():
            r = json.loads(line); done.add((r["cell"], r["atom_id"], r["set"]))
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    ep, atoms, make_item = ER.load(ek)
    t_loaded = time.time()
    items = {lens: make_item(lens) for lens in ("general", "instruction")}
    caches = {lens: {} for lens in ("general", "instruction")}
    banks = {}
    reps = 2 if mode == "validate" else 1
    with open(out, "a") as fh:
        for cell, lens, aid, row, sname, cols, iids in jobs:
            if (cell, aid, sname) in done: continue
            if lens not in banks:
                banks[lens] = checked_npy(effects_path(pair, side, lens))
            fo = [float(x) for x in np.asarray(banks[lens][row], np.float64)[cols]]
            for rep in range(reps):
                t0 = time.time()
                if rep > 0:
                    caches[lens].clear()  # validation repeat recomputes natural too
                nat, rem, eff = ER.exact(ep, atoms, items[lens], aid, iids, caches[lens])
                e, f = np.array(eff), np.array(fo)
                rec = {"endpoint": ek, "cell": cell, "lens": lens, "atom_id": aid, "row": row, "set": sname, "rep": rep,
                       "cols": cols, "item_ids": iids, "natural": nat, "removed": rem, "exact": eff, "first_order": fo,
                       "seconds": time.time() - t0}
                fh.write(json.dumps(rec) + "\n"); fh.flush()
                r = np.corrcoef(e, f)[0, 1] if len(e) > 2 else float("nan")
                print(f"[{ek}] {cell.split('__')[0][3:7]}/{lens[:4]} {aid} {sname} rep{rep}: {len(iids)} it {time.time()-t0:.1f}s "
                      f"agree={np.mean(np.sign(e)==np.sign(f)):.2f} r={r:.3f} med|ex|={np.median(np.abs(e)):.2e} "
                      f"med|fo|={np.median(np.abs(f)):.2e}", flush=True)
                if mode == "validate":
                    for j in range(len(iids)):
                        print(f"     col {cols[j]:4d} nat={nat[j]:+.6f} rem={rem[j]:+.6f} ex={eff[j]:+.4e} fo={fo[j]:+.4e}", flush=True)
    meta = {"endpoint": ek, "mode": mode, "n_jobs": len(jobs), "n_skipped_done": len(done),
            "seconds_after_load": time.time() - t_loaded, "wall_seconds": time.time() - t_start,
            "peak_gpu_mem_gib": torch.cuda.max_memory_allocated() / 2**30}
    with open(WORK / "timing.jsonl", "a") as fh:
        fh.write(json.dumps(meta) + "\n")
    print(f"[{ek}] done {meta}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validate", "run"])
    ap.add_argument("endpoint", choices=sorted(ER.ENDPOINTS))
    a = ap.parse_args()
    main(a.mode, a.endpoint)
