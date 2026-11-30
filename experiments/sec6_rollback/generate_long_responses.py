#!/usr/bin/env python3
"""Long-form greedy generations under the think-tag rollback conditions.

One worker per GPU: loads OLMo Base + SFT (fp32) once, then claims jobs (condition, prompt set, chunk of 32 prompts)
in fixed priority order via O_EXCL claim files and writes one jsonl per job.  Generation = the rollback loop
(generate_and_score.decode_greedy, unchanged) with MAX_NEW and batch size set here.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.sec6_rollback.load_rollback_selections import ROOT, load_e6_selection, load_selection, write_json  # noqa: E402
from experiments.sec6_rollback import generate_and_score as xm  # noqa: E402
from functional_correspondence.model_effect_runtime import load_frozen_hf_endpoint  # noqa: E402

OUT = ROOT / "results/sec6_rollback/long_generations"
IFE = OUT / "inputs/ifeval_input_data.jsonl"
SPLIT = OUT / "inputs/ifeval_split.json"
BATCH = 8
CHUNK = 32
MAX_MAIN = 1024
MAX_FIT = 48
CONDS = ("G@0.01", "M1@0.01", "SFT", "Base", "R0@0.01", "D@0.01")   # fixed priority order
PATCHED = {"G@0.01", "M1@0.01", "D@0.01", "R0@0.01"}


def tok_both(m0, m1, text):
    a = m0.tokenizer(text, add_special_tokens=False)["input_ids"]
    b = m1.tokenizer(text, add_special_tokens=False)["input_ids"]
    if a != b:
        raise SystemExit("X20_PROMPT_TOKEN_MISMATCH")
    return b


def prompt_sets(m0, m1, axes):
    """{set: (keys, token id lists)} in fixed order."""
    def dolci(ids):
        out = []
        for iid in ids:
            e = axes["evidence"][iid]
            out.append(tok_both(m0, m1, e.canonical_utf8[: e.assistant_intervals[0][0]].decode("utf-8")))
        return list(ids), out
    split = json.loads(SPLIT.read_text())
    rows = {int(r["key"]): r for r in map(json.loads, IFE.read_text().splitlines())}

    def ife(keys):
        return [str(k) for k in keys], [tok_both(m0, m1, "[user]\n" + rows[k]["prompt"] + "\n[assistant]\n") for k in keys]
    auth = axes["dolci_exact"]
    sets = {"dolci": dolci(axes["instruction"]), "ifeval": ife(split["eval_keys"]),
            "fit_ifeval": ife(split["fit_keys"]), "fit_dolci": dolci(auth)}
    return sets


def jobs(sets):
    out = []
    for s in ("fit_ifeval", "fit_dolci"):
        for c in ("SFT", "Base"):
            for k in range(0, len(sets[s][0]), CHUNK):
                out.append((c, s, k // CHUNK))
    for c in CONDS:
        for s in ("dolci", "ifeval"):
            for k in range(0, len(sets[s][0]), CHUNK):
                out.append((c, s, k // CHUNK))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--worker", default="w0")
    ap.add_argument("--gpu-mem-gb", type=float, default=94.0)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if os.environ.get("MC_MODEL_DTYPE") != "float32":
        raise SystemExit("X20_MC_MODEL_DTYPE_NOT_FLOAT32")
    host = os.uname().nodename
    _rec, sel_idx = load_selection()
    _d, scores, _s = load_e6_selection("v3")
    device = torch.device(a.device)
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_mem_gb * 2**30 / total), device)
    torch.use_deterministic_algorithms(True)
    axes = xm.load_axes()
    from functional_correspondence.exact_removal_items import load_exact_e5_items
    auth = load_exact_e5_items(xm.ITEMS, parent_manifest=axes["manifest"])
    axes["dolci_exact"] = list(auth.split_ids["instruction"]["D_exact"])
    m0 = load_frozen_hf_endpoint(xm.CONFIG, f"{xm.EDGE}:base", device=device)
    m1 = load_frozen_hf_endpoint(xm.CONFIG, f"{xm.EDGE}:sft", device=device)
    for ep in (m0, m1):
        if next(ep.model.parameters()).dtype is not torch.float32:
            raise SystemExit("X20_DTYPE")
    sets = prompt_sets(m0, m1, axes)
    pad, eos = xm.pad_eos(m0, m1)
    tok = m1.tokenizer
    run = {"experiment": "X20_ROLLBACK_BEHAVIOR",
           "endpoint_ids": [m0.endpoint_id, m1.endpoint_id], "model_dtype": "float32",
           "env": {k: os.environ.get(k) for k in ("MC_MODEL_DTYPE", "CUBLAS_WORKSPACE_CONFIG", "CUDA_VISIBLE_DEVICES")},
           "batch": BATCH, "chunk": CHUNK, "max_new_main": MAX_MAIN, "max_new_fit": MAX_FIT,
           "host": host, "worker": a.worker}
    write_json(OUT / f"logs/run_{a.worker}.json", run)
    todo = jobs(sets)
    print(json.dumps({"worker": a.worker, "n_jobs": len(todo), "sets": {s: len(v[0]) for s, v in sets.items()}}), flush=True)
    if a.dry:
        return 0
    sels = {}
    (OUT / "claims").mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    for c, s, k in todo:
        name = f"{s}__{c.replace('@', '_at_')}__{k:02d}"
        path = OUT / "generations" / s / f"{c.replace('@', '_at_')}" / f"chunk_{k:02d}.jsonl"
        if path.exists():
            continue
        try:
            os.close(os.open(OUT / "claims" / f"{name}", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        t0 = time.time()
        keys, prom = sets[s]
        lo, hi = k * CHUNK, min((k + 1) * CHUNK, len(keys))
        xm.MAX_NEW = MAX_FIT if s.startswith("fit_") else MAX_MAIN
        if c in PATCHED:
            if c not in sels:
                sels[c] = xm.selection_layers(xm.atoms_from_indices(sel_idx[c], scores), m1, device)
            toks = xm.decode_greedy(m0, m1, prom[lo:hi], pad, eos, sel=sels[c], batch_size=BATCH, device=device)
        else:
            toks = xm.decode_greedy(None, m1 if c == "SFT" else m0, prom[lo:hi], pad, eos, sel=None,
                                    batch_size=BATCH, device=device)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("w") as fh:
            for i, t in enumerate(toks):
                fh.write(json.dumps({"set": s, "condition": c, "key": keys[lo + i], "index": lo + i,
                                     "n_prompt_tokens": len(prom[lo + i]), "token_ids": t,
                                     "eos": bool(t and t[-1] == eos), "text": xm.detok(tok, t)}) + "\n")
        os.replace(tmp, path)
        print(json.dumps({"job": name, "s": round(time.time() - t0, 1), "max_new": xm.MAX_NEW,
                          "mean_len": sum(map(len, toks)) / len(toks),
                          "peak_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 1),
                          "utc": time.strftime("%H:%M:%S", time.gmtime())}), flush=True)
    write_json(OUT / f"logs/done_{a.worker}.json", {"seconds": time.time() - t_start,
                                                     "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device))})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
