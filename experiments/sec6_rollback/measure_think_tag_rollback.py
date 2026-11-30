#!/usr/bin/env python3
"""Think-tag rollback outcomes: targeted rollback by ActDiff Base-write restoration, OLMo, Instruction lens, kappa*=.6.

For every condition (results/sec6_rollback/think_tag_rollback/selection.npz) and with Base and SFT both
resident in fp32 on one GPU:
  (1) Instruction lens, instruction/D_E5 (128): R_patched (rollback restoration, batch 8) -> residual vs Base;
  (2) General lens, general/D_E5 (128): R_patched with the same restoration -> Delta_gen vs SFT;
  (3) greedy generation on the 128 instruction/D_E5 prompts with restoration at every forward step (rollback
      generation loop, batch 16, 80 new tokens) -> <think> tag rate.
Natural R0/R1 on both lenses are computed once per process and must be bit-identical across processes/hosts.
The same generation loop without restoration gives the Base and SFT reference generations
(generations/natural.generations.jsonl), written once.
Parity: instruction-lens R_patched of G/M1/R0/D at 1% and 5% must equal the rollback readout outcome files bitwise.
Conditions are processed in the selection's execution order; finished conditions are skipped (resumable).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.sec6_rollback.load_rollback_selections import OUT, ROOT, load_e6_selection, load_selection, rel, write_json
from experiments.sec6_rollback import generate_and_score as xm
from functional_correspondence.model_effect_runtime import load_frozen_hf_endpoint  # noqa: E402

V3O = ROOT / "results/sec6_rollback/rankings/outcomes/OLMo_instruction_activation"
V4O = ROOT / "results/sec6_rollback/rankings_decomposed/outcomes/OLMo_instruction_activation"
PARITY_SCORE = {f"G@{b}": V3O / b / "unmatched_A.json" for b in ("0.01", "0.05")}
PARITY_SCORE |= {f"M1@{b}": V3O / b / "mass.json" for b in ("0.01", "0.05")}
PARITY_SCORE |= {f"R0@{b}": V3O / b / "random_A.json" for b in ("0.01", "0.05")}
PARITY_SCORE |= {f"D@{b}": V4O / b / "D_raw.json" for b in ("0.01", "0.05")}


def write_reference_generations(m0, m1, prompts, pad, eos, item_ids, device) -> None:
    """Base and SFT greedy generations without intervention (the rollback generation loop with sel=None)."""
    rows = []
    for condition, ep in (("base", m0), ("sft", m1)):
        toks = xm.decode_greedy(None, ep, prompts, pad, eos, sel=None, device=device)
        for i, t in enumerate(toks):
            s = xm.detok(ep.tokenizer, t)
            rows.append({"item_id": item_ids[i], "index": i, "condition": condition, "token_ids": t, "text": s,
                         "S1": xm.tag(s), "S2": int("</think>" in s)})
    xm.REF_GEN.parent.mkdir(parents=True, exist_ok=True)
    tmp = xm.REF_GEN.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(xm.REF_GEN)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--gpu-mem-gb", type=float, default=90.0)
    ap.add_argument("--host", default=os.uname().nodename)
    a = ap.parse_args()
    t_start = time.time()
    if os.environ.get("MC_MODEL_DTYPE") != "float32":
        raise SystemExit("X7_MC_MODEL_DTYPE_NOT_FLOAT32")
    rec, sel_idx = load_selection()
    conds = a.conditions or rec["execution_order"]
    if any(c not in sel_idx for c in conds):
        raise SystemExit("X7_UNKNOWN_CONDITION")
    _d, scores, _s = load_e6_selection("v3")
    todo = [c for c in conds if not (OUT / "outcomes" / f"{c}.json").exists()]
    print(json.dumps({"host": a.host, "todo": todo}), flush=True)
    if not todo:
        return 0

    device = torch.device(a.device)
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_mem_gb * 2**30 / total), device)
    torch.use_deterministic_algorithms(True)
    axes = xm.load_axes()
    m0 = load_frozen_hf_endpoint(xm.CONFIG, f"{xm.EDGE}:base", device=device)
    m1 = load_frozen_hf_endpoint(xm.CONFIG, f"{xm.EDGE}:sft", device=device)
    for ep in (m0, m1):
        if next(ep.model.parameters()).dtype is not torch.float32:
            raise SystemExit("X7_DTYPE")
    lens = {L: xm.build_lens_items(m0, m1, axes, L) for L in ("instruction", "general")}
    prompts = xm.build_prompts(m0, m1, axes)
    pad, eos = xm.pad_eos(m0, m1)
    run = {"experiment": "X7_TARGETED_ROLLBACK",
           "items": rel(xm.ITEMS),
           "endpoint_ids": [m0.endpoint_id, m1.endpoint_id], "model_dtype": "float32",
           "env": {k: os.environ.get(k) for k in ("MC_MODEL_DTYPE", "CUBLAS_WORKSPACE_CONFIG")},
           "score_batch": xm.SCORE_BATCH, "gen_batch": xm.GEN_BATCH, "max_new_tokens": xm.MAX_NEW}

    # Natural values (both lenses) + checks.
    t0 = time.time()
    nat = {}
    for L, (i0, i1, bt) in lens.items():
        nat[L] = {"R0": xm.score_natural(m0.model, i0, bt), "R1": xm.score_natural(m1.model, i1, bt)}
    v3nat = json.loads((V3O / "natural.json").read_text())
    nat_checks = {"instruction_R0_R1_bitwise_equal_E6_v3_natural": v3nat["R0"] == nat["instruction"]["R0"]
                  and v3nat["R1"] == nat["instruction"]["R1"] and v3nat["item_ids"] == axes["instruction"]}
    npath = OUT / "outcomes/natural.json"
    if npath.exists():
        old = json.loads(npath.read_text())
        if any(old[L]["R0"] != nat[L]["R0"] or old[L]["R1"] != nat[L]["R1"] for L in nat):
            raise SystemExit("X7_NATURAL_NOT_BITWISE_ACROSS_PROCESSES")
    else:
        write_json(npath, {"run": run, "item_ids": {L: axes[L] for L in nat}, "checks": nat_checks,
                           **{L: nat[L] for L in nat}})
    print(json.dumps({"stage": "natural", "checks": nat_checks, "s": time.time() - t0}), flush=True)
    if not xm.REF_GEN.exists():
        t0 = time.time()
        write_reference_generations(m0, m1, prompts, pad, eos, axes["instruction"], device)
        print(json.dumps({"stage": "reference_generations", "s": time.time() - t0}), flush=True)

    delta = np.array(nat["instruction"]["R1"]) - np.array(nat["instruction"]["R0"])
    tok = m1.tokenizer
    (OUT / "outcomes/claims").mkdir(parents=True, exist_ok=True)
    for c in todo:
        if (OUT / "outcomes" / f"{c}.json").exists():
            continue
        try:  # same-host concurrency: one process per condition
            os.close(os.open(OUT / "outcomes/claims" / f"{c}.{a.host}", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        t0 = time.time()
        idx = sel_idx[c]
        atoms = xm.atoms_from_indices(idx, scores)
        sel = xm.selection_layers(atoms, m1, device)
        i0, i1, bt = lens["instruction"]
        r_ins = xm.score_restored(m0, m1, i0, i1, bt, sel)
        g0, g1, gb = lens["general"]
        r_gen = xm.score_restored(m0, m1, g0, g1, gb, sel)
        t1 = time.time()
        toks = xm.decode_greedy(m0, m1, prompts, pad, eos, sel=sel, device=device)
        t2 = time.time()
        texts = [xm.detok(tok, t) for t in toks]
        gpath = OUT / "generations" / f"{c.replace('@', '_at_')}.generations.jsonl"
        gpath.parent.mkdir(parents=True, exist_ok=True)
        with gpath.open("w") as fh:
            for i, (t, s) in enumerate(zip(toks, texts, strict=True)):
                fh.write(json.dumps({"item_id": axes["instruction"][i], "index": i, "condition": c, "token_ids": t,
                                     "text": s, "S1": xm.tag(s), "S2": int("</think>" in s)}) + "\n")
        parity = {}
        if c in PARITY_SCORE:
            old = json.loads(PARITY_SCORE[c].read_text())
            parity["instruction_R_patched_bitwise_equal_E6"] = old["R_patched"] == r_ins
            parity["instruction_max_abs_diff_E6"] = float(np.max(np.abs(np.array(old["R_patched"]) - np.array(r_ins))))
            parity["E6_file"] = rel(PARITY_SCORE[c])
        resid = np.array(r_ins) - np.array(nat["instruction"]["R0"])
        gc, da = xm.gamma_delta_registered(delta, resid)
        dgen = float(np.mean(np.array(r_gen) - np.array(nat["general"]["R1"])))
        doc = {"run": {**run, "condition": c, "k": int(idx.size), "host": a.host},
               "condition": c, "state": "COMPLETE",
               "intervention": {"atoms": len(atoms), "layers_touched": len(sel),
                                "mlp_channels": int(sum(v.channels.numel() for v in sel.values())),
                                "attention_heads": int(sum(v.heads.numel() for v in sel.values()))},
               "instruction": {"item_ids": axes["instruction"], "R_patched": r_ins, "residual_e": resid.tolist()},
               "general": {"item_ids": axes["general"], "R_patched": r_gen},
               "generation": {"path": rel(gpath), "S1_k": int(sum(xm.tag(s) for s in texts)),
                              "n": len(texts)},
               "point": {"gamma_C": gc, "delta_A": da, "Delta_gen": dgen,
                         "tags_remaining": int(sum(xm.tag(s) for s in texts))},
               "parity": parity, "seconds": {"scoring": t1 - t0, "generation": t2 - t1}}
        write_json(OUT / "outcomes" / f"{c}.json", doc)
        print(json.dumps({"stage": "condition", "c": c, **doc["point"], "parity": parity,
                          "s": time.time() - t0}), flush=True)
    write_json(OUT / f"outcomes/run_{a.host}_{int(time.time())}.json",
               {"host": a.host, "conditions": todo, "seconds": time.time() - t_start,
                "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device))})
    print(json.dumps({"state": "COMPLETE", "s": time.time() - t_start}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
