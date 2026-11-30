#!/usr/bin/env python3
"""Benchmark generations (IFEval, GSM8K) under restoration and weight reversion.

One worker per GPU and lineage: loads Base + SFT (fp32, both resident), claims (lineage, condition, set, chunk) jobs
in fixed priority order via O_EXCL claim files, writes one jsonl per job.  Generation = the rollback loop
(generate_and_score.decode_greedy, unchanged), batch 8, 1024 new tokens (as generate_long_responses.py).  Conditions:
  SFT / Base                    plain greedy
  G/M1/I/R0@0.01                Base-write activation restoration (ActivationBasePatch; OLMo post-norm, Llama raw)
  WR-G/WR-M1@0.01 (OLMo only)   permanent Base weight reversion of the owned parameters (mask_unit_weights.unit_masks), no hooks
Tulu workers first run (or wait for) the restoration parity gate.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.sec6_rollback.load_rollback_selections import ROOT, write_json  # noqa: E402
from experiments.sec6_rollback import generate_and_score as xm  # noqa: E402
from experiments.sec6_rollback.mask_unit_weights import unit_masks  # noqa: E402
from functional_correspondence.model_effect_runtime import load_frozen_hf_endpoint  # noqa: E402
from functional_correspondence.rollback_runtime import weight_base_reversion  # noqa: E402

OUT = ROOT / "results/sec6_rollback/benchmark_generations"
X20 = ROOT / "results/sec6_rollback/long_generations"
BATCH, CHUNK, MAX_MAIN = 8, 32, 1024
EDGES = {"olmo": "E4_OLMO_7B_BASE_TO_SFT", "tulu": "E4_TULU_8B_BASE_TO_SFT"}
TAGS = {"olmo": "OLMo_instruction_activation", "tulu": "Tulu_instruction_activation"}
PATCH = {"G@0.01", "M1@0.01", "I@0.01", "R0@0.01"}
WR = {"WR-G@0.01": "G@0.01", "WR-M1@0.01": "M1@0.01"}


def fname(c):
    return c.replace("@", "_at_")


def job_list(lin, sizes):
    ch = lambda s: range((sizes[s] + CHUNK - 1) // CHUNK)  # noqa: E731
    six = ("G@0.01", "M1@0.01", "SFT", "Base", "I@0.01", "R0@0.01")
    if lin == "tulu":
        out = [("ifeval", c, k) for c in six for k in ch("ifeval")]
        out += [("gsm8k", c, k) for c in ("SFT", "Base", "G@0.01", "M1@0.01", "I@0.01", "R0@0.01") for k in ch("gsm8k")]
        return out
    out = [(s, c, k) for c in ("WR-G@0.01", "WR-M1@0.01") for s in ("ifeval", "dolci") for k in ch(s)]
    out += [(s, "I@0.01", k) for s in ("ifeval", "dolci") for k in ch(s)]
    out += [("gsm8k", c, k) for c in ("SFT", "Base", "G@0.01", "M1@0.01", "WR-G@0.01", "WR-M1@0.01", "I@0.01", "R0@0.01")
            for k in ch("gsm8k")]
    return out


def load_units(lin):
    z = np.load(OUT / "selection.npz")
    from experiments.sec6_rollback.select_benchmark_units import e6_selection  # noqa: E402
    _doc, scores, _sel = e6_selection("v3", TAGS[lin])
    sel = {}
    for c in PATCH:
        sel[c] = np.asarray(z[f"{lin}__{c}"], np.int64)
    return sel, scores


def tok_both(m0, m1, text):
    a = m0.tokenizer(text, add_special_tokens=False)["input_ids"]
    b = m1.tokenizer(text, add_special_tokens=False)["input_ids"]
    if a != b:
        raise SystemExit("X26_PROMPT_TOKEN_MISMATCH")
    return b


def prompt_sets(lin, m0, m1):
    split = json.loads((X20 / "inputs/ifeval_split.json").read_text())
    rows = {int(r["key"]): r for r in map(json.loads, (X20 / "inputs/ifeval_input_data.jsonl").read_text().splitlines())}
    sets = {"ifeval": ([str(k) for k in split["eval_keys"]],
                       [tok_both(m0, m1, "[user]\n" + rows[k]["prompt"] + "\n[assistant]\n") for k in split["eval_keys"]])}
    g = [json.loads(l) for l in (OUT / "inputs/gsm8k_200.jsonl").read_text().splitlines()]
    sets["gsm8k"] = ([r["key"] for r in g], [tok_both(m0, m1, "[user]\n" + r["question"] + "\n[assistant]\n") for r in g])
    if lin == "olmo":
        axes = xm.load_axes()
        ids = axes["instruction"]
        sets["dolci"] = (list(ids), [tok_both(m0, m1, axes["evidence"][i].canonical_utf8[: axes["evidence"][i].assistant_intervals[0][0]].decode("utf-8")) for i in ids])
    return sets


def prefill_logits(m0, m1, batch, pad, device, sel):
    L = max(len(b) for b in batch)
    ids = torch.full((len(batch), L), pad, dtype=torch.long, device=device)
    att = torch.zeros((len(batch), L), dtype=torch.long, device=device)
    for j, b in enumerate(batch):
        ids[j, L - len(b):] = torch.tensor(b, device=device)
        att[j, L - len(b):] = 1
    pos = (att.cumsum(-1) - 1).clamp_min(0)
    with torch.no_grad():
        if sel is None:
            return m1.model(input_ids=ids, attention_mask=att, position_ids=pos).logits[:, -1].float()
        with xm.NaturalCapture(m0.model, schema_family=m0.schema_family, selections=sel) as cap:
            m0.model(input_ids=ids, attention_mask=att, position_ids=pos)
        with xm.ActivationBasePatch(m0.model, m1.model, schema_family=m1.schema_family, selections=sel, base_capture=cap):
            return m1.model(input_ids=ids, attention_mask=att, position_ids=pos).logits[:, -1].float()


def parity(m0, m1, scores, prom, pad, eos, device):
    smoke = os.environ.get("X26_SMOKE") == "1"
    p = prom[:2] if smoke else prom[:8]
    xm.MAX_NEW = 4 if smoke else 32
    allsel = xm.selection_layers(xm.atoms_from_indices(np.arange(len(scores["atom_ids"])), scores), m1, device)
    t = {"SFT": xm.decode_greedy(None, m1, p, pad, eos, batch_size=8, device=device),
         "Base": xm.decode_greedy(None, m0, p, pad, eos, batch_size=8, device=device),
         "empty": xm.decode_greedy(m0, m1, p, pad, eos, sel={}, batch_size=8, device=device),
         "self_all": xm.decode_greedy(m1, m1, p, pad, eos, sel=allsel, batch_size=8, device=device),
         "base_all": xm.decode_greedy(m0, m1, p, pad, eos, sel=allsel, batch_size=8, device=device)}
    l_sft = prefill_logits(None, m1, p, pad, device, None)
    l_base = prefill_logits(None, m0, p, pad, device, None)
    l_self = prefill_logits(m1, m1, p, pad, device, allsel)
    l_ball = prefill_logits(m0, m1, p, pad, device, allsel)
    V = min(l_sft.shape[-1], l_base.shape[-1])  # Tulu SFT has 8 added tokens
    l_sft, l_base, l_self, l_ball = (x[..., :V] for x in (l_sft, l_base, l_self, l_ball))

    def tok_agree(a, b):
        return float(np.mean([np.mean([x == y for x, y in zip(u, v)]) if min(len(u), len(v)) else 0.0 for u, v in zip(a, b)]))
    res = {"n_prompts": 8, "max_new": 32,
           "a_empty_token_identical_to_SFT": t["empty"] == t["SFT"],
           "b_self_all_token_identical_to_SFT": t["self_all"] == t["SFT"],
           "b_self_all_first_step_max_abs_logit_diff": float((l_self - l_sft).abs().max()),
           "c_base_all_first_top1_agree_base": float((l_ball.argmax(-1) == l_base.argmax(-1)).float().mean()),
           "c_base_all_first_top1_agree_sft": float((l_ball.argmax(-1) == l_sft.argmax(-1)).float().mean()),
           "c_base_all_token_agree_base": tok_agree(t["base_all"], t["Base"]),
           "c_base_all_token_agree_sft": tok_agree(t["base_all"], t["SFT"]),
           "c_base_all_first_step_max_abs_logit_diff_vs_base": float((l_ball - l_base).abs().max()),
           "sft_vs_base_first_top1_agree": float((l_base.argmax(-1) == l_sft.argmax(-1)).float().mean()),
           "sft_vs_base_token_agree": tok_agree(t["SFT"], t["Base"]),
           "texts": {k: [xm.detok(m1.tokenizer, x) for x in v[:3]] for k, v in t.items()}}
    res["PASS"] = bool(res["a_empty_token_identical_to_SFT"] and res["b_self_all_token_identical_to_SFT"]
                       and res["b_self_all_first_step_max_abs_logit_diff"] < 1e-3)
    del allsel
    torch.cuda.empty_cache()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lineage", choices=("olmo", "tulu"), required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--worker", default="w0")
    ap.add_argument("--gpu-mem-gb", type=float, default=94.0)
    ap.add_argument("--stop-utc", default="", help="stop claiming jobs at this UTC time of day, HH:MM (default: no cutoff)")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if os.environ.get("MC_MODEL_DTYPE") != "float32":
        raise SystemExit("X26_MC_MODEL_DTYPE_NOT_FLOAT32")
    lin = a.lineage
    sel_idx, scores = load_units(lin)
    device = torch.device(a.device)
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_mem_gb * 2**30 / total), device)
    torch.use_deterministic_algorithms(True)
    cfgp = xm.CONFIG
    m0 = load_frozen_hf_endpoint(cfgp, f"{EDGES[lin]}:base", device=device)
    m1 = load_frozen_hf_endpoint(cfgp, f"{EDGES[lin]}:sft", device=device)
    for ep in (m0, m1):
        if next(ep.model.parameters()).dtype is not torch.float32:
            raise SystemExit("X26_DTYPE")
    sets = prompt_sets(lin, m0, m1)
    pad, eos = xm.pad_eos(m0, m1)
    tok = m1.tokenizer
    run = {"experiment": "X26_BEHAVIOR_FOLLOWUP", "lineage": lin, "endpoint_ids": [m0.endpoint_id, m1.endpoint_id],
           "schema_family": [m0.schema_family, m1.schema_family], "model_dtype": "float32", "pad": pad, "eos": eos,
           "env": {k: os.environ.get(k) for k in ("MC_MODEL_DTYPE", "CUBLAS_WORKSPACE_CONFIG", "CUDA_VISIBLE_DEVICES")},
           "batch": BATCH, "chunk": CHUNK, "max_new": MAX_MAIN,
           "host": os.uname().nodename, "worker": a.worker}
    write_json(OUT / f"logs/run_{lin}_{a.worker}.json", run)
    todo = job_list(lin, {s: len(v[0]) for s, v in sets.items()})
    print(json.dumps({"worker": a.worker, "lineage": lin, "n_jobs": len(todo), "pad": pad, "eos": eos,
                      "sets": {s: len(v[0]) for s, v in sets.items()}}), flush=True)
    if a.dry:
        return 0
    if os.environ.get("X26_SMOKE") == "1":
        res = parity(m0, m1, scores, sets["ifeval"][1], pad, eos, device)
        print(json.dumps(res, indent=1), flush=True)
        return 0
    (OUT / "claims").mkdir(parents=True, exist_ok=True)
    if lin == "tulu":
        pp = OUT / "logs/parity_tulu.json"
        try:
            os.close(os.open(OUT / "claims/parity_tulu", os.O_CREAT | os.O_EXCL))
            t0 = time.time()
            res = parity(m0, m1, scores, sets["ifeval"][1], pad, eos, device)
            res["seconds"] = time.time() - t0
            write_json(pp, res)
            print(json.dumps({k: v for k, v in res.items() if k != "texts"}), flush=True)
        except FileExistsError:
            while not pp.exists():
                time.sleep(20)
        if not json.loads(pp.read_text())["PASS"]:
            raise SystemExit("X26_TULU_PARITY_FAILED")
    ids, cls, layer, coord = None, None, None, None
    if lin == "olmo":
        ids = [str(v) for v in scores["atom_ids"].tolist()]
        cls = [str(v) for v in scores["atom_class"].tolist()]
        layer = np.asarray(scores["atom_layer"], np.int64)
        coord = np.array([int(i.rsplit("/", 1)[1]) for i in ids], np.int64)
        cfg = m1.model.config
        hd = int(m1.model.model.layers[0].self_attn.head_dim)
        nh, nkv = int(cfg.num_attention_heads), int(cfg.num_key_value_heads)
        p0, p1 = dict(m0.model.named_parameters()), dict(m1.model.named_parameters())
    sels, wr_checked = {}, False
    hh, mm = map(int, a.stop_utc.split(":")) if a.stop_utc else (None, None)
    for s, c, k in todo:
        g = time.gmtime()
        if hh is not None and g.tm_hour * 60 + g.tm_min >= hh * 60 + mm:
            print(json.dumps({"stop": "deadline", "utc": time.strftime("%H:%M:%S", g)}), flush=True)
            break
        path = OUT / "generations" / lin / s / fname(c) / f"chunk_{k:02d}.jsonl"
        if path.exists():
            continue
        try:
            os.close(os.open(OUT / "claims" / f"{lin}__{s}__{fname(c)}__{k:02d}", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        t0 = time.time()
        keys, prom = sets[s]
        lo, hi = k * CHUNK, min((k + 1) * CHUNK, len(keys))
        xm.MAX_NEW = MAX_MAIN
        extra = {}
        if c in PATCH:
            if c not in sels:
                sels[c] = xm.selection_layers(xm.atoms_from_indices(sel_idx[c], scores), m1, device)
            toks = xm.decode_greedy(m0, m1, prom[lo:hi], pad, eos, sel=sels[c], batch_size=BATCH, device=device)
        elif c in WR:
            masks = unit_masks(sel_idx[WR[c]], cls, layer, coord, head_dim=hd, n_heads=nh, n_kv_heads=nkv)
            with weight_base_reversion(m0.model, m1.model, masks) as counts:
                ok = all((not r or torch.equal(p1[n][r], p0[n][r])) and (not cc or torch.equal(p1[n][:, cc], p0[n][:, cc]))
                         for n, (r, cc) in masks.items())
                if not ok:
                    raise SystemExit("X26_WR_NOT_APPLIED")
                toks = xm.decode_greedy(None, m1, prom[lo:hi], pad, eos, sel=None, batch_size=BATCH, device=device)
            extra = {"wr_union_parameter_elements": int(sum(counts.values())), "wr_tensors": len(masks)}
            if not wr_checked:  # restored SFT == long-generation SFT (first batch of IFEval chunk 0, first 32 tokens)
                ref = X20 / "generations/ifeval/SFT/chunk_00.jsonl"
                xm.MAX_NEW = 32
                t8 = xm.decode_greedy(None, m1, sets["ifeval"][1][:8], pad, eos, batch_size=8, device=device)
                xm.MAX_NEW = MAX_MAIN
                chk = {"ref_exists": ref.exists()}
                if ref.exists():
                    rr = [json.loads(l) for l in ref.read_text().splitlines()][:8]
                    chk["first32_identical"] = sum(x == r["token_ids"][:32] for x, r in zip(t8, rr))
                write_json(OUT / f"logs/wr_restore_check_{a.worker}.json", chk)
                wr_checked = True
        else:
            toks = xm.decode_greedy(None, m1 if c == "SFT" else m0, prom[lo:hi], pad, eos, sel=None,
                                    batch_size=BATCH, device=device)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("w") as fh:
            for i, t in enumerate(toks):
                fh.write(json.dumps({"lineage": lin, "set": s, "condition": c, "key": keys[lo + i], "index": lo + i,
                                     "n_prompt_tokens": len(prom[lo + i]), "token_ids": t,
                                     "eos": bool(t and t[-1] == eos), "text": xm.detok(tok, t)}) + "\n")
        os.replace(tmp, path)
        print(json.dumps({"job": f"{lin}/{s}/{c}/{k}", "s": round(time.time() - t0, 1), **extra,
                          "mean_len": sum(map(len, toks)) / len(toks),
                          "peak_gb": round(torch.cuda.max_memory_allocated(device) / 2**30, 1) if device.type == "cuda" else 0,
                          "utc": time.strftime("%H:%M:%S", time.gmtime())}), flush=True)
    write_json(OUT / f"logs/done_{lin}_{a.worker}.json", {"utc": time.strftime("%H:%M:%S", time.gmtime())})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
