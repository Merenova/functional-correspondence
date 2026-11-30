#!/usr/bin/env python3
"""Figure 1b, step 3: weight cosine between each candidate Base unit and its same-location SFT unit, with the
definition of find_weight_nearest_units.py (concatenated gate row, up row and down column for an MLP channel; q, k, v,
o slices for a head, GQA-shared k/v), float64; also the cosine of each block. CPU; reads the checkpoints.

Reads results/sec4_finetuning/reversed_role_example/plan.json; writes weight_cos.json next to it.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.sec4_finetuning.find_weight_nearest_units import MODELS, Ckpt, parse  # noqa: E402

PAIRS = {"OLMo": "E4_OLMO_7B_BASE_TO_SFT", "Tulu": "E4_TULU_8B_BASE_TO_SFT"}
WORK = ROOT / "results/sec4_finetuning/reversed_role_example"


def main():
    plan = json.loads((WORK / "plan.json").read_text())
    units = [[c["pair"], c["base_unit"], us] for c in plan.values() for us in c["sft_units"].values()]
    out = []
    ck = {}
    cos = lambda x, y: float(x @ y / (torch.linalg.vector_norm(x) * torch.linalg.vector_norm(y)))
    for pair, ub, us in units:
        P = PAIRS[pair]
        if P not in ck: ck[P] = tuple(Ckpt(*MODELS[P][s]) for s in ("base", "sft"))
        base, sft = ck[P]
        def vec(c, a):
            l, kind, i = parse(a); T = c.layer(l)
            if kind == "mlp_channel":
                bl = {"gate": T["gate"][i], "up": T["up"][i], "down": T["down"][:, i]}
            else:
                bl = dict(zip(("q", "k", "v", "o"), [b.reshape(-1) for b in c.head_blocks(T, i)]))
            return torch.cat(list(bl.values())), bl
        xb, bb = vec(base, ub); xs, bs = vec(sft, us)
        rec = {"pair": pair, "base_unit": ub, "sft_unit": us, "weight_cos": cos(xb, xs),
               "block_cos": {k: cos(bb[k], bs[k]) for k in bb}}
        print(rec, flush=True); out.append(rec)
    json.dump(out, open(WORK / "weight_cos.json", "w"), indent=1)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    main()
