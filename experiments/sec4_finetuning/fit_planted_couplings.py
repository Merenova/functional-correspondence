#!/usr/bin/env python3
"""Planted-at-scale test, step 2 (needs cuPDLPx): LP at kappa .60/.65 on the full edge set (K<kappa) and at .70 on the truncated-32 set.
Writes results/sec4_finetuning/planted_at_scale/lp_<run>_k<kappa>.npz (+ .json); x is indexed on `sel` of that set."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.sec4_finetuning.solve_edge_lp import solve  # noqa: E402

WORK = ROOT / "results/sec4_finetuning/planted_at_scale"
PLAN = ((0.60, ""), (0.65, ""), (0.70, "_t"))


def main() -> int:
    for run in sys.argv[1:]:
        z = np.load(WORK / f"{run}.npz")
        M0, M1, n = z["M0"], z["M1"], int(z["n"])
        caps = np.concatenate([M0, M1])
        for kap, suf in PLAN:
            out = WORK / f"lp_{run}_k{kap}.npz"
            if out.exists():
                continue
            rows, cols, costs = z["rows" + suf].astype(np.int64), z["cols" + suf].astype(np.int64), z["costs" + suf]
            sel = np.flatnonzero(costs < kap)
            x, info = solve(rows[sel], cols[sel], kap - costs[sel], caps, n)
            info.update(run=run, kappa=kap, edge_set="truncated-32" if suf else "full", n_edges=int(sel.size), T=float(x.sum()),
                        objective=float(((kap - costs[sel]) * x).sum()))
            np.savez_compressed(out, sel=sel, x=x)
            out.with_suffix(".json").write_text(json.dumps(info, indent=1))
            print(json.dumps(info), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
