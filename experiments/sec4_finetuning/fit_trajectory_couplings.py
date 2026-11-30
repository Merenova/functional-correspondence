#!/usr/bin/env python3
"""SFT checkpoint trajectory, step 2 (needs cuPDLPx): solve the kappa=.6 LP for every WORK/couplings/<pair>/edges.npz lacking a
coupling, with solve_edge_lp.solve from a cold start (presolve off, tol 1e-10, 600 s, repair_primal)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.sec4_finetuning.solve_edge_lp import KAPPA, solve  # noqa: E402

WORK = ROOT / "results/sec4_finetuning/checkpoint_trajectory/couplings"


def main() -> int:
    only = set(sys.argv[1:])
    for d in sorted(WORK.iterdir()):
        if only and d.name not in only:
            continue
        if not (d / "edges.npz").exists() or (d / "coupling.npz").exists():
            continue
        z = np.load(d / "edges.npz")
        rows, cols, costs = z["rows"].astype(np.int64), z["cols"].astype(np.int64), z["costs"]
        M0, M1, n = z["M0"], z["M1"], int(z["n"])
        caps = np.concatenate([M0, M1])
        benefit = KAPPA - costs
        t = time.time()
        x, info = solve(rows, cols, benefit, caps, n)
        info.update(pair=d.name, objective=float(benefit @ x), T=float(x.sum()),
                    diag_flow=float(x[rows == cols].sum()), wall=time.time() - t)
        np.savez_compressed(d / "coupling.npz", x=x)
        (d / "coupling.json").write_text(json.dumps(info, indent=1))
        print(json.dumps(info), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
