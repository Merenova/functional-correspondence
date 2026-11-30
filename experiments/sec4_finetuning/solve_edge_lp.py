#!/usr/bin/env python3
"""cuPDLPx LP on an explicit edge list (presolve off, tol 1e-10, 600 s) plus repair_primal.

Written to re-solve the OLMo Instruction activation kappa=.6 LP under variants; the
trajectory and planted-at-scale fits reuse its solver."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.method.solve_lp_cupdlpx import repair_primal  # noqa: E402

KAPPA = 0.6
TOL = 1e-10
LIMIT = 600.0


def solve(rows, cols, benefit, caps, n, x0=None):
    from cupdlpx import Model
    E = rows.size
    A = sp.csr_matrix((np.ones(2 * E), (np.concatenate([rows, n + cols]), np.tile(np.arange(E), 2))), shape=(caps.size, E))
    model = Model(objective_vector=-benefit, constraint_matrix=A,
                  constraint_lower_bound=np.full(caps.size, -np.inf), constraint_upper_bound=caps,
                  variable_lower_bound=np.zeros(E))
    model.setParams(Presolve=False, TimeLimit=LIMIT, FeasibilityTol=TOL, OptimalityTol=TOL, OutputFlag=False)
    if x0 is not None:
        model.setWarmStart(primal=x0)
    t = time.monotonic()
    model.optimize()
    info = dict(status=str(model.StatusName), iterations=int(model.IterCount), seconds=time.monotonic() - t,
                solver_rel_gap=float(model.RelGap))
    x = np.asarray(model.X, np.float64)
    x, rep = repair_primal(x, dict(n=n, capacities=caps, rows=rows, columns=cols, benefit=benefit))
    info["bound_conceded_by_repair"] = rep["bound_conceded_by_repair"]
    return x, info
