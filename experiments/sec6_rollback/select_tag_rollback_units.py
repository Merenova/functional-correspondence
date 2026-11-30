#!/usr/bin/env python3
"""Think-tag rollback selection: top-k_b under G / M1 / D (rollback kappa*=.6 orders) and 5 amount-decile matched
random draws.

k_b = max(1, ceil(b*N)).  Top-k is the prefix of the rollback order (decreasing score, ties by canonical
atom-ID bytes; D over defined atoms only).  At b = 1% and 5% every prefix must reproduce the rollback selection
index-for-index; 10% is also checked for G/M1/D.  Random draw j: the M1-decile histogram
(rank deciles of the full inventory, as in the rollback rankings) of the G selection at the same budget, filled by the
seeded hash order.  Draw 0 uses the namespace e6-diff/v3/<cell_id>/<b> of rank_by_unmatched_mass.py and must reproduce
its random_A at 1%/5%; draws 1..4 use x7/<cell_id>/<b>/draw<j>.  Seed 1701.
"""

from __future__ import annotations

import io
import json
import math
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.sec6_rollback.load_rollback_selections import (BUDGETS, CELL_ID, N_RANDOM, OUT, RANK_SRC, RANKINGS,
                                                                 SEL_JSON, SEL_NPZ, TAG, condition_names,
                                                                 load_e6_selection, rel, write_json)
from functional_correspondence.rollback_selection import E6_SEED, hash_order  # noqa: E402
from functional_correspondence.inputs import derive_seed  # noqa: E402


def k_of(b: str, n: int) -> int:
    return max(1, math.ceil(Fraction(b) * n))


def matched_random(g_idx, deciles, ids, namespace):
    seed = derive_seed(E6_SEED, namespace).to_bytes(8, "big")
    need = Counter(int(deciles[i]) for i in g_idx)
    chosen = []
    for d in sorted(need):
        members = [int(i) for i in np.flatnonzero(deciles == d)]
        assert len(members) >= need[d]
        chosen.extend(hash_order(members, ids, seed)[: need[d]])
    assert Counter(int(deciles[i]) for i in chosen) == need
    return np.asarray(chosen, np.int64), need


def main() -> int:
    if SEL_JSON.exists():
        raise SystemExit("X7_SELECTION_EXISTS")
    doc3, s3, sel3 = load_e6_selection("v3")
    doc4, s4, sel4 = load_e6_selection("v4")
    ids = [str(v) for v in s3["atom_ids"].tolist()]
    assert ids == [str(v) for v in s4["atom_ids"].tolist()]
    n = len(ids)
    deciles = np.asarray(s3["mass_decile"], np.int64)
    assert np.array_equal(deciles, np.asarray(s4["mass_decile"], np.int64))
    src = {"v3": (doc3, s3, sel3), "v4": (doc4, s4, sel4)}
    arrays, conds, checks = {}, {}, {}
    for b in BUDGETS:
        k = k_of(b, n)
        for r in RANKINGS:
            s, key, e6arm = RANK_SRC[r]
            doc, sc, sel = src[s]
            idx = np.asarray(sc[key], np.int64)[:k]
            assert idx.size == k
            arrays[f"{r}@{b}"] = idx
            conds[f"{r}@{b}"] = {"ranking": r, "budget": b, "k": k,
                                 "rule": f"prefix of E6 {s} {key}"}
        for j in range(N_RANDOM):
            ns = f"e6-diff/v3/{CELL_ID}/{b}" if j == 0 else f"x7/{CELL_ID}/{b}/draw{j}"
            idx, need = matched_random(arrays[f"G@{b}"], deciles, ids, ns)
            arrays[f"R{j}@{b}"] = idx
            conds[f"R{j}@{b}"] = {"ranking": "random", "draw": j, "budget": b, "k": int(idx.size), "namespace": ns,
                                  "seed": E6_SEED, "matched_to": f"M1-decile histogram of G@{b}",
                                  "decile_counts": {str(d): c for d, c in sorted(need.items())}}
    # Reproduce every rollback selection that exists.
    for b in ("0.01", "0.05", "0.10"):
        k = k_of(b, n)
        for r in RANKINGS:
            s, key, e6arm = RANK_SRC[r]
            doc, sc, sel = src[s]
            e6_idx = np.asarray(sel[f"{b}__{e6arm}__indices"], np.int64)
            ok = np.array_equal(np.asarray(sc[key], np.int64)[:k], e6_idx)
            checks[f"{r}@{b}_equals_E6_{s}_{e6arm}"] = bool(ok)
        if b in BUDGETS:
            e6_idx = np.asarray(sel3[f"{b}__random_A__indices"], np.int64)
            checks[f"R0@{b}_equals_E6_v3_random_A"] = bool(np.array_equal(arrays[f"R0@{b}"], e6_idx))
    if not all(checks.values()):
        raise SystemExit(f"X7_E6_REPRODUCTION_FAILED:{checks}")
    overlap = {}
    for b in BUDGETS:
        sets = {r: set(arrays[f"{r}@{b}"].tolist()) for r in RANKINGS}
        overlap[b] = {f"{x}|{y}": len(sets[x] & sets[y]) / len(sets[x] | sets[y])
                      for i, x in enumerate(RANKINGS) for y in RANKINGS[i + 1:]}
    OUT.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    np.savez(buf, **{c: arrays[c] for c in condition_names()})
    SEL_NPZ.write_bytes(buf.getvalue())
    write_json(SEL_JSON, {
        "schema": "x7-rollback-selection/v1",
        "cell": TAG, "cell_id": CELL_ID, "kappa_star": 0.6,
        "inventory_count_N": n, "budgets": list(BUDGETS),
        "selection_npz": rel(SEL_NPZ),
        "execution_order": condition_names(), "conditions": conds, "e6_reproduction_checks": checks,
        "jaccard_between_rankings": overlap,
    })
    print(json.dumps({"selection": rel(SEL_JSON), "checks": checks, "k": {b: k_of(b, n) for b in BUDGETS}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
