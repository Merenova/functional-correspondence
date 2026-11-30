#!/usr/bin/env python3
"""Planted-at-scale test, exploratory variant: A_gauss edge sets with target amounts replaced by (i) clean pre-noise amounts and
(ii) clean amounts x real same-locus Base/SFT amount ratio. Also writes the real same-locus amount reference."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT,):
    sys.path.insert(0, str(p))
from experiments.sec4_finetuning.load_planted_inputs import load_endpoints, load_v3_cell  # noqa: E402
from experiments.sec4_finetuning.plant_relations_at_scale import TAG, construct  # noqa: E402

WORK = ROOT / "results/sec4_finetuning/planted_at_scale"


def main() -> int:
    _doc, scores, _ = load_v3_cell(TAG)
    _cell, ((_b, Mb, Fb), (_s, M0, F0)), _ = load_endpoints(TAG)
    layer = np.asarray(scores["atom_layer"]).astype(np.int64)
    block = layer * 2 + (np.asarray(scores["atom_class"]) == "attention_head").astype(np.int64)
    ta, tb = np.asarray(F0.totals), np.asarray(Fb.totals)
    Esft = np.asarray(F0.profiles) * ta[:, None]
    Ebase = np.asarray(Fb.profiles) * tb[:, None]
    truth, E = construct(Esft, Ebase, block, block)
    clean = np.abs(E).sum(1)
    locus = np.where(truth["origin"] >= 0, truth["origin"], truth["bidx"])
    real = clean * (tb[locus] / ta[locus])
    ref = {"spearman_Mbase_Msft_same_locus": float(spearmanr(Mb, M0).correlation),
           "median_abs_log_ratio": float(np.median(np.abs(np.log(Mb / M0))))}
    (WORK / "real_amount_ref.json").write_text(json.dumps(ref, indent=1))
    print(ref)
    z = dict(np.load(WORK / "A_gauss.npz"))
    info = json.loads((WORK / "A_gauss.json").read_text())
    for name, amt in (("A_gauss_amtclean", clean), ("A_gauss_amtreal", real)):
        z["M1"] = amt / amt.sum()
        np.savez(WORK / f"{name}.npz", **z)
        (WORK / f"{name}.json").write_text(json.dumps(info | {"run": name, "exploratory": True}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
