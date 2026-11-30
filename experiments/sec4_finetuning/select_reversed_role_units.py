#!/usr/bin/env python3
"""Figure 1b, step 1: candidate pool of Base activation units that keep their location and activation profile but
reverse their role (Appendix E.1, "The head of Figure 1b"). CPU, float64.

For every Base unit u of each activation setting and its same-location SFT unit A, on all 768 items and on each half
of the half-item refit (F = half A, H = half B): the role distance d_F(u, A), the activation-profile distance
d_R(u, A) = 1 - cos, and the number of items whose effects have opposite signs.
Pool: Base mass in the top 2% of the setting, activation-profile cosine >= 0.99 on all 768 items, first-order role
distance >= 0.75 on both halves. Adds each side's positive share of first-order effect.
Writes results/sec4_finetuning/reversed_role_example/pool.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.sec4_finetuning.same_location_inputs import (  # noqa: E402
    CELLS, atom_ids, checked_npy, effects_path, halves, norm_role, rep_path, to64, unit_rep)

OUT = ROOT / "results/sec4_finetuning/reversed_role_example"


def same_location_stats(pair, lens):
    """Per-unit same-location statistics (u vs A) of one setting, on all items and on each half."""
    t0 = time.time()
    ids = atom_ids(pair, lens)
    F, H = halves(pair)
    gb = to64(checked_npy(effects_path(pair, "base", lens)))
    gs = to64(checked_npy(effects_path(pair, "sft", lens)))
    eb = to64(checked_npy(rep_path(pair, "base", lens)))
    es = to64(checked_npy(rep_path(pair, "sft", lens)))
    assert gb.shape == gs.shape == eb.shape == es.shape == (len(ids), 768)
    assert (eb >= 0).all() and (es >= 0).all()
    out = {"ids": ids}
    for side, g in (("base", gb), ("sft", gs)):
        amt = np.abs(g).mean(1)
        out[f"{side}_amount"] = amt
        out[f"{side}_mass"] = amt / amt.sum()
    for name, S in (("all", np.arange(768)), ("F", F), ("H", H)):
        pb, okb = norm_role(gb[:, S])
        ps, oks = norm_role(gs[:, S])
        qb, rokb = unit_rep(eb[:, S])
        qs, roks = unit_rep(es[:, S])
        ok = okb & oks & rokb & roks
        dF = 0.5 * np.abs(pb - ps).sum(1)
        dR = 1.0 - (qb * qs).sum(1)
        prod = gb[:, S] * gs[:, S]
        flips = (prod < 0).sum(1)
        for k, v in (("dF", dF), ("dR", dR), ("flips", flips), ("ok", ok)):
            out[f"{k}_{name}"] = v
        del pb, ps, qb, qs
    ok = out["ok_all"]
    print(f"{pair}/{lens}: n={len(ids)} defined={ok.sum()} dR_all q05/50/95="
          f"{np.quantile(out['dR_all'][ok], [.05, .5, .95]).round(5)} dF_all q05/50/95="
          f"{np.quantile(out['dF_all'][ok], [.05, .5, .95]).round(3)} corr(dR,dF)="
          f"{np.corrcoef(out['dR_all'][ok], out['dF_all'][ok])[0, 1]:.3f}  {time.time() - t0:.0f}s", flush=True)
    del gb, gs, eb, es
    return out


def main():
    rows = []
    for pair, lens in CELLS:
        z = same_location_stats(pair, lens)
        ids = z["ids"]; m = z["base_mass"]
        rank = np.empty(len(m), np.int64); rank[np.argsort(-m, kind="stable")] = np.arange(1, len(m) + 1)
        ok = z["ok_all"] & z["ok_F"] & z["ok_H"]
        sel = ok & (rank <= 0.02 * len(m)) & (z["dR_all"] <= 0.01) & (z["dF_F"] >= 0.75) & (z["dF_H"] >= 0.75)
        idx = np.where(sel)[0]
        gb, gs = checked_npy(effects_path(pair, "base", lens)), checked_npy(effects_path(pair, "sft", lens))
        srank = np.empty(len(m), np.int64); srank[np.argsort(-z["sft_mass"], kind="stable")] = np.arange(1, len(m) + 1)
        print(pair, lens, "pool", len(idx), flush=True)
        for i in idx:
            b, s = np.asarray(gb[i], np.float64), np.asarray(gs[i], np.float64)
            pb = np.clip(b, 0, None).sum() / np.abs(b).sum(); ps = np.clip(s, 0, None).sum() / np.abs(s).sum()
            rows.append({"pair": pair, "lens": lens, "row": int(i), "unit": str(ids[i]), "mass": float(m[i]),
                         "mass_rank": int(rank[i]), "sft_mass_rank": int(srank[i]), "n_units": int(len(m)),
                         "dR_all": float(z["dR_all"][i]), "dF_all": float(z["dF_all"][i]), "dF_F": float(z["dF_F"][i]),
                         "dF_H": float(z["dF_H"][i]), "flips": int(z["flips_all"][i]),
                         "pos_base": float(pb), "pos_sft": float(ps),
                         "onesided": float(min(max(pb, 1 - pb), max(ps, 1 - ps))),
                         "frac_items_base_major": float(np.mean(np.sign(b) == (1 if pb > .5 else -1))),
                         "frac_items_sft_major": float(np.mean(np.sign(s) == (1 if ps > .5 else -1))),
                         "polarity_flip": bool((pb - .5) * (ps - .5) < 0)})
        del z
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(OUT / "pool.json", "w"), indent=0)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    main()
