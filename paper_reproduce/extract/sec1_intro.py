"""Extract for the introduction: Figure 1b (Tülu attention head 13/2 before and after SFT).

Writes data/sec1_intro/reversed_role_example.json from the scores of score_reversed_role_units.py
(results/sec4_finetuning/reversed_role_example/): the unit, its weight cosine and activation-profile cosine (all 768
items) with the same-location SFT unit, its exact removal effects in Base and SFT on the 64 random Instruction items,
the exact role distance there, the three enlarged items with their 90-character prompt excerpts, and the size of the
candidate pool and of the exactly removed candidates (Appendix E.1).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common import DATA, results_root, write_json  # noqa: E402

OUT = DATA / "sec1_intro"
WORK = "results/sec4_finetuning/reversed_role_example"
UNIT = "t_L13_h2"            # Tülu-3-8B, layer 13, attention head 2
ZOOM = (560, 361, 521)       # the three enlarged items (bank columns), chosen because their instructions are readable


def reversed_role_example() -> dict:
    root = results_root() / WORK
    r = json.loads((root / f"results_{UNIT}.json").read_text())
    a = r["comparisons"]["A"]
    items = [it for it in r["items"] if it["kind"] == "random"]
    assert len(items) == 64
    b = np.array([it["base_u_exact"] for it in items], np.float64)
    s = np.array([it["sft_A_exact"] for it in items], np.float64)
    pool = json.loads((root / "pool.json").read_text())
    rows = json.loads((root / "summary.json").read_text())["rows"]
    mine = next(x for x in rows if x["name"] == UNIT)
    return {
        "unit": r["base_unit"], "pair": r["pair"], "lens": r["pool"]["lens"],
        "mass_rank_base": r["pool"]["mass_rank"], "mass_rank_sft": r["pool"]["sft_mass_rank"],
        "weight_cos": a["weight_cos"], "activation_profile_cos_all_items": r["rep_cos_all768"],
        "exact_role_distance": a["exact"]["dF_rand64"],
        "items": {"col": [it["col"] for it in items], "base_exact": b.tolist(), "sft_exact": s.tolist()},
        "opposite_sign_items": int((np.sign(b) != np.sign(s)).sum()),
        "zoom": [{"col": it["col"], "excerpt": it["snippet"]} for c in ZOOM for it in items if it["col"] == c],
        "pool_by_setting": {f"{p}/{l}": n for (p, l), n in sorted(Counter((x["pair"], x["lens"]) for x in pool).items())},
        "candidates_removed_exactly": len(rows), "robust_candidates": sum(x["robust"] for x in rows),
        "robust_threshold": 0.75, "unit_is_robust": mine["robust"],
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "reversed_role_example.json", reversed_role_example())


if __name__ == "__main__":
    main()
