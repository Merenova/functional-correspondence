"""Section 6.2 (DeiT-3 and Swin): data for the target-ranking claims and Figure 7.

Reads the top-20 run of compare_target_sets.py (selection.json, held_out_effects.npz) and the image item
manifest, and writes data/sec6_crossarch/effect_shape.json (per case and arm E_shape, win counts, median)
and protocol.json (classes, sources, held-out images).

For each case, v0 is the amount-matched source effect and v1 the effect of removing a target set S
(coupling-selected, CKA-selected or random), both on the held-out images. The effect-shape error is
    E_shape(S) = min_{beta >= 0} ||v0 - beta v1||^2 / ||v0||^2 = 1 - max(cos(v0, v1), 0)^2.
The coupling wins a case when its E_shape is strictly lower than the other set's.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, results_root, write_json  # noqa: E402

RUN = "results/sec6_crossarch/target_set_comparison"
MANIFEST = "artifacts/sec6_crossarch/item_manifest.parquet"
OUT = DATA / "sec6_crossarch"
# arm name in the paper -> name in held_out_effects.npz
ARMS = {"coupling": "functional", "cka": "cka", "random": "random"}
DIRECTIONS = ("base_to_derivative", "derivative_to_base")


def fsum(x) -> float:
    return math.fsum(np.asarray(x, np.float64).ravel().tolist())


def effect_shape_error(v0: np.ndarray, v1: np.ndarray) -> float:
    """1 - max(cos, 0)^2, the minimum over beta >= 0 of ||v0 - beta v1||^2 / ||v0||^2."""
    n0, n1 = math.sqrt(fsum(v0 * v0)), math.sqrt(fsum(v1 * v1))
    cos = fsum(v0 * v1) / (n0 * n1)
    return 1.0 - max(cos, 0.0) ** 2


def sign_test(d: np.ndarray) -> dict:
    """d = E_shape(coupling) - E_shape(other); a win is d < 0. Exact two-sided binomial over non-ties."""
    w, l = int((d < 0).sum()), int((d > 0).sum())
    n, k = w + l, min(w, l)
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n) if n else float("nan")
    return {"wins": w, "losses": l, "ties": int((d == 0).sum()), "n": int(d.size), "sign_test_p_two_sided": p}


def main() -> None:
    root = results_root()
    sel = json.loads((root / RUN / "selection.json").read_text())
    z = np.load(root / RUN / "held_out_effects.npz", allow_pickle=False)

    cases = []
    for c in sel["cases"]:
        cid = c["case_id"]
        v0 = np.asarray(z[f"{cid}_source_matched"], np.float64)
        e = {}
        for arm, key in ARMS.items():
            # b2d_18 has no random set: too few eligible targets near the coupling targets in mass rank
            e[arm] = effect_shape_error(v0, np.asarray(z[f"{cid}_{key}"], np.float64)) if f"{cid}_{key}" in z.files else None
        cases.append({"case_id": cid, "direction": c["direction"], "e_shape": e})

    comparisons = {}
    for other in ("cka", "random"):
        rows = [r for r in cases if r["e_shape"][other] is not None]
        d = np.array([r["e_shape"]["coupling"] - r["e_shape"][other] for r in rows])
        comparisons[other] = {"pooled": sign_test(d)}
        for direction in DIRECTIONS:
            dd = np.array([r["e_shape"]["coupling"] - r["e_shape"][other] for r in rows if r["direction"] == direction])
            comparisons[other][direction] = sign_test(dd)
    medians = {arm: float(np.median([r["e_shape"][arm] for r in cases if r["e_shape"][arm] is not None])) for arm in ARMS}
    write_json(OUT / "effect_shape.json", {"cases": cases, "comparisons": comparisons, "median_e_shape": medians})

    items = pq.read_table(root / MANIFEST, columns=["class_id", "item_id", "split"]).to_pylist()
    held_out = [r for r in items if r["split"] == "D_test"]
    assert sorted(r["item_id"] for r in held_out) == sorted(z["item_ids"].tolist())
    selected = [c for c in sel["cases"] if c["state"] == "SELECTED"]
    write_json(OUT / "protocol.json", {
        "n_classes": len({r["class_id"] for r in items}),
        "n_classes_held_out": len({r["class_id"] for r in held_out}),
        "n_held_out_images": len(held_out),
        "n_items_by_split": {s: sum(r["split"] == s for r in items) for s in sorted({r["split"] for r in items})},
        "n_sources": len({(c["direction"], c["source_atom_id"]) for c in selected}),
        "n_sources_by_direction": {d: sum(c["direction"] == d for c in selected) for d in DIRECTIONS},
        "kappa": sel["kappa"],
    })


if __name__ == "__main__":
    main()
