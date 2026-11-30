"""Extract for Section 5 (correspondence predicts interventions) and Figure 5 (fig_prediction_main_compact).

Section 5.1 and panel (a): for each set of weight groups i, the predicted distribution q_pred_i (the Base
activation-change distribution pushed through the activation coupling, `qrp`) and the observed distribution
q_obs_i (`qpr`) are compared by total variation over all 8 x 8 pairs of a setting, with the exact 8!
permutation test of the off-diagonal minus diagonal mean (`e4r_structural_tv`). Three sets of packets: the
original highest-flow 1% sets, the prospective replication (1-2% flow band, new items) and the lower-flow
bands (packets 0-3 mid band, 4-7 random band; each band also gets the 4! sub-block test).

Section 5.2 and panel (b): for each source, the reconstruction error E (normalized squared L2) of each
target set's joint removal effect against the source's removal effect on held-out items.

Writes data/sec5_prediction/{identification,weight_sets,reconstruction}.json.
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1]))

from common import DATA, results_root, write_json  # noqa: E402
from functional_correspondence.target_sets import (  # noqa: E402
    FLOW_SUPPORT_FRACTION,
    case_file_stem,
    reconstruction_metrics,
)
from functional_correspondence.experiments.l1_tv import (  # noqa: E402
    _distance_statistic,
    e4r_structural_tv,
)

OUT = DATA / "sec5_prediction"
CELLS = ("OLMo/general", "OLMo/instruction", "Tulu/general", "Tulu/instruction")
RUNS = {  # run -> (results folder, outcome folder below it)
    "original": ("results/sec5_prediction/top_flow_sets", "outcomes"),
    "replication": ("results/sec5_prediction/replication_sets", "outcomes"),
    "bands": ("results/sec5_prediction/band_sets", "outcomes"),
}
BANDS = {"mid": (0, 1, 2, 3), "random": (4, 5, 6, 7)}
E5 = "results/sec5_prediction/target_sets"


def load_packets(folder: Path, cell: str) -> list[dict]:
    packets = []
    for index in range(8):
        with np.load(folder / cell.replace("/", "__") / f"packet-{index}.npz", allow_pickle=False) as a:
            if str(a["cell"].item()) != cell or int(a["packet_index"].item()) != index:
                raise RuntimeError(f"packet file does not match {cell} packet {index}")
            packets.append({k: np.asarray(a[k], dtype=np.float64) for k in ("q0", "qrp", "qpr")}
                           | {"unmatched": float(a["unmatched_rp_energy"].item())})
    return packets


def sub_block_test(distance: np.ndarray, idx) -> dict:
    """4 x 4 block of one band: same statistic, exact 4! null."""
    d = np.asarray(distance, np.float64)[np.ix_(idx, idx)]
    obs = _distance_statistic(d)
    null = np.array([_distance_statistic(d[:, list(p)]) for p in itertools.permutations(range(len(idx)))])
    return {"delta_D": obs, "exact_p": float(np.mean(null >= obs)),
            "identified": sum(int(np.argmin(d[i]) == i) for i in range(len(idx)))}


def identification(root: Path) -> dict:
    out = {}
    for run, (base, outcomes) in RUNS.items():
        plan = json.loads((root / base / "selected_packet_plan.json").read_text())
        out[run] = {}
        for cell in CELLS:
            if [p["state"] for p in plan["cells"][cell]["packets"]] != ["DEFINED"] * 8:
                raise RuntimeError(f"{run} {cell}: not all eight weight sets are defined")
            p = load_packets(root / base / outcomes, cell)
            s = e4r_structural_tv(np.stack([x["q0"] for x in p]), np.stack([x["qrp"] for x in p]),
                                  np.stack([x["qpr"] for x in p]), np.array([x["unmatched"] for x in p]))
            if s.state != "DEFINED":
                raise RuntimeError(f"{run} {cell}: {s.state}")
            row = {"distance_tv": s.distance.tolist(), "delta_D": s.delta_distance, "exact_p": s.exact_p_value,
                   "permutations": len(s.permutation_statistics), "diagonal_ranks": list(s.diagonal_ranks),
                   "identified": sum(r == 1 for r in s.diagonal_ranks)}
            if run == "bands":
                row["bands"] = {b: sub_block_test(s.distance, list(idx)) for b, idx in BANDS.items()}
            out[run][cell] = row
    return out


def weight_sets(root: Path) -> dict:
    """Selection of the weight sets: count, disjointness and flow coverage per setting."""
    plans = {run: json.loads((root / base / "selected_packet_plan.json").read_text())
             for run, (base, _) in RUNS.items() if run != "bands"}
    out = {}
    for run, plan in plans.items():
        out[run] = {}
        for cell in CELLS:
            c = plan["cells"][cell]
            sets = [set(p["source_packet_atom_ids"]) for p in c["packets"]]
            sel = c.get("flow_covered_selection") or c["flow_band_selection"]
            row = {"sets": len(sets), "defined": sum(p["state"] == "DEFINED" for p in c["packets"]),
                   "disjoint": sum(map(len, sets)) == len(set().union(*sets)),
                   "selected_tolerance": c["selected_kappa"]}
            if run == "original":
                row["flow_fraction"] = sel["coverage_fraction"]
                row["covered_flow_fraction"] = sel["covered_transport_fraction"]
            else:
                row["flow_band"] = sel["band"]
                original = set().union(*(set(p["source_packet_atom_ids"]) for p in plans["original"]["cells"][cell]["packets"]))
                row["disjoint_from_original"] = not (original & set().union(*sets))
            out[run][cell] = row
    return out


def reconstruction(root: Path) -> dict:
    """E per arm for every section 5.2 source; cells in the order of the selection summary."""
    summary = json.loads((root / E5 / "selection.json").read_text())
    out = {}
    for entry in summary["cells"].values():
        cell = json.loads((root / entry["path"]).read_text())
        label = Path(entry["path"]).stem
        rows = []
        for case in sorted((c for c in cell["cases"] if c["design"] == "E5-S"), key=lambda c: c["slot"]):
            if case["state"] != "DEFINED":
                rows.append({"slot": case["slot"], "state": case["state"]})
                continue
            path = root / E5 / "outcomes" / label / "cases" / f"{case_file_stem(case['case_id'])}.npz"
            with np.load(path, allow_pickle=False) as a:
                arms = [str(x) for x in a["arms"].tolist()]
                if str(a["case_id"].item()) != case["case_id"] or arms != list(case["target_doses"]):
                    raise RuntimeError(f"case file does not match its selection: {path}")
                v0 = np.asarray(a["source_exact_effect"], dtype=np.float64)
                v1 = np.asarray(a["target_exact_effects"], dtype=np.float64)
            E = {}
            for i, arm in enumerate(arms):
                m = reconstruction_metrics(v0, v1[i])["normalized_squared_l2"]
                E[arm] = m["value"] if m["state"] == "DEFINED" else None
            flows = case["functional_flow_on_support"]["functional"]
            rows.append({
                "slot": case["slot"], "state": "DEFINED", "source": case["source_atom_id"], "k": case["k_r"],
                "items": int(v0.size), "E": E,
                # flow share of the coupling-selected set, and of the same set without its last target
                "flow_share": case["B_r95"] / case["B_r"],
                "flow_share_without_last": math.fsum(flows[:-1]) / case["B_r"],
            })
        out[label] = {"cases": rows, "typed_unavailable_slots": len(cell["typed_unavailable_slots"])}
    return {"flow_support_fraction": FLOW_SUPPORT_FRACTION, "cells": out}


def main() -> None:
    root = results_root()
    write_json(OUT / "identification.json", identification(root))
    write_json(OUT / "weight_sets.json", weight_sets(root))
    write_json(OUT / "reconstruction.json", reconstruction(root))


if __name__ == "__main__":
    main()
