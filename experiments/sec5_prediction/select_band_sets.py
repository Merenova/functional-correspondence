#!/usr/bin/env python3
"""Build the band-set packet selection (section 5.1 set predictions on lower-flow bands).

Derived from select_replication_sets.py:
cells, pinned couplings, dose rule and item panels (replication items) are inherited; only the packet
rows change.  Per cell: packets 0-3 = 'mid' band (ranked rows [p(.10), p(.20))), packets 4-7 = 'random' band
(positive-flow rows ranked at/after p(.02)).  From each population a seeded uniform permutation is cut at the
shortest prefix reaching M = 0.005 T; the sampled rows (descending flow) are LPT-split into 4 packets.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from functional_correspondence.set_interventions import e4r_packet_weight_doses  # noqa: E402
from functional_correspondence.flow_sets import select_e4r_v3_flow_packets  # noqa: E402
from experiments.sec5_prediction.select_top_flow_sets import _bank, _ids, _write_once  # noqa: E402

ORIGINAL = Path("results/sec5_prediction/top_flow_sets/selected_packet_plan.json")
X2_ITEMS = Path("results/sec5_prediction/replication_sets/items/x2_items.json")
OUT = Path("results/sec5_prediction/band_sets")
CELLS = ("OLMo/general", "OLMo/instruction", "Tulu/general", "Tulu/instruction")
PER_BAND, MASS_FRACTION, SEED_TAG = 4, 0.005, "20260925"
BANDS = (("mid", 0.10, 0.20), ("random", 0.02, None))
SELECTOR_ID = "x21-e4r-mid10to20-and-random-outside-top2-mass-matched-0p005T-lpt4/v1"


def _prefix(atom_ids, rows, values, q):
    sel = select_e4r_v3_flow_packets(atom_ids=atom_ids, rows=rows, values=values, coverage_fraction=q, packet_count=8)
    if sel.state != "DEFINED":
        raise RuntimeError(f"X21_PREFIX_UNDEFINED:{q}:{sel.state}")
    return sel


def band_packets(cell, atom_ids, rows, values):
    flow = np.zeros(len(atom_ids), dtype=np.float64)
    np.add.at(flow, np.asarray(rows, np.int64), np.asarray(values, np.float64))
    index_of = {a: i for i, a in enumerate(atom_ids)}
    total = float(flow.sum())
    ranked = _prefix(atom_ids, rows, values, 0.01).ranked_atom_ids
    top2 = _prefix(atom_ids, rows, values, 0.02)
    records, packets = {}, []
    for band, lo, hi in BANDS:
        p_lo = _prefix(atom_ids, rows, values, lo).selected_prefix_count
        p_hi = len(ranked) if hi is None else _prefix(atom_ids, rows, values, hi).selected_prefix_count
        population = list(ranked[p_lo:p_hi])
        if set(population) & set(top2.selected_atom_ids) and band == "random":
            raise RuntimeError("X21_RANDOM_POPULATION_OVERLAPS_TOP2")
        seed = int.from_bytes(hashlib.sha256(f"x21/{cell}/{band}/{SEED_TAG}".encode()).digest()[:8], "big")
        order = np.random.default_rng(seed).permutation(len(population))
        target = MASS_FRACTION * total
        picked, cum = [], 0.0
        for j in order:
            picked.append(population[int(j)])
            cum += float(flow[index_of[population[int(j)]]])
            if cum >= target:
                break
        if cum < target or len(picked) < PER_BAND:
            raise RuntimeError(f"X21_BAND_TOO_SMALL:{cell}:{band}")
        picked.sort(key=lambda a: (-float(flow[index_of[a]]), a))
        pids = [[] for _ in range(PER_BAND)]
        pmass = np.zeros(PER_BAND, dtype=np.float64)
        for a in picked:
            k = int(np.argmin(pmass))
            pids[k].append(a)
            pmass[k] += float(flow[index_of[a]])
        records[band] = {
            "band": band, "population_rank_range": [p_lo, p_hi], "population_size": len(population),
            "population_transport_fraction": float(sum(flow[index_of[a]] for a in population) / total),
            "seed": seed, "target_mass_fraction": MASS_FRACTION, "sampled_count": len(picked),
            "sampled_transport_fraction": cum / total, "sampled_atom_ids": picked,
            "packet_indices": list(range(len(packets), len(packets) + PER_BAND)),
            "packet_transport_mass": [float(v) for v in pmass], "packet_sizes": [len(p) for p in pids],
            "row_flow_fraction_median": float(np.median([flow[index_of[a]] for a in picked]) / total),
        }
        packets += [(band, tuple(p), float(m)) for p, m in zip(pids, pmass)]
    return {"total_transported_mass": total, "positive_rows": len(ranked), "bands": records}, packets


def main() -> int:
    root = ROOT
    original = json.loads((root / ORIGINAL).read_text())
    items = json.loads((root / X2_ITEMS).read_text())
    cells = {}
    for cell in CELLS:
        o = original["cells"][cell]
        edge_id, lens = str(o["edge_id"]), str(o["lens"])
        lens_panels = items["lenses"][lens]["panels"]
        weight = o["selected_weight"]
        with np.load(root / weight["payload_path"], allow_pickle=False) as z:
            rows = np.asarray(z["rows"], dtype=np.int64)
            columns = np.asarray(z["columns"], dtype=np.int64)
            values = np.asarray(z["values"], dtype=np.float64)
        source_bank, source_mass = _bank(root, edge_id=edge_id, lens=lens, endpoint="base")
        target_bank, target_mass = _bank(root, edge_id=edge_id, lens=lens, endpoint="sft")
        source_ids, target_ids = _ids(source_bank.shape[0]), _ids(target_bank.shape[0])
        record, packet_ids = band_packets(cell, source_ids, rows, values)
        entries = []
        for k, (band, ids, mass) in enumerate(packet_ids):
            dose = e4r_packet_weight_doses(
                source_atom_ids=source_ids, target_atom_ids=target_ids, source_mass=source_mass, target_mass=target_mass,
                rows=rows, columns=columns, values=values, packet_source_atom_ids=ids,
            )
            entries.append({
                "packet_index": k, "band": band, "source_packet_atom_ids": list(ids), "source_packet_row_flow": mass,
                "state": dose.state, "transported_mass": dose.transported_mass,
                "source_group_doses": dose.source_doses, "target_group_doses": dose.target_doses,
            })
        item_panels = {
            "cell": cell,
            "items": {"path": str(X2_ITEMS)},
            "panels": {role: {"item_ids": lens_panels[role]["item_ids"]} for role in ("source", "target", "restoration")},
        }
        plan = {
            "schema": "x21-e4r-band-source-packet-plan/v1",
            "cell": cell, "edge_id": edge_id, "lens": lens, "partition_arm_id": "contiguous_k16",
            "selected_kappa": o["selected_kappa"], "item_panels": item_panels,
            "original_source_packet_parent": o["source_packet_parent"],
            "flow_band_selection": record, "packets": {"entries": entries},
        }
        plan_path = root / OUT / "source_packet_plans" / f"{cell.replace('/', '__')}.json"
        _write_once(plan_path, plan)
        summary = {b: {k: v for k, v in r.items() if k != "sampled_atom_ids"} for b, r in record["bands"].items()}
        cells[cell] = {
            "state": "FROZEN_PRE_OUTCOME" if all(p["state"] == "DEFINED" for p in entries) else "PACKET_UNDEFINED",
            "edge_id": edge_id, "lens": lens, "partition_arm": o["partition_arm"], "selected_kappa": o["selected_kappa"],
            "selected_weight": o["selected_weight"], "selected_activation": o["selected_activation"],
            "source_packet_parent": {"path": str(plan_path.relative_to(root))},
            "flow_band_selection": {"total_transported_mass": record["total_transported_mass"],
                                    "positive_rows": record["positive_rows"], "bands": summary},
            "packets": entries,
        }
        print(json.dumps({cell: {b: {k: s[k] for k in ("population_rank_range", "population_size", "sampled_count",
                                                       "sampled_transport_fraction", "packet_sizes", "row_flow_fraction_median")}
                                 for b, s in summary.items()}, "packet_states": [p["state"] for p in entries]}), flush=True)
    document = {
        # schema identical to the top-flow selection so measure_set_distributions.py's preflight accepts it unchanged
        "schema": "l1-tv-e4r-packet-realization-restoration-selection/v3-flow-coverage",
        "x21": {
            "variant": "X21_NON_TOP_FLOW_BANDS_MID_AND_RANDOM",
            "packet_rule": SELECTOR_ID,
            "packet_layout": {"mid": [0, 1, 2, 3], "random": [4, 5, 6, 7]},
            "items": {"path": str(X2_ITEMS)},
        },
        "original_selection": {"path": str(ORIGINAL)},
        "cells": cells,
    }
    _write_once(root / OUT / "selected_packet_plan.json", document)
    print(json.dumps({"selection": str(OUT / "selected_packet_plan.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
