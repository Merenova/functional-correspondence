#!/usr/bin/env python3
"""Select the replication-set packets and panels (section 5.1).  No outcome is opened here.

Everything is inherited unchanged from the top-flow selection
(results/sec5_prediction/top_flow_sets/selected_packet_plan.json):
cells, selected joint-rung weight/activation couplings, runtime-input locations, partition,
dose rule (e4r_packet_weight_doses).  Only two things change:

1. Packets: source rows of the pinned weight coupling ranked by transported row flow exactly as
   select_e4r_v3_flow_packets ranks them; the band is ranked[p1:p2] where p1 is the original
   shortest prefix reaching 1% of T (the original packet population, excluded) and p2 the
   shortest prefix reaching 2% of T.  The band is split into 8 packets by the same deterministic
   LPT rule (each ranked row to the currently least-loaded packet, index breaks ties).
2. Items: source/target/restoration panels from results/sec5_prediction/replication_sets/items/x2_items.json
   (per lens, shared by the OLMo and Tulu cells of that lens, as in the original).
"""

from __future__ import annotations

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
OUT = Path("results/sec5_prediction/replication_sets")
ITEMS = OUT / "items/x2_items.json"
CELLS = ("OLMo/general", "OLMo/instruction", "Tulu/general", "Tulu/instruction")
LOW, HIGH, PACKETS = 0.01, 0.02, 8
SELECTOR_ID = "x2-e4r-row-flow-band-1pct-to-2pct-then-lpt/v1"


def band_packets(atom_ids, rows, values):
    low = select_e4r_v3_flow_packets(atom_ids=atom_ids, rows=rows, values=values, coverage_fraction=LOW, packet_count=PACKETS)
    high = select_e4r_v3_flow_packets(atom_ids=atom_ids, rows=rows, values=values, coverage_fraction=HIGH, packet_count=PACKETS)
    if low.state != "DEFINED" or high.state != "DEFINED" or low.ranked_atom_ids != high.ranked_atom_ids:
        raise RuntimeError("X2_BAND_UNDEFINED")
    p1, p2 = low.selected_prefix_count, high.selected_prefix_count
    band_ids = high.selected_atom_ids[p1:p2]
    band_mass = high.selected_atom_transport_mass[p1:p2]
    if len(band_ids) < PACKETS or set(band_ids) & set(low.selected_atom_ids):
        raise RuntimeError("X2_BAND_TOO_SMALL_OR_OVERLAPS_ORIGINAL")
    packet_ids = [[] for _ in range(PACKETS)]
    packet_mass = np.zeros(PACKETS, dtype=np.float64)
    for atom_id, mass in zip(band_ids, band_mass):
        k = int(np.argmin(packet_mass))
        packet_ids[k].append(atom_id)
        packet_mass[k] += float(mass)
    total = high.total_transported_mass
    record = {
        "state": "DEFINED",
        "selector_id": SELECTOR_ID,
        "band": [LOW, HIGH],
        "packet_count": PACKETS,
        "total_transported_mass": total,
        "original_prefix_count": p1,
        "original_prefix_atom_ids_excluded": list(low.selected_atom_ids),
        "original_prefix_covered_fraction": low.covered_transport_fraction,
        "high_prefix_count": p2,
        "high_prefix_covered_fraction": high.covered_transport_fraction,
        "band_count": len(band_ids),
        "band_transport_mass": float(sum(band_mass)),
        "band_transport_fraction": float(sum(band_mass) / total),
        "band_atom_ids": list(band_ids),
        "band_atom_transport_mass": list(band_mass),
        "packet_transport_mass": [float(v) for v in packet_mass],
        "packet_sizes": [len(p) for p in packet_ids],
    }
    return record, [tuple(p) for p in packet_ids], low


def main() -> int:
    root = ROOT
    original = json.loads((root / ORIGINAL).read_text())
    items = json.loads((root / ITEMS).read_text())
    cells = {}
    for cell in CELLS:
        o = original["cells"][cell]
        edge_id, lens = str(o["edge_id"]), str(o["lens"])
        lens_panels = items["lenses"][lens]["panels"]
        if lens_panels["source"]["drawn"] != 128 or lens_panels["target"]["drawn"] != 64 or lens_panels["restoration"]["drawn"] != 128:
            raise SystemExit(f"{cell}: X2 item pool short; panel sizes differ from 128/64/128 -- handle as deviation")
        weight = o["selected_weight"]
        with np.load(root / weight["payload_path"], allow_pickle=False) as z:
            rows = np.asarray(z["rows"], dtype=np.int64)
            columns = np.asarray(z["columns"], dtype=np.int64)
            values = np.asarray(z["values"], dtype=np.float64)
        source_bank, source_mass = _bank(root, edge_id=edge_id, lens=lens, endpoint="base")
        target_bank, target_mass = _bank(root, edge_id=edge_id, lens=lens, endpoint="sft")
        source_ids, target_ids = _ids(source_bank.shape[0]), _ids(target_bank.shape[0])
        record, packet_ids, low = band_packets(source_ids, rows, values)
        if list(low.selected_atom_ids) != list(o["flow_covered_selection"]["selected_atom_ids"]):
            raise SystemExit(f"{cell}: recomputed 1% prefix differs from the original packet population")
        packets = []
        for k, ids in enumerate(packet_ids):
            dose = e4r_packet_weight_doses(
                source_atom_ids=source_ids, target_atom_ids=target_ids, source_mass=source_mass, target_mass=target_mass,
                rows=rows, columns=columns, values=values, packet_source_atom_ids=ids,
            )
            packets.append({
                "packet_index": k, "source_packet_atom_ids": list(ids),
                "source_packet_row_flow": record["packet_transport_mass"][k], "state": dose.state,
                "transported_mass": dose.transported_mass, "source_group_doses": dose.source_doses,
                "target_group_doses": dose.target_doses,
            })
        item_panels = {
            "cell": cell,
            "items": {"path": str(ITEMS)},
            "panels": {role: {"item_ids": lens_panels[role]["item_ids"]}
                       for role in ("source", "target", "restoration")},
        }
        plan = {
            "schema": "x2-e4r-band-source-packet-plan/v1",
            "cell": cell, "edge_id": edge_id, "lens": lens, "partition_arm_id": "contiguous_k16",
            "selected_kappa": o["selected_kappa"], "item_panels": item_panels,
            "original_source_packet_parent": o["source_packet_parent"],
            "flow_band_selection": record, "packets": {"entries": packets},
        }
        plan_path = root / OUT / "source_packet_plans" / f"{cell.replace('/', '__')}.json"
        _write_once(plan_path, plan)
        cells[cell] = {
            "state": "FROZEN_PRE_OUTCOME" if all(p["state"] == "DEFINED" for p in packets) else "PACKET_UNDEFINED",
            "edge_id": edge_id, "lens": lens, "partition_arm": o["partition_arm"], "selected_kappa": o["selected_kappa"],
            "selected_weight": o["selected_weight"], "selected_activation": o["selected_activation"],
            "runtime_input_expectations": o["runtime_input_expectations"],
            "source_packet_parent": {"path": str(plan_path.relative_to(root))},
            "flow_band_selection": {k: v for k, v in record.items() if k not in ("band_atom_ids", "band_atom_transport_mass", "original_prefix_atom_ids_excluded")},
            "packets": packets,
        }
        print(json.dumps({cell: {k: record[k] for k in ("original_prefix_count", "high_prefix_count", "band_count", "band_transport_fraction", "packet_sizes")},
                          "packet_states": [p["state"] for p in packets]}), flush=True)
    document = {
        # same schema as the top-flow selection, so measure_set_distributions.py reads it unchanged
        "schema": "l1-tv-e4r-packet-realization-restoration-selection/v3-flow-coverage",
        "x2": {
            "variant": "X2_PROSPECTIVE_NEW_PACKETS_NEW_ITEMS",
            "packet_rule": SELECTOR_ID,
            "items": {"path": str(ITEMS)},
        },
        "original_selection": {"path": str(ORIGINAL)},
        "cells": cells,
    }
    _write_once(root / OUT / "selected_packet_plan.json", document)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
