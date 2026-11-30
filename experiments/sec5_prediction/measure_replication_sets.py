#!/usr/bin/env python3
"""Replication-set runner: measure_set_distributions.py (``r1``) executed unchanged on the
replication selection (new band packets, new item panels).

One thing is substituted around ``r1.execute_cells_r1`` (which runs unchanged):
item evidence.  v1._default_e4r_item_builder (predict_set_distributions.py) is replaced by a lookup into the
replication item file (the new panels are not in the common manifest or inputs/exact_removal_items.json).  Tokenization goes through the same
``tokenized_registered_item`` call with the same registered scored spans.
Batch sizes (profiles 32, restoration 16, one support per call) and the capture chunk (4) are those of measure_set_distributions.py.
The models must be loaded in float32 (MC_MODEL_DTYPE=float32).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.sec5_prediction import predict_set_distributions as v1  # noqa: E402
from experiments.sec5_prediction import measure_set_distributions as r1  # noqa: E402

SELECTION = Path("results/sec5_prediction/replication_sets/selected_packet_plan.json")
ITEMS = Path("results/sec5_prediction/replication_sets/items/x2_items.json")
OUTPUT_ROOT = Path("results/sec5_prediction/replication_sets/outcomes")
CAPTURE_CHUNK = 4


def _x2_item_builder_factory(items_path: Path):
    from functional_correspondence.exact_removal_items import _parse_item

    document = json.loads(items_path.read_text(encoding="utf-8"))
    evidence_by_id = {}
    for value in document["items"]:
        evidence = _parse_item(value)
        evidence_by_id[evidence.stable_id] = evidence

    def factory(_root: Path):
        def build(endpoint, item_ids, lens):
            from functional_correspondence.model_effect_runtime import tokenized_registered_item

            endpoint_id = getattr(endpoint, "endpoint_id", None)
            tokenizer = getattr(endpoint, "tokenizer", None)
            input_device = getattr(endpoint, "input_device", None)
            if not isinstance(endpoint_id, str) or tokenizer is None or input_device is None:
                raise v1.E4RSuccessorRunnerError("INVALID_E4R_PANEL_ENDPOINT")
            if lens not in {"general", "instruction"}:
                raise v1.E4RSuccessorRunnerError("INVALID_E4R_PANEL_LENS")
            out = {}
            for item_id in item_ids:
                try:
                    evidence = evidence_by_id[item_id]
                    scored = dict(evidence.scored_intervals_by_endpoint)[endpoint_id]
                except KeyError as error:
                    raise v1.E4RSuccessorRunnerError("X2_PANEL_ITEM_OR_ENDPOINT_EVIDENCE_MISSING") from error
                out[item_id] = tokenized_registered_item(
                    tokenizer, canonical_utf8=evidence.canonical_utf8, lens=lens,
                    assistant_intervals=evidence.assistant_intervals, registered_scored_intervals=scored,
                    device=input_device,
                )
            return out
        return build
    return factory


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--selection", type=Path, default=SELECTION)
    parser.add_argument("--items", type=Path, default=ITEMS)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--cell", choices=v1.E4R_EXECUTION_CELLS, required=True)
    parser.add_argument("--packets", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--source-only", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    try:
        root = args.root.resolve()
        selection = args.selection if args.selection.is_absolute() else root / args.selection
        items = args.items if args.items.is_absolute() else root / args.items
        packets = r1._parse_packets(args.packets)
        report = v1.preflight_cell(selection, args.cell)
        if os.environ.get("MC_MODEL_DTYPE") != "float32":
            raise v1.E4RSuccessorRunnerError("X2_REQUIRES_MC_MODEL_DTYPE_FLOAT32")
        if report["state"] != "READY_FOR_ROOT_REVIEW":
            raise v1.E4RSuccessorRunnerError(str(report["state"]))
        output_root = args.output_root if args.output_root.is_absolute() else root / args.output_root
        output_root.resolve().relative_to((root / "results").resolve())
        v1._default_e4r_item_builder = _x2_item_builder_factory(items)
        if args.execute:
            r1.execute_cells_r1(root=root, selection_path=selection, cell=args.cell, device=args.device,
                                output_root=output_root, packets=packets, activation_capture_layer_chunk=CAPTURE_CHUNK,
                                source_only=args.source_only)
            report["outcome_opened"] = not args.source_only
        report["x2"] = True
        report["packets"] = list(packets)
        print(json.dumps(report, sort_keys=True))
    except v1.E4RSuccessorRunnerError as error:
        print(f"X2_RUNNER_BLOCKED:{error}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
