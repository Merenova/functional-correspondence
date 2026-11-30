#!/usr/bin/env python3
"""Select the section 5.1 top-flow sets from the certified couplings of the earlier set plan.

This selector never resolves an LP.  It takes each first-accepted
certified primal, ranks its positive source rows by transported mass, takes
the 1% prefix, and deterministically balances that prefix into eight packet
interventions.  No exact outcome is opened here.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))

from functional_correspondence.geometry.l1_tv.coarse16_certified_runner import (  # noqa: E402
    coarse16_signed_factors_and_mass,
)
from functional_correspondence.set_interventions import e4r_packet_weight_doses
from functional_correspondence.flow_sets import select_e4r_v3_flow_packets


V2_SELECTION = Path("results/sec5_prediction/top_flow_sets_inputs/selected_packet_plan.json")
OUTPUT_ROOT = Path("results/sec5_prediction/top_flow_sets")
_CELLS = ("OLMo/general", "OLMo/instruction", "Tulu/general", "Tulu/instruction")


class E4RSuccessorFreezeError(RuntimeError):
    pass


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _bank(root: Path, *, edge_id: str, lens: str, endpoint: str) -> tuple[np.ndarray, np.ndarray]:
    path = root / "results/method/weight_groups/effect_banks" / f"{edge_id}__{lens}" / endpoint / "weight_effects_atom_by_item_coarse16_contiguous_f32.npy"
    try:
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        if values.ndim != 2:
            raise ValueError
        _factors, mass = coarse16_signed_factors_and_mass(values.T)
        return np.asarray(values), mass
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise E4RSuccessorFreezeError("INVALID_E4R_COARSE_WEIGHT_BANK") from error


def _ids(count: int) -> tuple[str, ...]:
    return tuple(f"coarse16/contiguous/g{index:06d}" for index in range(count))


def _write_once(path: Path, document: Mapping[str, object]) -> None:
    payload = (_canonical(document) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise E4RSuccessorFreezeError("E4R_SUCCESSOR_SELECTION_IMMUTABLE_CONFLICT")
        return
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".json", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
        os.link(temporary, path)
    except FileExistsError:
        if path.read_bytes() != payload:
            raise E4RSuccessorFreezeError("E4R_SUCCESSOR_SELECTION_IMMUTABLE_CONFLICT")
    finally:
        temporary.unlink(missing_ok=True)


class E4RV3FreezeError(RuntimeError):
    pass


def _load_json(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError
        return value
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise E4RV3FreezeError("INVALID_E4R_V3_JSON_PARENT") from error


def _load_v2_selection(v2_selection_path: Path) -> dict[str, object]:
    v2 = _load_json(v2_selection_path)
    try:
        if (
            v2.get("schema") != "l1-tv-e4r-packet-realization-restoration-selection/v2"
            or tuple(v2["cells"].keys()) != _CELLS
        ):
            raise ValueError
    except (KeyError, TypeError, ValueError) as error:
        raise E4RV3FreezeError("INVALID_E4R_V3_V2_SELECTION") from error
    return v2


def _source_parent_document(
    *,
    root: Path,
    output_root: Path,
    cell: str,
    v2_cell: Mapping[str, object],
    packets: object,
    selection: object,
) -> tuple[Path, dict[str, object]]:
    try:
        parent = v2_cell["source_packet_parent"]
        prior = _load_json(root / str(parent["path"]))
        item_panels = prior["item_panels"]
        if not isinstance(item_panels, Mapping):
            raise ValueError
    except (KeyError, TypeError, ValueError) as error:
        raise E4RV3FreezeError("INVALID_E4R_V3_V2_SOURCE_PACKET_PARENT") from error
    document: dict[str, object] = {
        "schema": "l1-tv-e4r-flow-covered-source-packet-plan/v3",
        "cell": cell,
        "edge_id": v2_cell["edge_id"],
        "lens": v2_cell["lens"],
        "partition_arm_id": "contiguous_k16",
        "selected_kappa": v2_cell["selected_kappa"],
        "item_panels": item_panels,
        "v2_source_packet_parent": {"path": str(parent["path"])},
        "flow_covered_selection": selection,
        "packets": packets,
    }
    path = root / output_root / "source_packet_plans" / f"{cell.replace('/', '__')}.json"
    _write_once(path, document)
    return path, document


def _runtime_input_expectations(*, edge_id: str, lens: str) -> dict[str, object]:
    """Conventional locations of the partition and banks the outcome runner needs."""
    fine_atom_count = 1_581_056 if "OLMO" in edge_id else 1_703_936
    partition = (
        Path("results/method/weight_groups/partitions")
        / f"{edge_id}__{lens}"
        / "contiguous_k16.npz"
    )
    weight_root = Path("results/method/weight_groups/effect_banks") / f"{edge_id}__{lens}"
    activation_root = Path("results/method/effect_banks")
    return {
        "partition": {
            "path": str(partition),
            "kind": "contiguous",
            "fine_atom_count": fine_atom_count,
        },
        "weight_banks": {
            role: {
                "path": str(
                    weight_root / role / "weight_effects_atom_by_item_coarse16_contiguous_f32.npy"
                ),
            }
            for role in ("base", "sft")
        },
        "activation_banks": {
            role: {
                "path": str(
                    activation_root
                    / f"{edge_id}__{role}__{lens}"
                    / "activation_effects_atom_by_item_f32.npy"
                ),
                "metadata_path": str(
                    activation_root / f"{edge_id}__{role}__{lens}" / "metadata.json"
                ),
                "endpoint_id": f"{edge_id}:{role}",
                "lens": lens,
                "geometry_id": "l1-signsplit-tv-unified-dfunc/v1",
            }
            for role in ("base", "sft")
        },
    }


def _cell_document(
    root: Path, *, output_root: Path, cell: str, v2_cell: Mapping[str, object]
) -> dict[str, object]:
    try:
        selected_weight = v2_cell["selected_weight"]
        selected_activation = v2_cell["selected_activation"]
        edge_id = str(v2_cell["edge_id"])
        lens = str(v2_cell["lens"])
        with np.load(root / str(selected_weight["payload_path"]), allow_pickle=False) as archive:
            rows = np.asarray(archive["rows"], dtype=np.int64)
            columns = np.asarray(archive["columns"], dtype=np.int64)
            values = np.asarray(archive["values"], dtype=np.float64)
    except (KeyError, OSError, TypeError, ValueError) as error:
        raise E4RV3FreezeError("INVALID_E4R_V3_SELECTED_WEIGHT_PARENT") from error
    source_bank, source_mass = _bank(root, edge_id=edge_id, lens=lens, endpoint="base")
    target_bank, target_mass = _bank(root, edge_id=edge_id, lens=lens, endpoint="sft")
    flow_selection = select_e4r_v3_flow_packets(
        atom_ids=_ids(source_bank.shape[0]),
        rows=rows,
        values=values,
    )
    selection_record = {
        "state": flow_selection.state,
        "selector_id": "e4r-v3-positive-row-flow-prefix-then-lpt/v1",
        "coverage_fraction": flow_selection.coverage_fraction,
        "packet_count": flow_selection.packet_count,
        "total_transported_mass": flow_selection.total_transported_mass,
        "target_prefix_transported_mass": flow_selection.target_prefix_transported_mass,
        "covered_transport_fraction": flow_selection.covered_transport_fraction,
        "required_prefix_count": flow_selection.required_prefix_count,
        "selected_prefix_count": flow_selection.selected_prefix_count,
        "ranked_atom_ids": list(flow_selection.ranked_atom_ids),
        "selected_atom_ids": list(flow_selection.selected_atom_ids),
        "selected_atom_transport_mass": list(flow_selection.selected_atom_transport_mass),
        "packet_transport_mass": list(flow_selection.packet_transport_mass),
    }
    packet_rows: list[dict[str, object]] = []
    if flow_selection.state == "DEFINED":
        for packet_index, source_atom_ids in enumerate(flow_selection.packet_atom_ids):
            dose = e4r_packet_weight_doses(
                source_atom_ids=_ids(source_bank.shape[0]),
                target_atom_ids=_ids(target_bank.shape[0]),
                source_mass=source_mass,
                target_mass=target_mass,
                rows=rows,
                columns=columns,
                values=values,
                packet_source_atom_ids=source_atom_ids,
            )
            packet_rows.append(
                {
                    "packet_index": packet_index,
                    "source_packet_atom_ids": list(source_atom_ids),
                    "source_packet_row_flow": flow_selection.packet_transport_mass[packet_index],
                    "state": dose.state,
                    "transported_mass": dose.transported_mass,
                    "source_group_doses": dose.source_doses,
                    "target_group_doses": dose.target_doses,
                }
            )
    else:
        packet_rows = [{"packet_index": index, "state": flow_selection.state} for index in range(8)]
    source_path, _source_document = _source_parent_document(
        root=root,
        output_root=output_root,
        cell=cell,
        v2_cell=v2_cell,
        packets={"entries": packet_rows},
        selection=selection_record,
    )
    return {
        "state": "FROZEN_PRE_OUTCOME"
        if flow_selection.state == "DEFINED"
        else flow_selection.state,
        "edge_id": edge_id,
        "lens": lens,
        "partition_arm": "contiguous_k16",
        "selected_kappa": v2_cell["selected_kappa"],
        "selected_weight": selected_weight,
        "selected_activation": selected_activation,
        "v2_selection_cell": {
            "selected_kappa": v2_cell["selected_kappa"],
            "criterion": v2_cell["criterion"],
        },
        "source_packet_parent": {"path": str(source_path.relative_to(root))},
        "runtime_input_expectations": _runtime_input_expectations(edge_id=edge_id, lens=lens),
        "flow_covered_selection": selection_record,
        "packets": packet_rows,
    }


def build_document(
    root: Path, *, v2_selection_path: Path, output_root: Path = OUTPUT_ROOT
) -> dict[str, object]:
    v2 = _load_v2_selection(v2_selection_path)
    cells: dict[str, object] = {}
    for cell in _CELLS:
        row = v2["cells"][cell]
        if not isinstance(row, Mapping) or row.get("state") != "FROZEN_PRE_OUTCOME":
            raise E4RV3FreezeError("INVALID_E4R_V3_V2_CELL")
        cells[cell] = _cell_document(root, output_root=output_root, cell=cell, v2_cell=row)
    return {
        "schema": "l1-tv-e4r-packet-realization-restoration-selection/v3-flow-coverage",
        "v2_selection_parent": {"path": str(v2_selection_path.relative_to(root))},
        "cells": cells,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--v2-selection", type=Path, default=V2_SELECTION)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT / "selected_packet_plan.json")
    args = parser.parse_args(argv)
    try:
        root = args.root.resolve()
        v2_selection = (
            args.v2_selection if args.v2_selection.is_absolute() else root / args.v2_selection
        )
        output_root = args.output_root if args.output_root.is_absolute() else root / args.output_root
        output_root.resolve().relative_to((root / "results").resolve())
        output = args.output if args.output.is_absolute() else root / args.output
        output.resolve().relative_to(output_root.resolve())
        _write_once(
            output,
            build_document(
                root,
                v2_selection_path=v2_selection,
                output_root=output_root.relative_to(root),
            ),
        )
    except (E4RV3FreezeError, OSError, RuntimeError, ValueError) as error:
        print(f"E4R_V3_FREEZE_FAILED:{error}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
