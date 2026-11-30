#!/usr/bin/env python3
# ruff: noqa: E402, E501
"""Section 5.2 target sets: exact held-out execution of one selected cell.

Reads the cell selection file written by the selection stage and opens D_E5.  One
simultaneous exact intervention per prescription (source: one atom; target: the whole
fixed arm support at its common fractional dose).  Items are batched at the
registered B=32 with a per-prescription singleton-vs-batch parity witness (code path
reused from remove_groups_jointly.py); prescriptions are never mixed inside one forward batch.
Identical prescriptions inside a cell are evaluated once (reuse rule:
identical endpoint, items, support, doses, semantics and runtime).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["MC_MODEL_DTYPE"] = "float32"  # registered float32 forwards (configs/experiment.yaml)
os.environ.setdefault("MC_E5W_ITEM_BATCH_SIZE", "32")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from functional_correspondence import target_sets as sel

PROFILES = {
    "v1": "results/sec5_prediction/target_sets_first_design",
    "r12": "results/sec5_prediction/target_sets",
    "r12_q025": "results/sec5_prediction/target_sets/sensitivity_q025",
    "r12_q075": "results/sec5_prediction/target_sets/sensitivity_q075",
}
OUT = Path(PROFILES["v1"])
V1_OUTCOMES = Path("results/sec5_prediction/target_sets_first_design/outcomes")
REUSE_KEYS = ("endpoint", "kind", "doses", "model_dtype", "item_batch_size")


def set_profile(name: str) -> None:
    global OUT
    OUT = Path(PROFILES[name])


def _reuse_key(prescription: dict) -> str:
    view = {k: prescription[k] for k in REUSE_KEYS}
    view["doses"] = sorted([str(a), float(d)] for a, d in view["doses"])
    return sel.canonical_json(view)


def v1_reuse_index(root: Path, label: str, item_ids: tuple[str, ...]) -> dict[str, tuple[Path, np.ndarray]]:
    """Reusable first-design (profile ``v1``) arm executions: identical in endpoint, items,
    support, doses, dtype and batch size."""
    index: dict[str, tuple[Path, np.ndarray]] = {}
    for kind in ("source", "target"):
        for path in sorted((root / V1_OUTCOMES / label / kind).glob("*.npz")):
            with np.load(path, allow_pickle=False) as archive:
                if tuple(str(value) for value in archive["item_ids"].tolist()) != item_ids:
                    continue
                prescription = json.loads(str(archive["prescription_json"].item()))
                index[_reuse_key(prescription)] = (path, np.asarray(archive["effect"], dtype=np.float32))
    return index
CONFIG = Path("configs/experiment.yaml")


def load_cell(root: Path, label: str, selection_path: Path | None = None) -> dict:
    path = root / OUT / "selection" / f"{label}.json" if selection_path is None else selection_path
    return json.loads(path.read_text())


def prescriptions(cell: dict) -> tuple[list[dict], dict[str, list], dict[str, str]]:
    """Defined cases, unique target prescriptions, and the file name of each prescription.

    A target prescription is named after the first case and arm that uses it.
    """
    cases = [c for c in cell["cases"] if c["state"] == sel.DEFINED]
    stems = [sel.case_file_stem(case["case_id"]) for case in cases]
    if len(set(stems)) != len(stems):
        raise RuntimeError("E5IS_CASE_FILE_NAME_COLLISION")
    unique: dict[str, list] = {}
    names: dict[str, str] = {}
    for case, stem in zip(cases, stems, strict=True):
        for arm, doses in case["target_doses"].items():
            key = sel.prescription_key(doses)
            unique.setdefault(key, doses)
            names.setdefault(key, f"{stem}__{arm}")
    return cases, unique, names


def _save(path: Path, **arrays: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def _valid(path: Path, prescription: dict) -> np.ndarray | None:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["prescription_json"].item()) != sel.canonical_json(prescription):
            raise RuntimeError(f"E5IS_STALE_OUTPUT_CONFLICT:{path}")
        return np.asarray(archive["effect"], dtype=np.float32)


def run(root: Path, label: str, device: str, allow_v1_reuse: bool = True, selection_path: Path | None = None) -> None:
    import torch

    from functional_correspondence.experiments.target_set_inputs import _default_e5_atom_enumerator, _default_e5_item_builder
    from functional_correspondence.model_effect_runtime import load_frozen_hf_endpoint
    from experiments.sec5_prediction import remove_groups_jointly as current

    cell = load_cell(root, label, selection_path)
    edge_id, lens, level = cell["edge_id"], cell["lens"], cell["level"]
    item_ids = tuple(cell["item_axis"]["D_E5_item_ids"])
    from functional_correspondence.exact_removal_items import load_exact_e5_items
    from functional_correspondence.model_effect_runtime import validate_common_manifest_from_config

    manifest = validate_common_manifest_from_config(root / CONFIG)
    if tuple(load_exact_e5_items(root / "inputs/exact_removal_items.json", parent_manifest=manifest).split_ids[lens]["D_E5"]) != item_ids:
        raise RuntimeError("INVALID_E5IS_ITEM_AXIS")
    if cell.get("model_dtype") != "float32":
        raise RuntimeError("INVALID_REGISTERED_DTYPE")
    cases, unique, names = prescriptions(cell)
    out = root / OUT / "outcomes" / label
    common = {
        "model_dtype": os.environ["MC_MODEL_DTYPE"],
        "item_batch_size": current.E5W_ITEM_BATCH_SIZE,
    }
    members = None
    if level == "weight":
        from functional_correspondence.geometry.l1_tv.coarse16_partition import load_partition

        members = load_partition(
            current._partition_path(root, edge_id, lens), expected_kind="contiguous", expected_reference_endpoint_id=None,
            expected_fine_atom_count=1_581_056 if "OLMO" in edge_id else 1_703_936,
        ).members

    def native(atoms, doses):
        rows = tuple((str(a), float(d)) for a, d in doses)
        return current._group_doses_to_native(rows, atoms, members) if level == "weight" else rows

    reuse = v1_reuse_index(root, label, item_ids) if OUT != Path(PROFILES["v1"]) and allow_v1_reuse else {}
    reused_log = []

    def endpoint_pass(endpoint_id: str, jobs: list[tuple[str, str, list]]) -> None:
        pending = []
        for kind, key, doses in jobs:
            prescription = {**common, "endpoint": endpoint_id, "kind": kind, "key": key, "doses": [[str(a), float(d)] for a, d in doses]}
            path = out / kind / f"{key}.npz"
            if _valid(path, prescription) is not None:
                continue
            hit = reuse.get(_reuse_key(prescription))
            if hit is not None:
                source_path, effect = hit
                ref = {"path": str(source_path.relative_to(root))}
                _save(path, effect=effect, item_ids=np.asarray(item_ids), prescription_json=np.asarray(sel.canonical_json(prescription)),
                      reused_from_json=np.asarray(sel.canonical_json(ref)))
                reused_log.append({"kind": kind, "key": key, **ref})
                print(f"{label} REUSED_STAGE_D {kind} {key[:12]} <- {ref['path']}", flush=True)
                continue
            pending.append((kind, key, doses, prescription, path))
        if not pending:
            return
        endpoint = load_frozen_hf_endpoint(root / CONFIG, endpoint_id, device=torch.device(device))
        try:
            if str(next(endpoint.model.parameters()).dtype) != "torch.float32":
                raise RuntimeError("INVALID_REGISTERED_DTYPE_MISMATCH")
            atoms = _default_e5_atom_enumerator(endpoint, level)
            items = _default_e5_item_builder(root)(endpoint, item_ids, lens)
            natural = current._natural_cache(endpoint.model, item_ids=item_ids, items=items)
            for index, (kind, key, doses, prescription, path) in enumerate(pending):
                native_doses = native(atoms, doses)
                vector = current._exact_effect_vector(
                    endpoint.model, schema_family=endpoint.schema_family, item_ids=item_ids, items=items,
                    atoms=atoms, doses=native_doses, natural=natural,
                    batch_output=out / "parity" / f"{key}.npz", batch_endpoint=endpoint_id,
                    batch_role=kind, batch_identity={**{k: v for k, v in prescription.items() if k != "doses"}, "item_ids": list(item_ids), "support_ids": [a for a, _ in native_doses], "strengths": [list(r) for r in native_doses]},
                )
                _save(path, effect=np.asarray(vector, dtype=np.float32), item_ids=np.asarray(item_ids), prescription_json=np.asarray(sel.canonical_json(prescription)))
                print(f"{label} {endpoint_id} {kind} {index + 1}/{len(pending)} {key[:12]}", flush=True)
        finally:
            del endpoint
            torch.cuda.empty_cache()

    source_jobs = [("source", sel.case_file_stem(case["case_id"]), case["source_doses"]) for case in cases]
    target_jobs = [("target", names[key], doses) for key, doses in sorted(unique.items())]
    endpoint_pass(f"{edge_id}:base", source_jobs)
    endpoint_pass(f"{edge_id}:sft", target_jobs)
    for case in cases:
        skey = sel.case_file_stem(case["case_id"])
        source = _valid(out / "source" / f"{skey}.npz", {**common, "endpoint": f"{edge_id}:base", "kind": "source", "key": skey, "doses": [[str(a), float(d)] for a, d in case["source_doses"]]})
        arms = list(case["target_doses"])
        targets = []
        for arm in arms:
            content = sel.prescription_key(case["target_doses"][arm])
            key = names[content]
            vec = _valid(out / "target" / f"{key}.npz", {**common, "endpoint": f"{edge_id}:sft", "kind": "target", "key": key, "doses": [[str(a), float(d)] for a, d in unique[content]]})
            targets.append(vec)
        if source is None or any(v is None for v in targets):
            raise RuntimeError("E5IS_INCOMPLETE_CASE_EFFECTS")
        _save(
            out / "cases" / f"{skey}.npz",
            case_id=np.asarray(case["case_id"]), design=np.asarray(case["design"]), arms=np.asarray(arms),
            item_ids=np.asarray(item_ids), source_exact_effect=np.asarray(source, dtype=np.float32),
            target_exact_effects=np.stack(targets).astype(np.float32),
            prescription_json=np.asarray([sel.prescription_key(case["target_doses"][a]) for a in arms]),
            runtime_json=np.asarray(sel.canonical_json(common)),
        )
    if reused_log:
        (out / "stage_d_reuse.json").write_text(json.dumps({"rule": "spec Stage D identical-prescription reuse from v1", "keys": list(REUSE_KEYS), "reused": reused_log}, indent=1) + "\n")
    print(f"DONE {label} cases={len(cases)} unique_target_prescriptions={len(unique)} reused={len(reused_log)}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--cell-label", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--profile", choices=tuple(PROFILES), default="r12")
    parser.add_argument("--selection", type=Path, default=None, help="cell selection file (default: <root>/<profile output>/selection/<cell-label>.json)")
    args = parser.parse_args(argv)
    set_profile(args.profile)
    run(args.root.resolve(), args.cell_label, args.device, allow_v1_reuse=args.profile == "r12", selection_path=args.selection)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
