#!/usr/bin/env python3
"""Execute the rollback readout-recovery outcomes for one cell.

Loads the cell selection before any held-out item is tokenized.  Each
arm/budget is one exact simultaneous intervention (WeightDiff Base-state
reversion or ActDiff Base-write patching) evaluated on instruction/D_E5 with a
fixed batch partition shared by the natural endpoints and every arm; no forward
batch mixes interventions.  Outputs are append-only and itemwise.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from functional_correspondence.effect_banks_runtime import _build_item  # noqa: E402
from functional_correspondence.rollback_selection import BUDGET_FRACTIONS, gamma_diff  # noqa: E402
from functional_correspondence.rollback_runtime import (  # noqa: E402
    ActivationBasePatch,
    NaturalCapture,
    layer_selections,
    weight_base_reversion,
)
from functional_correspondence.exact_removal_items import load_exact_e5_items  # noqa: E402
from functional_correspondence.model_effect_runtime import (  # noqa: E402
    load_frozen_hf_endpoint,
    natural_scalar_objectives_batch,
    validate_common_manifest_from_config,
)

OUT = ROOT / "results/sec6_rollback/rankings"


class OutcomeError(RuntimeError):
    pass


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def main() -> int:
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--selection", type=Path,
                        help="cell selection.json (default: <out-root>/selection/<cell>/selection.json); "
                             "scores.npz and selections.npz are read from the same directory")
    parser.add_argument("--items", type=Path, default=ROOT / "inputs/exact_removal_items.json")
    parser.add_argument("--weight-group-stats", type=Path,
                        help="prepass weight_group_stats.npz (default: <out-root>/prepass/<edge>/weight_group_stats.npz)")
    parser.add_argument("--require-dtype", choices=("float32", "bfloat16"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment.yaml")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--budgets", nargs="+", default=["0.05", "0.01", "0.10"])
    parser.add_argument("--out-root", type=Path, default=OUT)
    parser.add_argument("--gpu-mem-gb", type=float, default=60.0)
    parser.add_argument("--outcomes-subdir", default="outcomes")
    parser.add_argument("--arms", nargs="+", help="arm execution order (default: every arm in the cell selection)")
    args = parser.parse_args()
    OUT = args.out_root.resolve()
    started = time.time()
    selection_path = args.selection or OUT / "selection" / args.cell / "selection.json"
    doc = json.loads(selection_path.read_text())
    if any(b not in BUDGET_FRACTIONS for b in args.budgets):
        raise OutcomeError("E6_UNREGISTERED_BUDGET")
    level = doc["level"]
    edge = doc["cell_id"].split("/")[0]
    scores = np.load(selection_path.parent / "scores.npz", allow_pickle=False)
    selections = np.load(selection_path.parent / "selections.npz", allow_pickle=False)
    atom_ids = [str(v) for v in scores["atom_ids"].tolist()]
    manifest = validate_common_manifest_from_config(args.config)
    e5_items = load_exact_e5_items(args.items, parent_manifest=manifest)
    item_ids = list(e5_items.split_ids["instruction"]["D_E5"])
    evidence = {item.stable_id: item for item in e5_items.items}
    device = torch.device(args.device)
    cpu = torch.device("cpu")
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_mem_gb * 2**30 / total), device)
    # Both endpoints load on CPU; exactly one is parked on the GPU at a time.
    m0 = load_frozen_hf_endpoint(args.config, f"{edge}:base", device=cpu)
    m1 = load_frozen_hf_endpoint(args.config, f"{edge}:sft", device=cpu)
    required = args.require_dtype
    for endpoint in (m0, m1):
        actual = str(next(endpoint.model.parameters()).dtype).removeprefix("torch.")
        if required is not None and actual != required:
            raise OutcomeError(f"E6_REGISTERED_DTYPE_MISMATCH:{actual}")

    def park(endpoint, where: torch.device) -> None:
        endpoint.model.to(where)
        endpoint.model._lens_input_device = where  # type: ignore[attr-defined]
        if where.type == "cpu" and device.type == "cuda":
            torch.cuda.empty_cache()

    items0 = [_build_item(m0, evidence[i], "instruction", cpu) for i in item_ids]
    items1 = [_build_item(m1, evidence[i], "instruction", cpu) for i in item_ids]
    for a, b in zip(items0, items1, strict=True):
        if not torch.equal(a.input_ids, b.input_ids) or not torch.equal(a.scored_positions, b.scored_positions):
            raise OutcomeError("E6_HELD_OUT_TOKEN_ALIGNMENT_MISMATCH")
    batches = [list(range(s, min(s + args.batch_size, len(item_ids)))) for s in range(0, len(item_ids), args.batch_size)]
    run = {
        "cell": args.cell,
        "cell_id": doc["cell_id"],
        "endpoint_ids": [m0.endpoint_id, m1.endpoint_id],
        "model_dtype": str(next(m1.model.parameters()).dtype),
        "env_MC_MODEL_DTYPE": os.environ.get("MC_MODEL_DTYPE"),
        "placement": "one endpoint on GPU at a time; Base captures and Base weights for reversion on CPU",
        "item_axis": "exact_removal_items.json:instruction/D_E5",
        "batch_partition": [len(b) for b in batches],
    }
    out_dir = OUT / args.outcomes_subdir / args.cell
    out_dir.mkdir(parents=True, exist_ok=True)

    def objectives(model, items, batch):
        return [float(v.item()) for v in natural_scalar_objectives_batch(model, [items[i] for i in batch])]

    cls = [str(v) for v in scores["atom_class"].tolist()]
    layer = np.asarray(scores["atom_layer"], dtype=np.int64)
    if level == "weight":
        stats_path = args.weight_group_stats or OUT / "prepass" / edge / "weight_group_stats.npz"
        stats = np.load(stats_path, allow_pickle=False)
        names = [str(v) for v in stats["parameter_names"].tolist()]
        group_param = np.asarray(stats["group_parameter_index"], dtype=np.int64)
        group_axis = [str(v) for v in stats["group_axis"].tolist()]
        coords = np.asarray(stats["group_coordinates"], dtype=np.int64)
    head_dim = int(m1.model.model.layers[0].self_attn.head_dim)

    # Resolve the pending arm/budget work (append-only resume).
    pending: list[tuple[str, str, np.ndarray, dict, dict, Path]] = []
    for budget in args.budgets:
        arm_order = args.arms or list(doc["budgets"][budget]["arms"])
        if set(arm_order) - set(doc["budgets"][budget]["arms"]):
            raise OutcomeError("E6_UNKNOWN_ARM")
        for arm in arm_order:
            path = out_dir / budget / f"{arm}.json"
            key = f"{budget}__{arm}__indices"
            arm_doc = doc["budgets"][budget]["arms"][arm]
            if arm_doc["state"] != "SELECTED" or key not in selections.files:
                if not path.exists():
                    write_json(path, {"run": run, "budget": budget, "arm": arm, "state": arm_doc["state"]})
                continue
            indices = np.asarray(selections[key], dtype=np.int64)
            arm_run = {**run, "budget": budget, "arm": arm, "k": int(indices.size)}
            if path.exists():
                existing = json.loads(path.read_text())
                if existing.get("run") != arm_run:
                    raise OutcomeError(f"E6_APPEND_ONLY_OUTCOME_CONFLICT:{path}")
                print(json.dumps({"stage": "arm", "budget": budget, "arm": arm, "state": "VALIDATED_EXISTING"}), flush=True)
                continue
            pending.append((budget, arm, indices, arm_doc, arm_run, path))

    # Phase A: Base on GPU -> R0 and (ActDiff) CPU-stored Base captures per pending arm.
    natural_path = out_dir / "natural.json"
    cached = None
    if natural_path.exists():
        cached = json.loads(natural_path.read_text())
        if cached["run"] != run:
            raise OutcomeError("E6_NATURAL_CACHE_RUN_MISMATCH")
    staged: dict[tuple[str, str], tuple[dict, list]] = {}
    park(m0, device)
    r0 = np.array(cached["R0"]) if cached else np.array([v for b in batches for v in objectives(m0.model, items0, b)])
    if level == "activation":
        for budget, arm, indices, _doc, _bind, _path in pending:
            atoms = [(int(layer[i]), cls[i], int(atom_ids[i].rsplit("/", 1)[1])) for i in indices]
            sel = layer_selections(atoms, head_dim=head_dim, device=device)
            captures = []
            for batch in batches:
                with NaturalCapture(m0.model, schema_family=m0.schema_family, selections=sel, store_device=cpu) as capture:
                    natural_scalar_objectives_batch(m0.model, [items0[i] for i in batch])
                captures.append(capture)
            staged[(budget, arm)] = (sel, captures)
    park(m0, cpu)
    # Phase B: SFT on GPU -> R1 and every pending intervention.
    park(m1, device)
    if cached:
        r1 = np.array(cached["R1"])
        cache_state = "VALIDATED_CACHE_HIT"
    else:
        r1 = np.array([v for b in batches for v in objectives(m1.model, items1, b)])
        write_json(natural_path, {
            "run": run, "item_ids": item_ids, "R0": r0.tolist(), "R1": r1.tolist(),
            "Delta": (r1 - r0).tolist(),
        })
        cache_state = "COLD"
    print(json.dumps({"stage": "natural", "state": cache_state, "sum_abs_delta": float(np.abs(r1 - r0).sum()),
                      "seconds": time.time() - started}), flush=True)
    delta = r1 - r0
    for budget, arm, indices, arm_doc, arm_run, path in pending:
        t0 = time.time()
        intervention: dict[str, object] = {"atoms": int(indices.size)}
        patched: list[float] = []
        if level == "weight":
            masks: dict[str, tuple[set[int], set[int]]] = {}
            for i in indices:
                name = names[int(group_param[i])]
                rows, cols = masks.setdefault(name, (set(), set()))
                (rows if group_axis[i] == "output" else cols).update(int(c) for c in coords[i])
            with weight_base_reversion(m0.model, m1.model, {n: (sorted(r), sorted(c)) for n, (r, c) in masks.items()}) as counts:
                for batch in batches:
                    patched.extend(objectives(m1.model, items1, batch))
            intervention["union_parameter_elements"] = int(sum(counts.values()))
            intervention["matrices_touched"] = len(counts)
            if intervention["union_parameter_elements"] != arm_doc["weightdiff_union_parameters"]["union_parameter_count"]:
                raise OutcomeError("E6_UNION_PARAMETER_COUNT_MISMATCH")
            check = objectives(m1.model, items1, batches[0])
            if check != [float(v) for v in r1[batches[0]]]:
                raise OutcomeError("E6_WEIGHT_RESTORE_NONDETERMINISTIC")
        else:
            sel, captures = staged.pop((budget, arm))
            intervention["layers_touched"] = len(sel)
            intervention["mlp_channels"] = int(sum(v.channels.numel() for v in sel.values()))
            intervention["attention_heads"] = int(sum(v.heads.numel() for v in sel.values()))
            for batch, capture in zip(batches, captures, strict=True):
                with ActivationBasePatch(m0.model, m1.model, schema_family=m1.schema_family,
                                         selections=sel, base_capture=capture):
                    patched.extend(objectives(m1.model, items1, batch))
            del captures
        patched_arr = np.array(patched)
        residual = patched_arr - r0
        gamma = gamma_diff(delta, residual)
        write_json(path, {
            "run": arm_run,
            "budget": budget,
            "arm": arm,
            "state": "COMPLETE",
            "intervention": intervention,
            "intervention_semantics": (
                "W1[S] <- W0[S] on the tensor-element union of selected coarse16 row/column masks"
                if level == "weight"
                else "simultaneous a_{1,s}(x,t) <- a_{0,s}(x,t) for all selected atoms, Base writes captured on the identical collated batch"
            ),
            "item_ids": item_ids,
            "R_patched": patched_arr.tolist(),
            "residual_e": residual.tolist(),
            "Delta": delta.tolist(),
            "gamma_diff_L1": {"state": gamma.state_l1, "value": gamma.gamma_l1},
            "gamma_diff_L2": {"state": gamma.state_l2, "value": gamma.gamma_l2},
            "sums": {"abs_delta": gamma.sum_abs_delta, "abs_residual": gamma.sum_abs_residual,
                     "sq_delta": gamma.sum_sq_delta, "sq_residual": gamma.sum_sq_residual},
            "seconds": time.time() - t0,
        })
        print(json.dumps({"stage": "arm", "budget": budget, "arm": arm, "gamma_L1": gamma.gamma_l1,
                          "gamma_L2": gamma.gamma_l2, "seconds": time.time() - t0}), flush=True)
    recheck = [v for batch in batches for v in objectives(m1.model, items1, batch)]
    write_json(out_dir / f"determinism_check_{int(time.time())}.json", {
        "run": run, "R1_bitwise_equal_after_run": recheck == [float(v) for v in r1],
        "max_abs_diff": float(np.max(np.abs(np.array(recheck) - r1))),
        "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
    })
    print(json.dumps({"state": "COMPLETE", "cell": args.cell, "seconds": time.time() - started}), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except OutcomeError as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2) from None
