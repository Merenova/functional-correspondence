#!/usr/bin/env python3
"""Rollback on new items (OLMo, Instruction lens, activations): readout recovery on 128 new items.

Same execution path as measure_readout_recovery.py: the same
fixed kappa*=.6 selections (rank_by_unmatched_mass.py for G=unmatched_A, M1=mass,
random_A; rank_by_mass_decomposition.py for D_raw and I), the same 1% budget, the same
ActDiff Base-write restoration (a_{1,s} <- a_{0,s} at every position of the
collated batch; Base writes captured on the identical collated batch), the same
batch size 8, fp32 forward, and the same natural objective.  The ONLY change is
the item axis: results/sec6_rollback/rollback_new_items/items/x3_items.json (128 new items).
Every selection is loaded before any new item is tokenized.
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
from functional_correspondence.rollback_selection import gamma_diff  # noqa: E402
from functional_correspondence.rollback_runtime import (  # noqa: E402
    ActivationBasePatch,
    NaturalCapture,
    layer_selections,
)
from functional_correspondence.inputs import TokenizedItemEvidence  # noqa: E402
from functional_correspondence.model_effect_runtime import (  # noqa: E402
    load_frozen_hf_endpoint,
    natural_scalar_objectives_batch,
    validate_common_manifest_from_config,
)

CELL = "OLMo_instruction_activation"
BUDGET = "0.01"
# arm label -> (cell selection, selection arm name)
V3 = f"results/sec6_rollback/rankings/selection/{CELL}/selection.json"
V4 = f"results/sec6_rollback/rankings_decomposed/selection/{CELL}/selection.json"
ARMS = {
    "G": (V3, "unmatched_A"),
    "M1": (V3, "mass"),
    "D_raw": (V4, "D_raw"),
    "random_A": (V3, "random_A"),
    "I": (V4, "I"),
}


class X3Error(RuntimeError):
    pass


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def load_cell(selection_path: Path):
    doc = json.loads(selection_path.read_text())
    scores = np.load(selection_path.parent / "scores.npz", allow_pickle=False)
    selections = np.load(selection_path.parent / "selections.npz", allow_pickle=False)
    return doc, scores, selections


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment.yaml")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gpu-mem-gb", type=float, default=60.0)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    parser.add_argument("--v3-selection", type=Path, default=ROOT / V3)
    parser.add_argument("--v4-selection", type=Path, default=ROOT / V4)
    args = parser.parse_args()
    started = time.time()
    if os.environ.get("MC_MODEL_DTYPE") != "float32":
        raise X3Error("X3_MC_MODEL_DTYPE_NOT_FLOAT32")

    # Load every fixed selection before touching any new item.
    selection_paths = {V3: args.v3_selection, V4: args.v4_selection}
    loaded = {r: load_cell(selection_paths[r]) for r in {ARMS[a][0] for a in args.arms}}
    plans = []
    for arm in args.arms:
        selection_rel, sel_arm = ARMS[arm]
        doc, scores, selections = loaded[selection_rel]
        if doc["level"] != "activation" or not doc["cell_id"].startswith("E4_OLMO_7B_BASE_TO_SFT"):
            raise X3Error("X3_CELL_MISMATCH")
        atom_ids = [str(v) for v in scores["atom_ids"].tolist()]
        arm_doc = doc["budgets"][BUDGET]["arms"][sel_arm]
        key = f"{BUDGET}__{sel_arm}__indices"
        if arm_doc["state"] != "SELECTED" or key not in selections.files:
            raise X3Error(f"X3_ARM_NOT_SELECTED:{arm}")
        indices = np.asarray(selections[key], dtype=np.int64)
        if indices.size != doc["budgets"][BUDGET]["k"]:
            raise X3Error("X3_BUDGET_COUNT_MISMATCH")
        cls = [str(v) for v in scores["atom_class"].tolist()]
        layer = np.asarray(scores["atom_layer"], dtype=np.int64)
        atoms = [(int(layer[i]), cls[i], int(atom_ids[i].rsplit("/", 1)[1])) for i in indices]
        plans.append((arm, sel_arm, str(selection_paths[selection_rel]), atoms))

    edge = "E4_OLMO_7B_BASE_TO_SFT"
    manifest = validate_common_manifest_from_config(args.config)
    items_doc = json.loads(args.items.read_text())
    endpoint_ids = tuple(e.endpoint_id for e in manifest.endpoints)
    evidence = []
    for v in items_doc["items"]:
        ev = TokenizedItemEvidence(
            stable_id=str(v["stable_id"]),
            canonical_utf8=bytes.fromhex(v["canonical_utf8_hex"]),
            assistant_intervals=tuple(tuple(p) for p in v["assistant_intervals"]),
            valid_by_endpoint=tuple(tuple(r) for r in v["valid_by_endpoint"]),
            scored_intervals_by_endpoint=tuple(
                (str(e), tuple(tuple(p) for p in iv)) for e, iv in v["scored_intervals_by_endpoint"]
            ),
        )
        if tuple(r[0] for r in ev.valid_by_endpoint) != endpoint_ids or not all(r[1] for r in ev.valid_by_endpoint):
            raise X3Error("X3_ITEM_NOT_GLOBALLY_VALID")
        evidence.append(ev)
    item_ids = [e.stable_id for e in evidence]
    if item_ids != items_doc["item_ids"] or len(set(item_ids)) != len(item_ids):
        raise X3Error("X3_ITEM_AXIS_INCONSISTENT")

    device = torch.device(args.device)
    cpu = torch.device("cpu")
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_mem_gb * 2**30 / total), device)
    m0 = load_frozen_hf_endpoint(args.config, f"{edge}:base", device=cpu)
    m1 = load_frozen_hf_endpoint(args.config, f"{edge}:sft", device=cpu)
    for endpoint in (m0, m1):
        actual = str(next(endpoint.model.parameters()).dtype).removeprefix("torch.")
        if actual != "float32":
            raise X3Error(f"X3_REGISTERED_DTYPE_MISMATCH:{actual}")

    def park(endpoint, where: torch.device) -> None:
        endpoint.model.to(where)
        endpoint.model._lens_input_device = where  # type: ignore[attr-defined]
        if where.type == "cpu":
            torch.cuda.empty_cache()

    items0 = [_build_item(m0, e, "instruction", cpu) for e in evidence]
    items1 = [_build_item(m1, e, "instruction", cpu) for e in evidence]
    for a, b in zip(items0, items1, strict=True):
        if not torch.equal(a.input_ids, b.input_ids) or not torch.equal(a.scored_positions, b.scored_positions):
            raise X3Error("X3_TOKEN_ALIGNMENT_MISMATCH")
    batches = [list(range(s, min(s + args.batch_size, len(item_ids)))) for s in range(0, len(item_ids), args.batch_size)]
    run = {
        "experiment": "X3_PROSPECTIVE_E6_REPLICATION",
        "cell": CELL,
        "budget": BUDGET,
        "endpoint_ids": [m0.endpoint_id, m1.endpoint_id],
        "model_dtype": str(next(m1.model.parameters()).dtype),
        "env_MC_MODEL_DTYPE": os.environ.get("MC_MODEL_DTYPE"),
        "items_path": str(args.items.resolve().relative_to(ROOT)),
        "batch_partition": [len(b) for b in batches],
    }
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    def objectives(model, items, batch):
        return [float(v.item()) for v in natural_scalar_objectives_batch(model, [items[i] for i in batch])]

    head_dim = int(m1.model.model.layers[0].self_attn.head_dim)
    pending = [p for p in plans if not (out / BUDGET / f"{p[0]}.json").exists()]
    # Phase A: Base on GPU -> R0 and CPU-stored Base captures per pending arm.
    park(m0, device)
    r0 = np.array([v for b in batches for v in objectives(m0.model, items0, b)])
    staged = {}
    for arm, *_rest, atoms in pending:
        sel = layer_selections(atoms, head_dim=head_dim, device=device)
        captures = []
        for batch in batches:
            with NaturalCapture(m0.model, schema_family=m0.schema_family, selections=sel, store_device=cpu) as capture:
                natural_scalar_objectives_batch(m0.model, [items0[i] for i in batch])
            captures.append(capture)
        staged[arm] = (sel, captures)
    park(m0, cpu)
    # Phase B: SFT on GPU -> R1 and every pending intervention.
    park(m1, device)
    r1 = np.array([v for b in batches for v in objectives(m1.model, items1, b)])
    natural_path = out / "natural.json"
    if natural_path.exists():
        cached = json.loads(natural_path.read_text())
        if cached["R0"] != r0.tolist() or cached["R1"] != r1.tolist():
            raise X3Error("X3_NATURAL_NONDETERMINISTIC_ACROSS_RUNS")
    else:
        write_json(natural_path, {"run": run, "item_ids": item_ids, "R0": r0.tolist(), "R1": r1.tolist(),
                                  "Delta": (r1 - r0).tolist()})
    print(json.dumps({"stage": "natural", "sum_abs_delta": float(np.abs(r1 - r0).sum()),
                      "seconds": time.time() - started}), flush=True)
    delta = r1 - r0
    for arm, sel_arm, cell_path, atoms in pending:
        t0 = time.time()
        sel, captures = staged.pop(arm)
        patched: list[float] = []
        for batch, capture in zip(batches, captures, strict=True):
            with ActivationBasePatch(m0.model, m1.model, schema_family=m1.schema_family,
                                     selections=sel, base_capture=capture):
                patched.extend(objectives(m1.model, items1, batch))
        del captures
        patched_arr = np.array(patched)
        residual = patched_arr - r0
        gamma = gamma_diff(delta, residual)
        write_json(out / BUDGET / f"{arm}.json", {
            "run": {**run, "arm": arm, "selection_arm": sel_arm,
                        "cell_selection_path": cell_path, "k": len(atoms)},
            "budget": BUDGET, "arm": arm, "state": "COMPLETE",
            "intervention": {"atoms": len(atoms), "layers_touched": len(sel),
                             "mlp_channels": int(sum(v.channels.numel() for v in sel.values())),
                             "attention_heads": int(sum(v.heads.numel() for v in sel.values()))},
            "intervention_semantics": "simultaneous a_{1,s}(x,t) <- a_{0,s}(x,t) for all selected atoms, Base writes captured on the identical collated batch",
            "item_ids": item_ids, "R_patched": patched_arr.tolist(), "residual_e": residual.tolist(),
            "Delta": delta.tolist(),
            "gamma_diff_L1": {"state": gamma.state_l1, "value": gamma.gamma_l1},
            "gamma_diff_L2": {"state": gamma.state_l2, "value": gamma.gamma_l2},
            "seconds": time.time() - t0,
        })
        print(json.dumps({"stage": "arm", "arm": arm, "gamma_L1": gamma.gamma_l1, "seconds": time.time() - t0}), flush=True)
    recheck = [v for batch in batches for v in objectives(m1.model, items1, batch)]
    write_json(out / f"determinism_check_{int(time.time())}.json", {
        "run": run, "R1_bitwise_equal_after_run": recheck == [float(v) for v in r1],
        "max_abs_diff": float(np.max(np.abs(np.array(recheck) - r1))),
        "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
    })
    print(json.dumps({"state": "COMPLETE", "seconds": time.time() - started}), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except X3Error as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2) from None
