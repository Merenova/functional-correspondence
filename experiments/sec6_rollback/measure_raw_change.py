#!/usr/bin/env python3
"""Rollback pre-outcome prepass: raw change D (native diff energies) and ActDiff target mass.

Reads only selection-side inputs: endpoint weights, the registered discovery
axis (D_mass then D_role, 768 items, in the unified bank order), the unified
SFT activation effect bank, and the coarse16 partition.  It never tokenizes or reads a
held-out D_E5 item and never evaluates an outcome.

Outputs (per lineage, instruction lens):
- weight_group_stats.npz: per coarse16 group float64 ||W1||^2, ||W0||^2, ||W1-W0||^2
  and native slice metadata;
- activation_energy.npz: per native activation atom float64 E_x mean_t ||a1||^2,
  ||a0||^2, ||a1-a0||^2 over the discovery axis;
- activation_target_mass.npy: M_1 for the ActDiff cell;
- prepass_summary.json: run description (dtype, counts, energy convention).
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

from functional_correspondence.atoms.native import (  # noqa: E402
    enumerate_native_activation_atoms,
    enumerate_native_weight_slices,
)
from functional_correspondence.geometry.l1_tv.certified_runner import (  # noqa: E402
    signed_factors_and_mass,
)
from functional_correspondence.effect_banks_runtime import _build_item  # noqa: E402
from functional_correspondence.rollback_runtime import (  # noqa: E402
    ActivationEnergyHooks,
    EnergyAccumulator,
    NaturalCapture,
    weight_group_statistics,
)
from functional_correspondence.model_effect_runtime import (  # noqa: E402
    load_frozen_hf_endpoint,
    natural_scalar_objectives_batch,
    validate_common_manifest_from_config,
)

OUT_ROOT = ROOT / "results/sec6_rollback/raw_change"
EDGES = ("E4_OLMO_7B_BASE_TO_SFT", "E4_TULU_8B_BASE_TO_SFT")


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edge", choices=EDGES, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment.yaml")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--skip-activation", action="store_true")
    parser.add_argument("--skip-weight", action="store_true")
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--require-dtype", choices=("float32", "bfloat16"))
    parser.add_argument("--swap-group", type=int, default=48,
                        help="items per Base-capture group when only one endpoint fits the GPU budget")
    parser.add_argument("--gpu-mem-gb", type=float, default=60.0)
    args = parser.parse_args()
    edge = args.edge
    lens = "instruction"
    out = args.out_root / "prepass" / edge
    out.mkdir(parents=True, exist_ok=True)
    unified = ROOT / "results/method/effect_banks"
    meta_base = json.loads((unified / f"{edge}__base__{lens}/metadata.json").read_text())
    meta_sft = json.loads((unified / f"{edge}__sft__{lens}/metadata.json").read_text())
    partition = ROOT / f"results/method/weight_groups/partitions/{edge}__{lens}/contiguous_k16.npz"
    manifest = validate_common_manifest_from_config(args.config)
    device = torch.device(args.device)
    started = time.time()
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_mem_gb * 2**30 / total), device)
    cpu = torch.device("cpu")
    # Both endpoints are loaded on CPU; exactly one is parked on the GPU at a time.
    m0 = load_frozen_hf_endpoint(args.config, f"{edge}:base", device=cpu)
    m1 = load_frozen_hf_endpoint(args.config, f"{edge}:sft", device=cpu)
    if m0.schema_family != m1.schema_family:
        raise RuntimeError("E6_SCHEMA_FAMILY_MISMATCH")
    dtype_name = str(next(m1.model.parameters()).dtype).removeprefix("torch.")
    if args.require_dtype and dtype_name != args.require_dtype:
        raise RuntimeError(f"E6_REGISTERED_DTYPE_MISMATCH:{dtype_name}")

    def park(endpoint, where: torch.device) -> None:
        endpoint.model.to(where)
        endpoint.model._lens_input_device = where  # type: ignore[attr-defined]
        if where.type == "cpu" and device.type == "cuda":
            torch.cuda.empty_cache()
    summary: dict[str, object] = {
        "schema": "e6-diff-recovery-native-prepass/v1",
        "edge": edge,
        "lens": lens,
        "held_out_outcomes_accessed": False,
        "held_out_items_tokenized": False,
        "model_dtype": str(next(m1.model.parameters()).dtype),
        "env_MC_MODEL_DTYPE": os.environ.get("MC_MODEL_DTYPE"),
        "gpu_memory_cap_gb": args.gpu_mem_gb,
        "placement": "both endpoints loaded on CPU; one parked on GPU at a time; Base captures stored on CPU",
        "schema_family": m1.schema_family,
        "endpoint_ids": [m0.endpoint_id, m1.endpoint_id],
    }

    if not args.skip_weight:
        slices = enumerate_native_weight_slices(m1.model)
        ids = [atom.atom_id for atom in slices]
        if [a.atom_id for a in enumerate_native_weight_slices(m0.model)] != ids:
            raise RuntimeError("E6_WEIGHT_ATOM_INVENTORY_MISMATCH_BASE")
        with np.load(partition, allow_pickle=False) as archive:
            members = np.asarray(archive["members"], dtype=np.int64)
        if members.ndim != 2 or members.shape[1] != 16 or members.size != len(slices):
            raise RuntimeError("E6_PARTITION_MISMATCH")
        park(m1, device)
        stats = weight_group_statistics(m0.model, m1.model, slices=slices, members=members)
        names = sorted({atom.parameter_name for atom in slices})
        name_index = {name: i for i, name in enumerate(names)}
        params = dict(m1.model.named_parameters())
        shapes = np.array([tuple(params[name].shape) for name in names], dtype=np.int64)
        first = members[:, 0]
        group_param = np.array([name_index[slices[i].parameter_name] for i in first], dtype=np.int64)
        group_axis = np.array([slices[i].axis for i in first])
        group_class = np.array([slices[i].atom_class for i in first])
        group_layer = np.array([slices[i].layer for i in first], dtype=np.int64)
        coords = np.array([[slices[i].coordinate for i in row] for row in members], dtype=np.int64)
        for row_index, row in enumerate(members):
            atoms = [slices[i] for i in row]
            if len({(a.parameter_name, a.axis) for a in atoms}) != 1:
                raise RuntimeError(f"E6_GROUP_SPANS_MATRICES:{row_index}")
        path = out / "weight_group_stats.npz"
        np.savez(
            path,
            sft_energy=stats["sft_energy"],
            base_energy=stats["base_energy"],
            difference_energy=stats["difference_energy"],
            members=members,
            parameter_names=np.array(names),
            parameter_shapes=shapes,
            group_parameter_index=group_param,
            group_axis=group_axis,
            group_class=group_class,
            group_layer=group_layer,
            group_coordinates=coords,
        )
        summary["weight_group_count"] = int(members.shape[0])
        print(json.dumps({"stage": "weight", "groups": int(members.shape[0]),
                          "seconds": time.time() - started}), flush=True)

    if not args.skip_activation:
        atoms = enumerate_native_activation_atoms(m1.model)
        ids = [atom.atom_id for atom in atoms]
        # Target mass M_1 from the unified SFT activation effect bank.
        bank_path = unified / f"{edge}__sft__{lens}/activation_effects_atom_by_item_f32.npy"
        bank = np.load(bank_path, mmap_mode="r", allow_pickle=False)
        _factors, target_mass = signed_factors_and_mass(np.asarray(bank).T)
        del _factors
        mass_path = out / "activation_target_mass.npy"
        np.save(mass_path, np.asarray(target_mass, dtype=np.float64))
        print(json.dumps({"stage": "activation_mass", "seconds": time.time() - started}), flush=True)
        # Layer offsets in enumerate_native_activation_atoms order.
        offsets: list[int] = []
        layer_seen = -1
        for index, atom in enumerate(atoms):
            if atom.layer != layer_seen:
                if atom.layer != layer_seen + 1 or atom.atom_class != "mlp_channel" or atom.coordinate != 0:
                    raise RuntimeError("E6_ACTIVATION_ORDER_UNEXPECTED")
                offsets.append(index)
                layer_seen = atom.layer
        discovery = list(meta_sft["functional_item_ids"])
        if discovery != list(meta_base["functional_item_ids"]) or len(discovery) != 768:
            raise RuntimeError("E6_DISCOVERY_AXIS_MISMATCH")
        if discovery != [*manifest.split_ids[lens]["D_mass"], *manifest.split_ids[lens]["D_role"]]:
            raise RuntimeError("E6_DISCOVERY_AXIS_MANIFEST_MISMATCH")
        evidence = {item.stable_id: item for item in manifest.items}
        accumulator = EnergyAccumulator(len(atoms))
        constants: dict = {}
        token_count = 0
        for group_start in range(0, len(discovery), args.swap_group):
            group = discovery[group_start : group_start + args.swap_group]
            batches = [group[s : s + args.batch_size] for s in range(0, len(group), args.batch_size)]
            staged = []
            park(m1, cpu)
            park(m0, device)
            for batch_ids in batches:
                items0 = [_build_item(m0, evidence[i], lens, cpu) for i in batch_ids]
                items1 = [_build_item(m1, evidence[i], lens, cpu) for i in batch_ids]
                for a, b in zip(items0, items1, strict=True):
                    if not torch.equal(a.input_ids, b.input_ids):
                        raise RuntimeError("E6_DISCOVERY_TOKEN_ID_MISMATCH")
                with NaturalCapture(m0.model, schema_family=m0.schema_family, store_device=cpu) as capture:
                    natural_scalar_objectives_batch(m0.model, items0)
                staged.append((items1, capture))
            park(m0, cpu)
            park(m1, device)
            for items1, capture in staged:
                lengths = [int(item.input_ids.shape[1]) for item in items1]
                token_count += sum(lengths)
                with ActivationEnergyHooks(
                    m0.model,
                    m1.model,
                    schema_family=m1.schema_family,
                    base_capture=capture,
                    lengths=lengths,
                    layer_offsets=offsets,
                    accumulator=accumulator,
                    constants=constants,
                ):
                    natural_scalar_objectives_batch(m1.model, items1)
            del staged
            print(json.dumps({"stage": "activation_energy", "items": accumulator.items,
                              "seconds": time.time() - started}), flush=True)
        if accumulator.items != 768:
            raise RuntimeError("E6_DISCOVERY_AXIS_INCOMPLETE")
        path = out / "activation_energy.npz"
        np.savez(
            path,
            sft_energy=accumulator.sft / accumulator.items,
            base_energy=accumulator.base / accumulator.items,
            difference_energy=accumulator.diff / accumulator.items,
            atom_ids=np.array(ids),
            atom_class=np.array([atom.atom_class for atom in atoms]),
            atom_layer=np.array([atom.layer for atom in atoms], dtype=np.int64),
            atom_coordinate=np.array([atom.coordinate for atom in atoms], dtype=np.int64),
        )
        summary["activation_energy_convention"] = (
            "per-item mean over all valid token positions of float64 ||a_s||^2 terms, "
            "then mean over the 768 registered E4 discovery items (D_mass then D_role); "
            "writes use the registered E4 ActDiff residual-write semantics"
        )
        summary["discovery_token_count"] = token_count
    summary["seconds"] = time.time() - started
    atomic_json(out / "prepass_summary.json", summary)
    print(json.dumps({"state": "COMPLETE", "edge": edge, "seconds": summary["seconds"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
