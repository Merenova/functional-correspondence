#!/usr/bin/env python3
"""Section 5.1 set predictions: measure one cell's packets with bounded memory.

Same science as the earlier runner it replaces (same fixed selection, panels, items, fixed B=32
registered-order item batches, dose expansion, pushforward, support rules,
restoration, outcome fields and outcome schema).  Execution-only changes:

1. Phase-1 persistence.  Each packet's Base source profile q0 is written atomically to
   ``<output_root>/<cell>/source-profile-<i>.npz`` (self-identifying: schema, cell,
   packet index, batch size, capture chunk) and reused on restart, so a
   phase-2 failure never loses phase 1.  q0 round-trips exactly (float64 npz).
2. Explicit Base release.  Before SFT is loaded every Base-derived local is dropped,
   gc runs, the CUDA cache is emptied, and ``torch.cuda.memory_allocated`` must be
   below 1 GiB (asserted, not assumed).
3. Packet sharding.  ``--packets 0,1,2,3`` runs a subset of one cell's eight packets;
   every process writes only its own packet files, so shards on different GPUs are
   independent.
4. Restoration peak memory.  ``exact_weight_to_activation_restorations_batch`` is
   called once per restoration support (functional, oracle, random) instead of once
   with all three supports, and on fixed registered-order restoration item batches of
   16 (the source/target profile batches stay at B=32).  The primitive captures one
   residual-sized natural write per (layer, sublayer) per support and materializes
   full-vocabulary logits; a probe (Tulu SFT, 32 restoration items, max length 668)
   peaked at 84 GiB with three supports and 77-82 GiB with one support at B=32 and
   OOMed on a 95 GiB device.  Each call recomputes the same natural and weight-removed
   forwards with the deterministic backend; weight_effect must be bitwise equal
   across the per-support calls.  Restoration batch 16 changes restoration values only
   through floating-point order (padding length), which batch parity would otherwise
   have measured.
5. The capture chunk is an execution-only memory setting passed on the command line
   (the reported runs used 4; an earlier run ran out of memory on Tulu/instruction in the
   target profile with all layers captured at once).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.sec5_prediction import predict_set_distributions as v1  # noqa: E402

SOURCE_PROFILE_SCHEMA = "l1-tv-e4r-v4np-r1-source-profile/v1"
BATCH_SIZE = v1.E4R_BATCH_PARITY_V2_ITEM_BATCH_SIZE
RESTORATION_BATCH_SIZE = v1.E4R_BATCH_PARITY_V3_PROFILE_B16_ITEM_BATCH_SIZE
RELEASE_LIMIT_BYTES = 1 << 30


def _source_profile_path(output_root: Path, cell: str, index: int) -> Path:
    return output_root / cell.replace("/", "__") / f"source-profile-{index}.npz"


def _load_source_profile(path: Path, *, cell: str, index: int,
                         capture_chunk: int | None, expected_size: int | None = None):
    """Return the persisted q0, None when absent; refuse a mismatched artifact."""

    import numpy as np

    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as archive:
            if (
                str(archive["schema"].item()) != SOURCE_PROFILE_SCHEMA
                or str(archive["cell"].item()) != cell
                or int(archive["packet_index"].item()) != index
                or int(archive["batch_size"].item()) != BATCH_SIZE
                or int(archive["activation_capture_layer_chunk"].item()) != (-1 if capture_chunk is None else capture_chunk)
            ):
                raise ValueError
            q0 = np.asarray(archive["q0"])
            if q0.dtype != np.float64 or q0.ndim != 1 or (expected_size is not None and q0.size != expected_size):
                raise ValueError
            return q0
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise v1.E4RSuccessorRunnerError(f"E4R_R1_SOURCE_PROFILE_CONFLICT:{path.name}") from error


def execute_cells_r1(*, root: Path, selection_path: Path, cell: str, device: str, output_root: Path,
                     packets: tuple[int, ...], activation_capture_layer_chunk: int | None,
                     source_only: bool = False) -> None:
    import numpy as np
    import torch

    from functional_correspondence.atoms.native import enumerate_native_activation_atoms, enumerate_native_weight_slices
    from functional_correspondence.geometry.l1_tv.coarse16_partition import load_partition
    from functional_correspondence.set_interventions import (
        choose_e4r_random_support, e4r_support_prefix, e4r_top_energy_oracle,
    )
    from functional_correspondence.joint_effect_runtime import (
        exact_weight_to_activation_restorations_batch,
        weight_induced_activation_perturbation_energy_arrays_item_batch,
    )
    from functional_correspondence.model_effect_runtime import load_frozen_hf_endpoint

    torch_device = torch.device(device)
    rows = tuple(v1._load_packet_row(selection_path, cell, index) for index in range(8))
    if any(str(packet.get("state")) != "DEFINED" for _row, packet in rows):
        raise v1.E4RSuccessorRunnerError("E4R_CELL_BATCH_REQUIRES_EIGHT_DEFINED_PACKETS")
    selected = rows[0][0]
    edge_id, lens = str(selected["edge_id"]), str(selected["lens"])
    panels = json.loads((root / str(selected["source_packet_parent"]["path"])).read_text(encoding="utf-8"))["item_panels"]["panels"]
    source_ids = tuple(str(v) for v in panels["source"]["item_ids"])
    target_ids_items = tuple(str(v) for v in panels["target"]["item_ids"])
    restore_ids = tuple(str(v) for v in panels["restoration"]["item_ids"])
    if (len(source_ids), len(target_ids_items), len(restore_ids)) != (128, 64, 128):
        raise v1.E4RSuccessorRunnerError("INVALID_E4R_FROZEN_PANEL_PARENT")
    source_batches = v1._fixed_e4r_profile_item_id_batches(source_ids, BATCH_SIZE)
    target_batches = v1._fixed_e4r_profile_item_id_batches(target_ids_items, BATCH_SIZE)
    restore_batches = v1._fixed_e4r_profile_item_id_batches(restore_ids, RESTORATION_BATCH_SIZE)

    pending = []
    for index in packets:
        packet = rows[index][1]
        output = output_root / cell.replace("/", "__") / f"packet-{index}.npz"
        if output.exists():
            if v1._is_complete_packet_cache_hit(output, cell=cell, packet_index=index):
                print(f"[r1] {cell} packet {index} already complete; skipped", flush=True)
                continue
            raise v1.E4RSuccessorRunnerError("E4R_SUCCESSOR_PACKET_OUTPUT_CONFLICT")
        pending.append((index, packet, output))
    if not pending:
        return
    partition = load_partition(
        root / "results/method/weight_groups/partitions" / f"{edge_id}__{lens}" / "contiguous_k16.npz",
        expected_kind="contiguous", expected_reference_endpoint_id=None,
        expected_fine_atom_count=1_581_056 if "OLMO" in edge_id else 1_703_936,
    )
    _sf, source_act_mass = v1._activation_bank(root, edge_id, lens, "base")
    _tf, target_act_mass = v1._activation_bank(root, edge_id, lens, "sft")
    del _sf, _tf

    def profile(model, schema_family, items, batches, weights, doses, acts):
        total = np.zeros(len(acts), dtype=np.float64)
        for batch_ids in batches:
            for values in weight_induced_activation_perturbation_energy_arrays_item_batch(
                model, tuple(items[i] for i in batch_ids), schema_family=schema_family,
                weight_atoms=weights, weight_strengths=doses, activation_atoms=acts,
                activation_capture_layer_chunk=activation_capture_layer_chunk,
            ):
                total += np.asarray(values, dtype=np.float64)
        return total / sum(len(b) for b in batches)

    def release(tag: str) -> None:
        gc.collect()
        torch.cuda.synchronize(torch_device)
        torch.cuda.empty_cache()
        allocated = torch.cuda.memory_allocated(torch_device)
        print(f"[r1] {cell} release after {tag}: allocated={allocated / 2**30:.3f} GiB", flush=True)
        if allocated > RELEASE_LIMIT_BYTES:
            raise v1.E4RSuccessorRunnerError(f"E4R_R1_MODEL_NOT_RELEASED:{tag}:{allocated}")

    # ---- phase 1: Base source profiles, persisted per packet ----
    source_paths = {index: _source_profile_path(output_root, cell, index) for index, _p, _o in pending}
    missing = [(index, packet) for index, packet, _o in pending
               if _load_source_profile(source_paths[index], cell=cell, index=index,
                                       capture_chunk=activation_capture_layer_chunk,
                                       expected_size=len(source_act_mass)) is None]
    if missing:
        endpoint = load_frozen_hf_endpoint(root / "configs/experiment.yaml", f"{edge_id}:base", device=torch_device)
        try:
            weights = tuple(enumerate_native_weight_slices(endpoint.model))
            acts = tuple(enumerate_native_activation_atoms(endpoint.model))
            if len(acts) != len(source_act_mass):
                raise v1.E4RSuccessorRunnerError("E4R_SOURCE_ACTIVATION_AXIS_MISMATCH")
            items = v1._default_e4r_item_builder(root)(endpoint, source_ids, lens)
            for index, packet in missing:
                support, dose = v1._native_group_doses(packet["source_group_doses"], weights, partition.members)
                q0 = profile(endpoint.model, endpoint.schema_family, items, source_batches, support, dose, acts)
                v1._atomic_npz(
                    source_paths[index], schema=np.asarray(SOURCE_PROFILE_SCHEMA), cell=np.asarray(cell),
                    packet_index=np.asarray(index), batch_size=np.asarray(BATCH_SIZE),
                    activation_capture_layer_chunk=np.asarray(-1 if activation_capture_layer_chunk is None else activation_capture_layer_chunk),
                    source_item_batches=np.asarray([list(b) for b in source_batches]), q0=q0,
                )
                print(f"[r1] {cell} source packet {index} done and persisted", flush=True)
                del support, dose, q0
        finally:
            endpoint = weights = acts = items = None  # noqa: F841 - drop every Base-derived reference
            del endpoint, weights, acts, items
            release("base")
    if source_only:
        return

    # ---- phase 2: SFT target profile, pushforward, restoration ----
    with np.load(root / str(selected["selected_activation"]["payload_path"]), allow_pickle=False) as archive:
        act_rows = np.asarray(archive["rows"], dtype=np.int64)
        act_columns = np.asarray(archive["columns"], dtype=np.int64)
        act_values = np.asarray(archive["values"], dtype=np.float64)
    if torch.cuda.memory_allocated(torch_device) > RELEASE_LIMIT_BYTES:
        raise v1.E4RSuccessorRunnerError("E4R_R1_DEVICE_NOT_CLEAN_BEFORE_SFT")
    endpoint = load_frozen_hf_endpoint(root / "configs/experiment.yaml", f"{edge_id}:sft", device=torch_device)
    try:
        weights = tuple(enumerate_native_weight_slices(endpoint.model))
        acts = tuple(enumerate_native_activation_atoms(endpoint.model))
        if len(acts) != len(target_act_mass):
            raise v1.E4RSuccessorRunnerError("E4R_TARGET_ACTIVATION_AXIS_MISMATCH")
        target_ids = tuple(str(atom.atom_id) for atom in acts)
        atoms_by_id = {str(atom.atom_id): atom for atom in acts}
        target_items = v1._default_e4r_item_builder(root)(endpoint, target_ids_items, lens)
        restore_items = v1._default_e4r_item_builder(root)(endpoint, restore_ids, lens)
        for index, packet, output in pending:
            q0 = _load_source_profile(source_paths[index], cell=cell, index=index,
                                      capture_chunk=activation_capture_layer_chunk, expected_size=len(source_act_mass))
            if q0 is None:
                raise v1.E4RSuccessorRunnerError("E4R_R1_SOURCE_PROFILE_MISSING")
            support, dose = v1._native_group_doses(packet["target_group_doses"], weights, partition.members)
            qpr = profile(endpoint.model, endpoint.schema_family, target_items, target_batches, support, dose, acts)
            print(f"[r1] {cell} target packet {index} profiled", flush=True)
            qrp, unmatched = v1._packet_pushforward(q0, act_rows, act_columns, act_values, source_act_mass, len(acts))
            functional = e4r_support_prefix(target_ids, qrp)
            if functional.state != "DEFINED":
                raise v1.E4RSuccessorRunnerError(f"PACKET_TYPED_UNAVAILABLE:{functional.state}")
            random = choose_e4r_random_support(
                target_atom_ids=target_ids, functional_atom_ids=functional.atom_ids,
                target_activation_mass=np.asarray(target_act_mass, dtype=np.float64), edge_id=edge_id,
                lens=lens, packet_id=f"packet-{index}",
            )
            supports = {
                "functional": functional.atom_ids,
                "oracle": e4r_top_energy_oracle(target_ids, qpr, cardinality=len(functional.atom_ids)),
            }
            if random.state == "DEFINED":
                supports["random"] = random.atom_ids
            restoration = {name: tuple(atoms_by_id[a] for a in s) for name, s in supports.items()}
            weight_effect = np.empty(len(restore_ids), dtype=np.float32)
            residuals = {name: np.empty(len(restore_ids), dtype=np.float32) for name in restoration}
            for start, batch_ids in zip(range(0, len(restore_ids), RESTORATION_BATCH_SIZE), restore_batches, strict=True):
                batch_items = tuple(restore_items[i] for i in batch_ids)
                first = True
                for name, atoms in restoration.items():
                    restored = exact_weight_to_activation_restorations_batch(
                        endpoint.model, batch_items, schema_family=endpoint.schema_family,
                        weight_atoms=support, activation_supports={name: atoms}, weight_strengths=dose,
                    )
                    for offset in range(len(batch_ids)):
                        effect = restored[name][offset]
                        value = float(effect.weight_effect.cpu())
                        if first:
                            weight_effect[start + offset] = value
                        elif weight_effect[start + offset] != np.float32(value):
                            raise v1.E4RSuccessorRunnerError("E4R_R1_WEIGHT_EFFECT_NOT_DETERMINISTIC_ACROSS_SUPPORT_CALLS")
                        residuals[name][start + offset] = float(effect.restored_effect.cpu())
                    first = False
                    del restored
            v1._atomic_npz(
                output, schema=np.asarray(v1.OUTCOME_SCHEMA),
                cell=np.asarray(cell), packet_index=np.asarray(index), q0=q0, qrp=qrp, qpr=qpr,
                unmatched_rp_energy=np.asarray(unmatched), functional_support=np.asarray(functional.atom_ids),
                functional_covered_fraction=np.asarray(functional.covered_fraction),
                random_support=np.asarray(random.atom_ids), random_state=np.asarray(random.state),
                oracle_support=np.asarray(supports["oracle"]), restore_item_ids=np.asarray(restore_ids),
                weight_effect=weight_effect, **{f"residual_{n}": v for n, v in residuals.items()},
            )
            print(f"[r1] {cell} packet {index} written", flush=True)
    finally:
        endpoint = None
        del endpoint
        gc.collect()
        torch.cuda.empty_cache()


def _parse_packets(text: str | None) -> tuple[int, ...]:
    if text is None:
        return tuple(range(8))
    values = tuple(int(v) for v in text.split(",") if v.strip())
    if not values or len(set(values)) != len(values) or any(not 0 <= v < 8 for v in values):
        raise v1.E4RSuccessorRunnerError("INVALID_E4R_R1_PACKET_SHARD")
    return tuple(sorted(values))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cell", choices=v1.E4R_EXECUTION_CELLS, required=True)
    parser.add_argument("--packets", default=None, help="comma-separated packet indices of this shard (default: all eight)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--activation-capture-layer-chunk", type=int, default=None)
    parser.add_argument("--source-only", action="store_true", help="stop after persisting phase-1 source profiles")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    try:
        root = args.root.resolve()
        packets = _parse_packets(args.packets)
        selection = args.selection if args.selection.is_absolute() else root / args.selection
        report = v1.preflight_cell(selection, args.cell)
        if report["state"] != "READY_FOR_ROOT_REVIEW":
            raise v1.E4RSuccessorRunnerError(str(report["state"]))
        output_root = args.output_root if args.output_root.is_absolute() else root / args.output_root
        output_root.resolve().relative_to((root / "results").resolve())
        if args.execute:
            execute_cells_r1(root=root, selection_path=selection, cell=args.cell, device=args.device,
                             output_root=output_root, packets=packets,
                             activation_capture_layer_chunk=args.activation_capture_layer_chunk,
                             source_only=args.source_only)
            report["outcome_opened"] = not args.source_only
        report["packets"] = list(packets)
        print(json.dumps(report, sort_keys=True))
    except v1.E4RSuccessorRunnerError as error:
        print(f"E4R_SUCCESSOR_RUNNER_BLOCKED:{error}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
