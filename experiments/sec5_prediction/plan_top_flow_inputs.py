#!/usr/bin/env python3
"""Inputs of the section 5.1 top-flow sets: the common reporting rung of each setting and its set plan. CPU.

For each of the four settings (OLMo/Tulu x General/Instruction):
- rung: among the kappas where both the weight-group and the activation coupling are certified
  (results/method/coupling_paths.json), the one minimizing max(|T_weight - 0.5|, |T_activation - 0.5|),
  ties to the smaller kappa;
- source packet plan: eight farthest-first packets of Base weight groups (defined role, positive mass):
  the first centre is the group with the smallest TV distance to the arithmetic mean sign-split role,
  each further centre maximizes the minimum TV distance to the centres so far, every group joins its
  nearest centre, and each packet is the mass-ordered prefix of its sector that reaches 10% of the
  smallest sector mass (all ties by group-id bytes);
- the weight-group doses of each packet in the selected rung's coupling.
select_top_flow_sets.py reads the rung, the selected couplings and the item panels of the plans; it draws
its own packets from the row flow.

Writes results/sec5_prediction/top_flow_sets_inputs/{selected_packet_plan.json, source_packet_plans/<Lineage>__<lens>.json}.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from functional_correspondence.geometry.l1_tv.amount_role_cost import adjacent_tree_sum  # noqa: E402
from functional_correspondence.geometry.l1_tv.coarse16_certified_runner import (  # noqa: E402
    coarse16_signed_factors_and_mass,
)
from functional_correspondence.set_interventions import e4r_packet_weight_doses  # noqa: E402

OUTPUT_ROOT = Path("results/sec5_prediction/top_flow_sets_inputs")
COUPLING_PATHS = Path("results/method/coupling_paths.json")
PANELS = Path("inputs/set_item_panels.json")
CELLS = {
    "OLMo/general": ("E4_OLMO_7B_BASE_TO_SFT", "general", "OLMo"),
    "OLMo/instruction": ("E4_OLMO_7B_BASE_TO_SFT", "instruction", "OLMo"),
    "Tulu/general": ("E4_TULU_8B_BASE_TO_SFT", "general", "Tulu"),
    "Tulu/instruction": ("E4_TULU_8B_BASE_TO_SFT", "instruction", "Tulu"),
}
PACKET_COUNT = 8
SECTOR_FRACTION = 0.10


def _ids(count: int) -> tuple[str, ...]:
    return tuple(f"coarse16/contiguous/g{index:06d}" for index in range(count))


def _bank(root: Path, edge_id: str, lens: str, endpoint: str) -> tuple[Path, np.ndarray, object, np.ndarray]:
    path = root / "results/method/weight_groups/effect_banks" / f"{edge_id}__{lens}" / endpoint / "weight_effects_atom_by_item_coarse16_contiguous_f32.npy"
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    factors, mass = coarse16_signed_factors_and_mass(values.T)
    return path, values, factors, mass


def certified_rungs(root: Path, level: str, cell: str) -> list[dict[str, object]]:
    """The certified rungs of one setting: kappa, T, coupling, readout and certificate."""
    rows = []
    for row in json.loads((root / COUPLING_PATHS).read_text())["rungs"]:
        if row["level"] != level or row["cell"] != cell or not row["certified"]:
            continue
        certificate = json.loads((root / row["certificate"]).read_text())["certificate"]
        if certificate.get("accepted") is not True or certificate.get("status") != "ACCEPTED" or certificate.get("exact_primal_feasible", True) is not True:
            continue
        rows.append({"kappa": float(row["kappa"]), "transported_mass": float(row["transported_mass_T"]),
                     "payload_path": row["coupling"], "readout_path": row["readout"], "certificate": certificate})
    return sorted(rows, key=lambda r: r["kappa"])


def common_rung(weight: Sequence[dict], activation: Sequence[dict]) -> tuple[float, float, tuple[float, ...]]:
    """Minimax rung over the kappas certified at both levels: (kappa, criterion, candidates)."""
    w = {r["kappa"]: r for r in weight}
    a = {r["kappa"]: r for r in activation}
    common = tuple(sorted(set(w) & set(a)))
    if not common:
        raise RuntimeError("NO_COMMON_CERTIFIED_WEIGHT_ACTIVATION_RUNG")
    criterion, kappa = min(
        (max(abs(float(w[k]["transported_mass"]) - 0.5), abs(float(a[k]["transported_mass"]) - 0.5)), k) for k in common
    )
    return kappa, criterion, common


def _canonical_min(indices: np.ndarray, id_bytes: Sequence[bytes]) -> int:
    return int(min((int(index) for index in indices), key=lambda index: id_bytes[index]))


def _signsplit_mean(profiles: np.ndarray, eligible: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Arithmetic mean of the positive / negative role parts, summed as an adjacent binary tree over units."""
    carries: list[tuple[np.ndarray, np.ndarray] | None] = []
    for index in eligible:
        row = np.asarray(profiles[int(index)], dtype=np.float64)
        carry = (np.maximum(row, 0.0), np.maximum(-row, 0.0))
        level = 0
        while level < len(carries) and carries[level] is not None:
            prior = carries[level]
            carry = (prior[0] + carry[0], prior[1] + carry[1])
            carries[level] = None
            level += 1
        if level == len(carries):
            carries.append(carry)
        else:
            carries[level] = carry
    positive = np.zeros(profiles.shape[1], dtype=np.float64)
    negative = np.zeros(profiles.shape[1], dtype=np.float64)
    for carry in reversed(carries):
        if carry is not None:
            positive = positive + carry[0]
            negative = negative + carry[1]
    return positive / float(eligible.size), negative / float(eligible.size)


def _tv(profiles: np.ndarray, eligible: np.ndarray, delta, block: int = 4096) -> np.ndarray:
    result = np.empty(eligible.size, dtype=np.float64)
    for start in range(0, eligible.size, block):
        values = np.asarray(profiles[eligible[start:start + block]], dtype=np.float64)
        result[start:start + block] = 0.5 * adjacent_tree_sum(delta(values), axis=1)
    return result


def farthest_first_packets(atom_ids: Sequence[str], mass: np.ndarray, factors) -> list[dict[str, object]]:
    ids = tuple(atom_ids)
    id_bytes = tuple(value.encode() for value in ids)
    profiles = factors.profiles
    eligible = np.flatnonzero(factors.defined & (mass > 0.0)).astype(np.int64)
    local_bytes = tuple(id_bytes[int(index)] for index in eligible)
    mean_positive, mean_negative = _signsplit_mean(profiles, eligible)
    to_mean = _tv(profiles, eligible, lambda v: np.concatenate(
        (np.abs(np.maximum(v, 0.0) - mean_positive), np.abs(np.maximum(-v, 0.0) - mean_negative)), axis=1))
    centers = [_canonical_min(np.flatnonzero(to_mean == to_mean.min()), local_bytes)]

    def to_center(local: int) -> np.ndarray:
        profile = profiles[eligible[local]]
        return _tv(profiles, eligible, lambda v: np.abs(v - profile))

    minimum = to_center(centers[0])
    distances = [minimum]
    chosen = np.zeros(eligible.size, dtype=bool)
    chosen[centers[0]] = True
    while len(centers) < PACKET_COUNT:
        maximum = minimum[~chosen].max()
        nxt = _canonical_min(np.flatnonzero((minimum == maximum) & ~chosen), local_bytes)
        centers.append(nxt)
        chosen[nxt] = True
        distance = to_center(nxt)
        distances.append(distance)
        minimum = np.minimum(minimum, distance)
    center_bytes = [local_bytes[c] for c in centers]
    assignment = np.full(eligible.size, -1, dtype=np.int64)
    best = np.full(eligible.size, np.inf, dtype=np.float64)
    for center, distance in enumerate(distances):
        replace = distance < best
        for index in np.flatnonzero(distance == best):
            replace[index] = assignment[index] < 0 or center_bytes[center] < center_bytes[int(assignment[index])]
        best[replace] = distance[replace]
        assignment[replace] = center
    members = [eligible[assignment == center] for center in range(PACKET_COUNT)]
    if any(member.size == 0 for member in members):
        raise RuntimeError("EMPTY_FARTHEST_FIRST_SECTOR")
    sector_mass = [float(adjacent_tree_sum(mass[m])) for m in members]
    budget = SECTOR_FRACTION * min(sector_mass)
    packets = []
    for center, member in enumerate(members):
        taken, amount = [], 0.0
        for index in sorted((int(i) for i in member), key=lambda i: (-float(mass[i]), id_bytes[i])):
            taken.append(index)
            amount += float(mass[index])
            if amount >= budget:
                break
        packets.append({"packet_index": center, "center_atom_id": ids[int(eligible[centers[center]])],
                        "sector_size": int(member.size), "sector_mass": sector_mass[center],
                        "source_atom_ids": [ids[i] for i in taken],
                        "source_mass": float(adjacent_tree_sum(mass[np.asarray(taken, dtype=np.int64)]))})
    return packets


def item_panels(root: Path, cell: str, edge_id: str, lens: str) -> dict[str, object]:
    records = json.loads((root / PANELS).read_text())["records"]
    panels = {str(r["role"]): {"item_ids": list(r["item_ids"])} for r in records
              if r["cell"] == cell and r["edge_id"] == edge_id and r["lens"] == lens}
    if set(panels) != {"source", "target", "restoration"}:
        raise RuntimeError(f"INVALID_ITEM_PANELS:{cell}")
    return {"cell": cell, "panels": panels}


def _write(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
    os.replace(temporary, path)


def build(root: Path) -> dict[str, object]:
    cells: dict[str, object] = {}
    for cell, (edge_id, lens, model) in CELLS.items():
        weight = certified_rungs(root, "weight", f"{edge_id}__{lens}")
        activation = certified_rungs(root, "activation", f"{model}_{lens}_activation")
        kappa, criterion, candidates = common_rung(weight, activation)
        selected_weight = next(r for r in weight if r["kappa"] == kappa)
        selected_activation = next(r for r in activation if r["kappa"] == kappa)
        source_path, source_bank, source_factors, source_mass = _bank(root, edge_id, lens, "base")
        _target_path, target_bank, _target_factors, target_mass = _bank(root, edge_id, lens, "sft")
        packets = farthest_first_packets(_ids(source_bank.shape[0]), source_mass, source_factors)
        plan_path = OUTPUT_ROOT / "source_packet_plans" / f"{cell.replace('/', '__')}.json"
        _write(root / plan_path, {
            "schema": "l1-tv-e4r-coarse16-support-plan/v2", "state": "FROZEN_PRE_OUTCOME_SOURCE_PACKET_SELECTION",
            "edge_id": edge_id, "lens": lens, "partition_arm_id": "contiguous_k16", "selected_kappa": kappa,
            "item_panels": item_panels(root, cell, edge_id, lens),
            "source_bank": {"path": str(source_path.relative_to(root))},
            "packets": {"state": "RECOMPUTED_FROM_COARSE_BASE_BANK", "selector_id": "e4r-l1-tv-farthest-first-tv/v1",
                        "entries": packets},
        })
        with np.load(root / selected_weight["payload_path"], allow_pickle=False) as archive:
            rows = np.asarray(archive["rows"], dtype=np.int64)
            columns = np.asarray(archive["columns"], dtype=np.int64)
            values = np.asarray(archive["values"], dtype=np.float64)
        doses = []
        for packet in packets:
            dose = e4r_packet_weight_doses(
                source_atom_ids=_ids(source_bank.shape[0]), target_atom_ids=_ids(target_bank.shape[0]),
                source_mass=source_mass, target_mass=target_mass, rows=rows, columns=columns, values=values,
                packet_source_atom_ids=tuple(packet["source_atom_ids"]))
            doses.append({"packet_index": packet["packet_index"], "source_packet_atom_ids": packet["source_atom_ids"],
                          "state": dose.state, "transported_mass": dose.transported_mass,
                          "source_group_doses": dose.source_doses, "target_group_doses": dose.target_doses})
        cells[cell] = {"state": "FROZEN_PRE_OUTCOME", "edge_id": edge_id, "lens": lens, "partition_arm": "contiguous_k16",
                       "selected_kappa": kappa, "criterion": criterion, "candidate_kappas": list(candidates),
                       "weight_rungs": weight, "activation_rungs": activation,
                       "selected_weight": selected_weight, "selected_activation": selected_activation,
                       "source_packet_parent": {"path": str(plan_path)}, "packets": doses}
        print(json.dumps({"cell": cell, "selected_kappa": kappa, "candidates": list(candidates)}), flush=True)
    return {"schema": "l1-tv-e4r-packet-realization-restoration-selection/v2",
            "state": "FROZEN_PRE_OUTCOME_ROOT_READINESS_REVIEW_REQUIRED", "cells": cells}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="folder holding results/ and inputs/ (default: this repository)")
    args = parser.parse_args()
    root = args.root.resolve()
    _write(root / OUTPUT_ROOT / "selected_packet_plan.json", build(root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
