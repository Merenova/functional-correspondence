#!/usr/bin/env python3
"""Materialize the rollback selections ranked by raw change.

Four instruction-lens cells (OLMo, Tulu) x (WeightDiff coarse16, ActDiff native).
Inputs: accepted section 2 kappa-path couplings (9 rungs per cell), their target masses,
and the native prepass (measure_raw_change.py).  Never reads a held-out item or outcome, and never
consumes selections, controls, or outcomes of the earlier target-set designs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from functional_correspondence.geometry.l1_tv.coarse16_certified_runner import (  # noqa: E402
    coarse16_signed_factors_and_mass,
)
from functional_correspondence.correspondence.pinned_coupling import certificate_path  # noqa: E402
from functional_correspondence.rollback_selection import (  # noqa: E402
    BUDGET_FRACTIONS,
    E6_SEED,
    REPRESENTATIVE_STABILITY_UNAVAILABLE,
    UNDEFINED_ZERO_DIFF_SCORE_DENOMINATOR,
    UNDEFINED_ZERO_TARGET_MASS,
    budget_count,
    composition,
    composition_matched_random,
    descending_order,
    functional_scores,
    identity_diagonal,
    native_scores,
    overlap,
    select_top_k,
    weight_union_parameter_count,
)

OUT = ROOT / "results/sec6_rollback/raw_change"
REQUIRED_DTYPE: str | None = None
KAPPAS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
CELLS = {
    "OLMo_instruction_weight": ("E4_OLMO_7B_BASE_TO_SFT", "weight"),
    "Tulu_instruction_weight": ("E4_TULU_8B_BASE_TO_SFT", "weight"),
    "OLMo_instruction_activation": ("E4_OLMO_7B_BASE_TO_SFT", "activation"),
    "Tulu_instruction_activation": ("E4_TULU_8B_BASE_TO_SFT", "activation"),
}
COUPLING_PATHS = ROOT / "results/method/coupling_paths.json"


class SelectionError(RuntimeError):
    pass


def rel(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve()))


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def _certified_gap(payload: Path, tag: str, kappa: float) -> object:
    record = json.loads(certificate_path(payload).read_text())
    certificate = record["certificate"]
    if certificate["status"] != "ACCEPTED" or certificate["accepted"] is not True:
        raise SelectionError(f"COUPLING_NOT_CERTIFIED:{tag}:{kappa}")
    return certificate.get("global_LP_gap")


def _listed_coupling(edge: str, level: str, tag: str, kappa: float) -> Path:
    """The coupling that results/method/coupling_paths.json lists for a rung without a certified one."""
    cell = f"{edge}__instruction" if level == "weight" else tag
    if not COUPLING_PATHS.is_file():
        raise SelectionError(f"MISSING_INPUT_ARTIFACT:{rel(COUPLING_PATHS)}")
    rows = [
        r for r in json.loads(COUPLING_PATHS.read_text())["rungs"]
        if r["level"] == level and r["cell"] == cell and abs(float(r["kappa"]) - kappa) < 1e-9
    ]
    if len(rows) != 1 or rows[0]["coupling"] is None:
        raise SelectionError(f"MISSING_INPUT_ARTIFACT:{cell}:kappa-{kappa:.1f}")
    return ROOT / rows[0]["coupling"]


def _rungs(tag: str, edge: str, level: str):
    """The 9 rungs of one cell: the certified coupling where the rung certified, otherwise the coupling
    listed in results/method/coupling_paths.json (in the paper's runs, the kept coupling of the activation
    rungs above 0.7 for OLMo and above 0.6 for Tulu)."""
    rungs = []
    for kappa in KAPPAS:
        if level == "weight":
            directory = (
                ROOT
                / f"results/method/couplings_weight/{edge}__instruction/contiguous_k16/weight/kappa-{kappa:.1f}"
            )
        else:
            directory = ROOT / f"results/method/couplings_activation/{tag}/kappa-{kappa:.1f}"
        payload = directory / "pinned_coupling.npz"
        if payload.is_file():
            certification = "THRESHOLD_CERTIFIED"
            gap = _certified_gap(payload, tag, kappa)
        else:
            payload = _listed_coupling(edge, level, tag, kappa)
            certification = "KEPT_PRIMAL_NOT_THRESHOLD_CERTIFIED"
            gap = None
        if not payload.is_file():
            raise SelectionError(f"MISSING_INPUT_ARTIFACT:{rel(payload)}")
        rungs.append(
            {
                "kappa": kappa,
                "payload": payload,
                "payload_path": rel(payload),
                "certification": certification,
                "LP_gap": gap,
            }
        )
    return rungs


def _load_coupling(path: Path, count: int):
    with np.load(path, allow_pickle=False) as archive:
        shape = tuple(int(v) for v in archive["shape"].tolist())
        if shape != (count, count):
            raise SelectionError("INVALID_COUPLING_SHAPE")
        return (
            np.asarray(archive["rows"], dtype=np.int64),
            np.asarray(archive["columns"], dtype=np.int64),
            np.asarray(archive["values"], dtype=np.float64),
        )


def materialize_cell(tag: str) -> dict[str, object]:
    edge, level = CELLS[tag]
    cell_id = f"{edge}/instruction/{level}"
    prepass_dir = OUT / "prepass" / edge
    prepass_summary_path = prepass_dir / "prepass_summary.json"
    if not prepass_summary_path.is_file():
        raise SelectionError(f"MISSING_INPUT_ARTIFACT:{rel(prepass_summary_path)}")
    prepass = json.loads(prepass_summary_path.read_text())
    if REQUIRED_DTYPE is not None and prepass.get("model_dtype") != f"torch.{REQUIRED_DTYPE}":
        raise SelectionError(f"INVALID_REGISTERED_DTYPE:{prepass.get('model_dtype')}")
    parents: dict[str, object] = {"prepass_summary": {"path": rel(prepass_summary_path)}}
    if level == "weight":
        stats_path = prepass_dir / "weight_group_stats.npz"
        stats = np.load(stats_path, allow_pickle=False)
        count = int(stats["members"].shape[0])
        bank = ROOT / f"results/method/weight_groups/effect_banks/{edge}__instruction/sft/weight_effects_atom_by_item_coarse16_contiguous_f32.npy"
        rungs = _rungs(tag, edge, level)
        values = np.load(bank, mmap_mode="r", allow_pickle=False)
        if values.shape[0] != count:
            raise SelectionError("INVALID_COARSE16_BANK_GROUP_COUNT")
        _factors, target_mass = coarse16_signed_factors_and_mass(
            np.asarray(values.T, dtype=np.float64)
        )
        del _factors
        target_mass = np.asarray(target_mass, dtype=np.float64)
        atom_ids = [f"coarse16/contiguous/g{i:06d}" for i in range(count)]
        atom_classes = [str(v) for v in stats["group_class"].tolist()]
        layers = np.asarray(stats["group_layer"], dtype=np.int64)
        orientations = [str(v) for v in stats["group_axis"].tolist()]
        diff_e, base_e, sft_e = stats["difference_energy"], stats["base_energy"], stats["sft_energy"]
        parents["coarse16_sft_bank"] = {"path": rel(bank)}
        parents["weight_group_stats"] = {"path": rel(stats_path)}
        partition = ROOT / f"results/method/weight_groups/partitions/{edge}__instruction/contiguous_k16.npz"
        parents["partition"] = {"path": rel(partition)}
        names = [str(v) for v in stats["parameter_names"].tolist()]
        shapes = {name: tuple(int(x) for x in shape) for name, shape in zip(names, stats["parameter_shapes"])}
        group_param = np.asarray(stats["group_parameter_index"], dtype=np.int64)
        coords = np.asarray(stats["group_coordinates"], dtype=np.int64)
    else:
        energy_path = prepass_dir / "activation_energy.npz"
        mass_path = prepass_dir / "activation_target_mass.npy"
        energy = np.load(energy_path, allow_pickle=False)
        target_mass = np.asarray(np.load(mass_path), dtype=np.float64)
        atom_ids = [str(v) for v in energy["atom_ids"].tolist()]
        count = len(atom_ids)
        atom_classes = [str(v) for v in energy["atom_class"].tolist()]
        layers = np.asarray(energy["atom_layer"], dtype=np.int64)
        orientations = ["residual_write"] * count
        diff_e, base_e, sft_e = energy["difference_energy"], energy["base_energy"], energy["sft_energy"]
        rungs = _rungs(tag, edge, level)
        parents["activation_energy"] = {"path": rel(energy_path)}
        parents["activation_target_mass"] = {"path": rel(mass_path)}
    identity_flow = np.zeros((count, len(KAPPAS)), dtype=np.float64)
    transported = []
    for column, rung in enumerate(rungs):
        rows, cols, vals = _load_coupling(rung["payload"], count)
        identity_flow[:, column] = identity_diagonal(rows, cols, vals, count)
        incoming = np.bincount(cols, weights=vals, minlength=count)
        if np.any(incoming > target_mass + 1e-9):
            raise SelectionError(f"COUPLING_CAPACITY_VIOLATION:{tag}:{rung['kappa']}")
        transported.append(float(vals.sum()))
    functional = functional_scores(target_mass, identity_flow)
    native = native_scores(diff_e, base_e, sft_e, target_mass)
    ids = atom_ids
    orders = {
        "functional": (descending_order(functional.c_func, np.ones(count, dtype=bool), ids), functional.c_func),
        "native": (descending_order(native.consequential, native.defined, ids), native.consequential),
    }
    fractional_orders = {
        "functional_fractional": descending_order(functional.d_func, functional.fraction_defined, ids),
        "native_fractional": descending_order(native.fractional, native.defined, ids),
    }
    budgets: dict[str, object] = {}
    arrays: dict[str, np.ndarray] = {}
    for fraction in BUDGET_FRACTIONS:
        k = budget_count(fraction, count)
        entry: dict[str, object] = {"fraction": fraction, "k": k, "inventory_count": count, "arms": {}}
        selected: dict[str, np.ndarray | None] = {}
        for arm, (order, score) in orders.items():
            chosen = select_top_k(order, score, k)
            selected[arm] = chosen.indices
            arrays[f"{fraction}/{arm}/indices"] = chosen.indices
            arrays[f"{fraction}/{arm}/margins"] = chosen.margins
            boundary = dict(chosen.boundary)
            for key in ("last_selected_index", "first_excluded_index"):
                if boundary[key] is not None:
                    boundary[key.replace("index", "atom_id")] = ids[int(boundary[key])]
            arm_entry: dict[str, object] = {
                "state": "SELECTED",
                "score": "c_func" if arm == "functional" else ("c_W" if level == "weight" else "c_A"),
                "boundary": boundary,
                "score_sum": float(np.sum(score[chosen.indices])),
                "target_mass_sum": float(np.sum(target_mass[chosen.indices])),
                "composition": composition(chosen.indices, atom_classes, layers, orientations),
            }
            entry["arms"][arm] = arm_entry  # type: ignore[index]
        random = composition_matched_random(
            functional_indices=selected["functional"], atom_classes=atom_classes, atom_ids=ids,
            cell=cell_id, budget=fraction,
        )
        random_entry: dict[str, object] = {
            "state": "SELECTED" if random.state == "MATCHED" else random.state,
            "control_matching": random.state,
            "seed": E6_SEED,
            "namespace": random.namespace,
            "matched_on": "native_atom_class_histogram_of_functional_arm",
            "required_class_counts": random.required_class_counts,
            "realized_class_counts": random.realized_class_counts,
        }
        if random.indices is not None:
            selected["random"] = random.indices
            arrays[f"{fraction}/random/indices"] = random.indices
            random_entry["composition"] = composition(random.indices, atom_classes, layers, orientations)
            random_entry["target_mass_sum"] = float(np.sum(target_mass[random.indices]))
            random_entry["score_sum_c_func"] = float(np.sum(functional.c_func[random.indices]))
            random_entry["class_composition_verified_equal_to_functional"] = (
                random_entry["composition"]["class"] == entry["arms"]["functional"]["composition"]["class"]  # type: ignore[index]
            )
        else:
            selected["random"] = None
        entry["arms"]["random"] = random_entry  # type: ignore[index]
        overlaps = {}
        for a, b in (("functional", "native"), ("functional", "random"), ("native", "random")):
            if selected.get(a) is not None and selected.get(b) is not None:
                overlaps[f"{a}__{b}"] = overlap(selected[a], selected[b])  # type: ignore[arg-type]
        entry["overlap"] = overlaps
        # Fractional diagnostic selections (not executed).
        for name, order in fractional_orders.items():
            chosen_indices = order[:k] if order.size >= k else order
            arrays[f"{fraction}/{name}/indices"] = chosen_indices
        entry["fractional_diagnostic_overlap"] = {
            "functional_fractional__functional": overlap(arrays[f"{fraction}/functional_fractional/indices"], selected["functional"]),  # type: ignore[arg-type]
            "native_fractional__native": overlap(arrays[f"{fraction}/native_fractional/indices"], selected["native"]),  # type: ignore[arg-type]
        }
        if level == "weight":
            for arm, indices in selected.items():
                if indices is None:
                    continue
                groups = [
                    {"parameter_name": names[int(group_param[i])], "axis": orientations[i], "coordinates": coords[i].tolist()}
                    for i in indices
                ]
                counts = weight_union_parameter_count(groups, shapes)
                entry["arms"][arm]["weightdiff_union_parameters"] = {  # type: ignore[index]
                    key: value for key, value in counts.items() if key != "per_matrix_union_count"
                }
        entry["representative_stability"] = REPRESENTATIVE_STABILITY_UNAVAILABLE
        budgets[fraction] = entry
    cell_dir = OUT / "selection" / tag
    cell_dir.mkdir(parents=True, exist_ok=True)
    scores_path = cell_dir / "scores.npz"
    np.savez(
        scores_path,
        atom_ids=np.array(ids),
        atom_class=np.array(atom_classes),
        atom_layer=layers,
        atom_orientation=np.array(orientations),
        target_mass=target_mass,
        kappas=np.array(KAPPAS),
        identity_flow=identity_flow,
        identity_fraction=functional.identity_fraction,
        identity_fraction_defined=functional.fraction_defined,
        identity_fraction_range=functional.fraction_range,
        identity_fraction_variance=functional.fraction_variance,
        d_func=functional.d_func,
        c_func=functional.c_func,
        native_defined=native.defined,
        native_fractional=native.fractional,
        native_consequential=native.consequential,
        native_difference_energy=np.asarray(diff_e, dtype=np.float64),
        native_base_energy=np.asarray(base_e, dtype=np.float64),
        native_sft_energy=np.asarray(sft_e, dtype=np.float64),
        functional_order=orders["functional"][0],
        native_order=orders["native"][0],
    )
    selection_path = cell_dir / "selections.npz"
    np.savez(selection_path, **{key.replace("/", "__"): value for key, value in arrays.items()})
    extra = {}
    if level == "weight":
        extra["weight_parameter_shapes"] = {name: list(shape) for name, shape in shapes.items()}
    cell_doc = {
        "cell_id": cell_id,
        "tag": tag,
        "level": level,
        "lens": "instruction",
        "atom_inventory": "coarse16/contiguous_k16 groups" if level == "weight" else "native MLP channels + attention heads",
        "inventory_count_N": count,
        "identity_map": "same canonical atom index/ID in Base and SFT inventories",
        "accepted_kappa_path": [
            {key: value for key, value in rung.items() if key != "payload"} for rung in rungs
        ],
        "accepted_kappa_path_count": len(rungs),
        "transported_mass_by_kappa": transported,
        "typed_states": {
            "d_func_undefined_zero_target_mass": {
                "state": UNDEFINED_ZERO_TARGET_MASS,
                "count": int(np.count_nonzero(~functional.fraction_defined)),
            },
            "native_undefined_zero_denominator": {
                "state": UNDEFINED_ZERO_DIFF_SCORE_DENOMINATOR,
                "count": int(np.count_nonzero(~native.defined)),
            },
        },
        "native_score_definition": (
            "D^W over the union of each coarse group's 16 native slices, float64 from endpoint weights"
            if level == "weight"
            else "D^A over the 768 registered E4 discovery items, per-item mean over valid tokens"
        ),
        "representative_stability": REPRESENTATIVE_STABILITY_UNAVAILABLE,
        "budgets": budgets,
        "parents": parents,
        "artifacts": {
            "scores": {"path": rel(scores_path)},
            "selections": {"path": rel(selection_path)},
        },
        **extra,
    }
    write_json(cell_dir / "selection.json", cell_doc)
    return cell_doc


def main() -> int:
    global OUT, REQUIRED_DTYPE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", nargs="*", default=list(CELLS))
    parser.add_argument("--out-root", type=Path, default=OUT)
    parser.add_argument("--require-dtype", choices=("float32",))
    args = parser.parse_args()
    OUT = args.out_root.resolve()
    REQUIRED_DTYPE = args.require_dtype
    results = {}
    for tag in args.cells:
        try:
            doc = materialize_cell(tag)
            results[tag] = {"state": "SELECTION_MATERIALIZED", "path": rel(OUT / "selection" / tag / "selection.json"),
                            "k_b": {f: doc["budgets"][f]["k"] for f in BUDGET_FRACTIONS}}  # type: ignore[index]
        except SelectionError as error:
            results[tag] = {"state": str(error).split(":", 1)[0], "detail": str(error)}
        print(json.dumps({tag: results[tag]}, sort_keys=True), flush=True)
    return 0 if all(r["state"] == "SELECTION_MATERIALIZED" for r in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
