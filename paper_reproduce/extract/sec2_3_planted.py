"""Sections 2 and 3 (method, planted transformers): data for every printed number.

Writes under data/sec2_3_planted/:
  method.json        worked role example of Sec. 2.2, weight-group size, component counts of the
                     trained-model couplings, planted-model shape (Sec. 3.1)
  e1_planted.json    Sec. 3.2: the five planted relations with each method's edges or coupling and its
                     edge F1 against the planted positive-flow edges
  uncapped.json      Sec. 3.2: nearest-compatible-target assignment without capacities, per setting
                     and tolerance (over-claimed mass O and largest fan-in), and the reporting tolerance
  e2_roles.json      Sec. 3.3: the four signed constructions in both arms, each method's selected
                     targets and their reconstruction error E on the held-out items
  tulu_sign.json     Sec. 3.3: Tulu General Base channel 31/11514 against SFT distractor 31/13470

Inputs (below results_root()): the planted-relation summary.json, the signed-target discovery.json and
evaluation.json, the per-rung readouts of the published couplings, the nearest-target scans (scan.npz), the contiguous 16-slice
partitions, the Tulu General activation effect banks with their atom axes, and the Tulu General
kappa* coupling.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
from common import DATA, coupling_rung, results_root, write_json  # noqa: E402

OUT = DATA / "sec2_3_planted"
E4 = "results/method"
KAPPAS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
PAIR = {"OLMo": "E4_OLMO_7B_BASE_TO_SFT", "Tulu": "E4_TULU_8B_BASE_TO_SFT"}
SETTINGS = [f"{l}_{n}_{v}" for l in ("OLMo", "Tulu") for n in ("general", "instruction") for v in ("weight", "activation")]
TULU_BASE_UNIT = "native/31/mlp_channel/11514"
TULU_DISTRACTOR = "native/31/mlp_channel/13470"


def fsum(x) -> float:
    return math.fsum(np.asarray(x, np.float64).ravel().tolist())


def read(rel: str):
    return json.loads((results_root() / rel).read_text())


# ---------------------------------------------------------------- Section 2 and 3.1 facts

def method_facts(scan_sizes: dict) -> dict:
    from functional_correspondence.geometry.l1_tv.amount_role_cost import signed_measure_from_effects
    from functional_correspondence.experiments.signed_target_transformer import Transformer

    example = signed_measure_from_effects(np.array([[1.0, -1.0], [2.0, -2.0]]))
    groups = {}
    for pair in PAIR.values():
        for lens in ("general", "instruction"):
            members = np.load(results_root() / f"{E4}/weight_groups/partitions/{pair}__{lens}/contiguous_k16.npz")["members"]
            groups[f"{pair}__{lens}"] = {
                "groups": int(members.shape[0]), "slices_per_group": int(members.shape[1]),
                "contiguous": bool(np.all(np.diff(members, axis=1) == 1)),
            }
    model = Transformer()
    return {
        "role_example": {"effects": [[1, -1], [2, -2]], "roles": example.roles.tolist(), "amounts": example.amounts.tolist()},
        "weight_groups": groups,
        "coupled_components": scan_sizes,
        "planted_model": {"blocks": len(model.blocks), "residual_width": int(model.final_norm.normalized_shape[0])},
    }


# ---------------------------------------------------------------- Section 3.2, planted coupling

def edge_f1(predicted: set, planted: set) -> float:
    hit = len(predicted & planted)
    if hit == 0:
        return 0.0
    precision, recall = hit / len(predicted), hit / len(planted)
    return 2 * precision * recall / (precision + recall)


def positive_edges(matrix) -> set:
    return {(int(r), int(s)) for r, s in zip(*np.nonzero(np.asarray(matrix, np.float64) > 0))}


def e1_planted() -> dict:
    summary = read("results/sec3_planted/planted_relations/summary.json")
    relations = {}
    for case in summary["cases"]:
        planted = positive_edges(case["truth"])
        one_to_one = {tuple(e) for e in case["one_to_one_edges"]}
        relations[case["relation"]] = {
            "source_mass": case["source_mass"], "target_mass": case["target_mass"], "cost": case["cost"],
            "planted_coupling": case["truth"], "partial_coupling": case["partial_coupling"],
            "balanced_coupling": case["balanced_coupling"],
            "pairwise_edges": case["pairwise_edges"], "one_to_one_edges": case["one_to_one_edges"],
            "partial_max_abs_error": float(np.max(np.abs(np.subtract(case["partial_coupling"], case["truth"])))),
            "edge_f1": {
                "one_to_one": edge_f1(one_to_one, planted),
                "balanced": edge_f1(positive_edges(case["balanced_coupling"]), planted),
                "partial": edge_f1(positive_edges(case["partial_coupling"]), planted),
            },
        }
    return {"kappa": summary["kappa"], "relations": relations,
            "note": "pairwise thresholding returns compatible pairs but no flow, so it has no coupling to score"}


# ---------------------------------------------------------------- Section 3.2, uncapped assignment

def readout_path(label: str, kappa: float) -> Path:
    """Readout of the coupling listed for one rung (certified, or the kept coupling where it did not certify)."""
    lineage, lens, level = label.split("_")
    cell = label if level == "activation" else f"{PAIR[lineage]}__{lens}"
    return results_root() / coupling_rung(level, cell, kappa)["readout"]


def scan_path(label: str) -> Path:
    if label.endswith("_activation"):
        return results_root() / "results/sec3_planted/nearest_targets" / label / "scan.npz"
    return results_root() / "results/sec3_planted/nearest_targets" / label / "scan.npz"


def uncapped() -> tuple[dict, dict]:
    """Uncapped assignment: s*(r) = nearest defined target over all targets; a source claims it when
    K_{r s*} < kappa; load L_s = claimed source mass on s; over-claim O = sum_s max(0, L_s - M1_s)."""
    settings, sizes = {}, {}
    for label in SETTINGS:
        T = {f"{k:.1f}": json.loads(readout_path(label, k).read_text())["transported_mass"] for k in KAPPAS}
        kappa_star = min(KAPPAS, key=lambda k: abs(T[f"{k:.1f}"] - 0.5))
        z = np.load(scan_path(label), allow_pickle=False)
        sstar, kmin, M0, M1 = z["sstar"], z["kmin"], z["M0"].astype(np.float64), z["M1"].astype(np.float64)
        sdef, tdef = z["src_defined"].astype(bool), z["tgt_defined"].astype(bool)
        assert np.all(sstar[sdef] >= 0) and np.all(np.isfinite(kmin[sdef])) and np.all(tdef[sstar[sdef]])
        assert abs(fsum(M0) - 1) < 1e-9 and abs(fsum(M1) - 1) < 1e-9
        path = {}
        for k in KAPPAS:
            claimed = sdef & (kmin < k)
            load = np.bincount(sstar[claimed], weights=M0[claimed], minlength=M1.size)
            fan_in = np.bincount(sstar[claimed], minlength=M1.size)
            path[f"{k:.1f}"] = {
                "matched_mass": T[f"{k:.1f}"],
                "claimed_mass": fsum(M0[claimed]),
                "over_claimed_mass": fsum(np.maximum(0.0, load - M1)),
                "max_fan_in": int(fan_in.max()) if claimed.any() else 0,
                "claimed_sources": int(claimed.sum()),
                "over_claimed_targets": int((load > M1).sum()),
            }
        settings[label] = {"kappa_star": kappa_star, "path": path}
        sizes[label] = {"sources": int(M0.size), "targets": int(M1.size),
                        "defined_sources": int(sdef.sum()), "defined_targets": int(tdef.sum())}
    return settings, sizes


# ---------------------------------------------------------------- Section 3.3, signed roles

def e2_roles() -> list[dict]:
    from functional_correspondence.experiments.signed_statistics import tree

    discovery = read("results/sec3_planted/signed_targets/discovery.json")["cases"]
    evaluation = {row["case_id"]: row for row in read("results/sec3_planted/signed_targets/evaluation.json")}
    rows = []
    for case in discovery:
        ev = evaluation[case["case_id"]]
        source = np.asarray(ev["source_effect"], np.float64)
        effect = {tuple(s["support"]): np.asarray(s["target_effect"], np.float64) for s in ev["supports"]}
        # Direction of each target slot relative to the source, from the discovery effects.
        sf = np.asarray(case["source_discovery_effects"], np.float64)[0]
        tf = np.asarray(case["target_discovery_effects"], np.float64)
        alignment = [fsum(sf * tf[j]) for j in range(tf.shape[0])]
        aligned = [j for j in case["eligible_targets"] if alignment[j] > 0]
        opposed = [j for j in case["eligible_targets"] if alignment[j] < 0]
        methods = {}
        for name, chosen in case["methods"].items():
            support = chosen["support"]
            if support:
                error = float(tree((source - effect[tuple(support)]) ** 2) / tree(source**2))
            else:
                error = 1.0  # the empty set removes nothing: v_{1,S} = 0
            methods[name] = {"support": support, "reconstruction_error": error,
                             "selects_opposed": bool(set(support) & set(opposed))}
            if "flows" in chosen:
                methods[name]["matched_mass"] = fsum(chosen["flows"])
        rows.append({"arm": case["arm"], "relation": case["relation"], "eligible_targets": case["eligible_targets"],
                     "aligned_targets": aligned, "opposed_targets": opposed, "methods": methods})
    return rows


# ---------------------------------------------------------------- Section 3.3, Tulu example

def role(e) -> np.ndarray:
    e = np.asarray(e, np.float64)
    return e / np.abs(e).sum(axis=-1, keepdims=True)


def tulu_sign(kappa_star: float) -> dict:
    """Tulu sign example: signed role = effects / L1 norm; signed TV = 0.5 ||p - q||_1 (equal to
    TV between the sign-split roles); unsigned TV = 0.5 || |p| - |q| ||_1."""
    root = results_root()
    unified = f"{E4}/effect_banks/E4_TULU_8B_BASE_TO_SFT__{{}}__general/activation_effects_atom_by_item_f32.npy"
    axes = f"{E4}/effect_bank_axes/E4_TULU_8B_BASE_TO_SFT__{{}}__general.npz"
    ids = {side: np.load(root / axes.format(side))["activation_atom_ids"].astype(str) for side in ("base", "sft")}
    assert np.array_equal(ids["base"], ids["sft"])
    index = {a: i for i, a in enumerate(ids["base"])}
    ib, jf = index[TULU_BASE_UNIT], index[TULU_DISTRACTOR]
    base = np.load(root / unified.format("base"), mmap_mode="r")
    sft = np.load(root / unified.format("sft"), mmap_mode="r")
    assert base.shape == sft.shape == (len(ids["base"]), 768) and base.dtype == np.float32
    eb, eo, ef = (np.asarray(x, np.float64) for x in (base[ib], sft[ib], sft[jf]))
    pb, po, pf = role(eb), role(eo), role(ef)
    amount = np.empty(base.shape[0])
    for a in range(0, base.shape[0], 32768):
        amount[a:a + 32768] = np.abs(np.asarray(base[a:a + 32768], np.float64)).sum(1) / 768.0
    mass = amount / amount.sum()
    z = np.load(root / f"{E4}/couplings_activation/Tulu_general_activation/kappa-{kappa_star:.1f}/pinned_coupling.npz")
    rows, cols, vals = np.asarray(z["rows"], np.int64), np.asarray(z["columns"], np.int64), np.asarray(z["values"], np.float64)
    out = rows == ib
    product = np.sign(eb) * np.sign(ef)
    return {
        "base_unit": TULU_BASE_UNIT, "distractor": TULU_DISTRACTOR, "kappa_star": kappa_star, "items": int(eb.size),
        "unsigned_tv_distractor": float(0.5 * np.abs(np.abs(pb) - np.abs(pf)).sum()),
        "signed_tv_distractor": float(0.5 * np.abs(pb - pf).sum()),
        "signed_tv_same_location": float(0.5 * np.abs(pb - po).sum()),
        "items_opposite_sign": int((product < 0).sum()),
        "items_same_sign": int((product > 0).sum()),
        "items_with_a_zero": int((product == 0).sum()),
        "base_mass": float(mass[ib]),
        "share_to_same_location": float(vals[out & (cols == ib)].sum() / mass[ib]),
        "flow_to_distractor": float(vals[out & (cols == jf)].sum()),
    }


def main() -> None:
    settings, sizes = uncapped()
    write_json(OUT / "uncapped.json", {"settings": settings})
    write_json(OUT / "method.json", method_facts(sizes))
    write_json(OUT / "e1_planted.json", e1_planted())
    write_json(OUT / "e2_roles.json", {"cases": e2_roles()})
    write_json(OUT / "tulu_sign.json", tulu_sign(settings["Tulu_general_activation"]["kappa_star"]))


if __name__ == "__main__":
    main()
