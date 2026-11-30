#!/usr/bin/env python3
# ruff: noqa: E402
"""Sources and CKA scores of the single-target comparison (Appendix F.2), one activation setting. GPU.

Sources: 16 Base units, two per (depth half, mass quartile) stratum.  Eligible units have a defined
role, positive mass and positive outgoing flow in the setting's coupling at kappa* (the grid value
whose matched mass is nearest one half, from results/method/coupling_paths.json); depth halves split
the layers at half the deepest layer, mass quartiles are ranks within each half, and each stratum is
ordered by sha256(seed + unit id) with a seed derived from the setting.
CKA: centered linear CKA between each source's own Base feature (MLP channel: the down_proj input, one
scalar per token; head: its slice of the o_proj input) and every SFT unit's feature, over the scored
token positions of the 768 D_func items (select_target_sets.activation_cka_scores: Base source features
captured once, SFT features reduced to float64 sufficient statistics while streaming).  The models run
in bfloat16 with batches of 32 items, as in the paper's run.

Writes results/sec5_prediction/single_target_cka/<Lineage>_<lens>/:
  selection.json        the 16 sources and their strata, kappa* and the coupling used
  streaming_scores.npz  cka_scores (16, N) float32, cka_defined (16, N), metadata_json (source and target
                        unit ids, observation count, model dtype, attention backend, batch size)
  source_features.npz   the Base source features (reused when present)
Read by experiments/sec4_finetuning/find_cka_nearest_units.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.sec5_prediction import select_target_sets as sts
from functional_correspondence import target_sets as sel
from functional_correspondence.inputs import derive_seed

OUT = Path("results/sec5_prediction/single_target_cka")
MODEL_DTYPE = "bfloat16"  # the runtime default under which the paper's scores were computed
CAMPAIGN_SEED = 1701
SOURCE_COUNT = 16
SCHEMA = "e5a-centered-linear-cka-adl-streaming-scores/v2"  # format name of the paper's score files (no ADL scores here)


def _native_layer(atom_id: str) -> int:
    fields = atom_id.split("/")
    if len(fields) != 4 or fields[0] != "native" or int(fields[1]) < 0:
        raise RuntimeError(f"INVALID_NATIVE_ATOM_ID:{atom_id}")
    return int(fields[1])


def _rank_bin(rank: int, count: int, bins: int) -> int:
    return (rank * bins) // count


def select_sources(
    *, atom_ids, source_mass: np.ndarray, role_defined: np.ndarray, outgoing_flow: np.ndarray, cell: str
) -> dict[str, object]:
    """Two seeded-hash-ranked positive-flow units in every depth-half x mass-quartile stratum.

    Mass quartiles are ranked within each depth half; a stratum with fewer than two eligible units
    leaves the setting without a selection (no fill).
    """
    ids = tuple(str(value) for value in atom_ids)
    mass = np.asarray(source_mass, dtype=np.float64)
    defined = np.asarray(role_defined, dtype=bool)
    flow = np.asarray(outgoing_flow, dtype=np.float64)
    layers = np.asarray([_native_layer(atom_id) for atom_id in ids], dtype=np.int64)
    eligible = tuple(
        index for index in range(len(ids))
        if bool(defined[index]) and float(mass[index]) > 0.0 and float(flow[index]) > 0.0
    )
    if not eligible:
        return {"state": "TYPED_UNAVAILABLE", "atom_ids": [], "strata": [], "reason": "NO_ELIGIBLE_POSITIVE_FLOW_SOURCE"}
    max_layer = int(np.max(layers))
    chosen: list[str] = []
    strata: list[dict[str, object]] = []
    for depth_bin in range(2):
        in_half = tuple(
            index for index in eligible if min((int(layers[index]) * 2) // (max_layer + 1), 1) == depth_bin
        )
        mass_ranked = tuple(sorted(in_half, key=lambda index: (-float(mass[index]), ids[index].encode())))
        for mass_bin in range(4):
            stratum = tuple(
                index for rank, index in enumerate(mass_ranked) if _rank_bin(rank, len(mass_ranked), 4) == mass_bin
            )
            if len(stratum) < 2:
                return {"state": "TYPED_UNAVAILABLE", "atom_ids": [], "strata": strata,
                        "reason": "INSUFFICIENT_ELIGIBLE_ATOMS_IN_STRATUM"}
            namespace = f"e5a/cka-adl/allcell/v1/{cell}/depth-{depth_bin}/mass-{mass_bin}"
            seed = derive_seed(CAMPAIGN_SEED, namespace).to_bytes(8, "big")
            ranked = tuple(
                sorted(stratum, key=lambda index: (hashlib.sha256(seed + ids[index].encode()).digest(), ids[index].encode()))
            )
            chosen.extend(ids[index] for index in ranked[:2])
            strata.append({"depth_half": depth_bin, "mass_quartile": mass_bin, "eligible_count": len(stratum),
                           "atom_ids": [ids[index] for index in ranked[:2]]})
    if len(chosen) != SOURCE_COUNT or len(set(chosen)) != SOURCE_COUNT:
        raise RuntimeError("INVALID_SOURCE_SELECTION_RESULT")
    return {"state": "DEFINED", "atom_ids": chosen, "strata": strata, "reason": None}


def run(root: Path, edge_id: str, lens: str, *, device: str) -> Path:
    os.environ["MC_MODEL_DTYPE"] = MODEL_DTYPE
    name = f"{'OLMo' if 'OLMO' in edge_id else 'Tulu'}_{lens}"
    out = root / OUT / name
    rungs = sts.reconciliation_rungs(root, edge_id, lens, "activation")
    kappa = sel.select_kappa_star({k: float(rungs[k]["transported_mass_T"]) for k in sts.GRID}, 0.5)
    inputs = sts.load_activation_endpoints(root, edge_id, lens)
    shape = (len(inputs["source_ids"]), len(inputs["target_ids"]))
    coupling_rel = sts.coupling_path(rungs[kappa])
    with np.load(root / coupling_rel, allow_pickle=False) as archive:
        if tuple(int(x) for x in archive["shape"].tolist()) != shape:
            raise RuntimeError("INVALID_INPUT:COUPLING_SHAPE")
        rows = np.asarray(archive["rows"], dtype=np.int64)
        columns = np.asarray(archive["columns"], dtype=np.int64)
        values = np.asarray(archive["values"], dtype=np.float64)
    tolerance = 512.0 * np.finfo(np.float64).eps
    row_flow = np.bincount(rows, weights=values, minlength=shape[0]).astype(np.float64)
    incoming = np.bincount(columns, weights=values, minlength=shape[1]).astype(np.float64)
    if np.any(row_flow > inputs["source_mass"] + tolerance) or np.any(incoming > inputs["target_mass"] + tolerance):
        raise RuntimeError("INVALID_INPUT:COUPLING_CAPACITY")
    selection = select_sources(
        atom_ids=inputs["source_ids"], source_mass=inputs["source_mass"], role_defined=inputs["source_role"],
        outgoing_flow=row_flow, cell=f"{edge_id}/{lens}",
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(json.dumps(
        {"edge_id": edge_id, "lens": lens, "kappa_star": kappa,
         "coupling": {"path": str(coupling_rel), "certified": bool(rungs[kappa]["certified"])},
         "selection": selection}, indent=1, sort_keys=True) + "\n")
    if selection["state"] != "DEFINED":
        print(json.dumps({"setting": name, "state": selection["state"], "reason": selection["reason"]}))
        return out
    position = {atom_id: index for index, atom_id in enumerate(inputs["source_ids"])}
    sources = tuple(position[atom_id] for atom_id in selection["atom_ids"])
    scores, defined, meta = sts.activation_cka_scores(root, edge_id, lens, inputs, sources, out, device)
    dtype, backend = meta["model_dtype"]
    metadata = {
        "schema": SCHEMA, "edge_id": edge_id, "lens": lens,
        "source_atom_ids": list(selection["atom_ids"]), "target_atom_ids": list(inputs["target_ids"]),
        "observation_count": meta["observation_count"],
        "producer_runtime": {"score_batch_size": meta["feature_batch_size"], "model_dtype": dtype, "attention_backend": backend},
    }
    path = out / "streaming_scores.npz"
    temporary = out / ".streaming_scores.npz.tmp"
    with open(temporary, "wb") as stream:
        np.savez_compressed(stream, metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
                            cka_scores=np.asarray(scores, dtype=np.float32), cka_defined=np.asarray(defined, dtype=bool))
    os.replace(temporary, path)
    print(json.dumps({"setting": name, "kappa_star": kappa, "observations": meta["observation_count"], "output": str(path)}))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--edge-id", required=True, choices=sts.EDGES)
    parser.add_argument("--lens", required=True, choices=sts.LENSES)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    run(ROOT, args.edge_id, args.lens, device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
