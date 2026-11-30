#!/usr/bin/env python3
"""Half-item refit of the certified coupling between 16-slice weight groups.

Mirrors experiments/method/fit_weight_couplings.py but slices the
item axis of the coarse bank before the unchanged `coarse16_signed_factors_and_mass`
reduction.  The certified runner library is used unmodified with the policy
defaults of the section 2 couplings (validated inside `_validate_input`).
The published couplings are not modified.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ["E4_ACCEPT_SCALED_GAP"] = "1e-5"
os.environ.setdefault("MC_MODEL_DTYPE", "float32")  # no model forward here; bound for the record

from functional_correspondence.geometry.l1_tv.coarse16_certified_runner import (  # noqa: E402
    Coarse16CertifiedRunnerOptions,
    Coarse16CertifiedTransportInput,
    coarse16_signed_factors_and_mass,
    run_coarse16_certified_l1_tv_transport,
)
from functional_correspondence.geometry.l1_tv.separation import CudaTVWorkspace  # noqa: E402
from functional_correspondence.correspondence.pinned_coupling import certificate_path  # noqa: E402

PARENT = {0.1: None, 0.2: 0.1, 0.4: 0.2, 0.6: 0.4}
CHAIN = (0.1, 0.2, 0.4, 0.6)
SEED = 20260926
N_ITEMS = 768
CELLS = {
    "tulu": "E4_TULU_8B_BASE_TO_SFT__instruction",
    "olmo": "E4_OLMO_7B_BASE_TO_SFT__instruction",
}
BANK = "results/method/weight_groups/effect_banks/{cell}/{role}/weight_effects_atom_by_item_coarse16_contiguous_f32.npy"


def half_items(half: str) -> np.ndarray:
    perm = np.random.default_rng(SEED).permutation(np.arange(N_ITEMS))
    if half == "A":
        return np.sort(perm[: N_ITEMS // 2])
    if half == "B":
        return np.sort(perm[N_ITEMS // 2 :])
    if half == "full":
        return np.arange(N_ITEMS)
    raise ValueError(half)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", choices=sorted(CELLS), required=True)
    parser.add_argument("--half", choices=("A", "B", "full"), required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kappas", type=float, nargs="+", default=list(CHAIN))
    parser.add_argument("--atom-limit", type=int, default=None, help="SMOKE TEST ONLY: first N atoms")
    args = parser.parse_args()

    cell = CELLS[args.cell]
    items = half_items(args.half)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    factors, masses, bank_meta = {}, {}, {}
    for role in ("base", "sft"):
        path = ROOT / BANK.format(cell=cell, role=role)
        bank = np.load(path, mmap_mode="r", allow_pickle=False)
        if bank.shape[1] != N_ITEMS:
            raise RuntimeError("X14_BANK_ITEM_AXIS")
        if args.atom_limit is not None:
            bank = bank[: args.atom_limit]
        sliced = np.ascontiguousarray(bank[:, items])  # atoms x half-items
        f, m = coarse16_signed_factors_and_mass(sliced.T)
        factors[role], masses[role] = f, m
        bank_meta[role] = {
            "path": str(path.relative_to(ROOT)),
            "defined_atoms": int(np.sum(f.defined)),
            "atoms": int(sliced.shape[0]),
        }
        del sliced

    meta = {
        "schema": "x14-half-item-relocation-run/v1",
        "cell": cell,
        "half": args.half,
        "seed": SEED,
        "n_items": int(items.size),
        "items": items.tolist(),
        "banks": bank_meta,
        "atom_limit": args.atom_limit,
        "kappas": args.kappas,
    }
    (out / "x14_run_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({"event": "x14_loaded", **{k: v for k, v in meta.items() if k != "items"}}), flush=True)

    problem = Coarse16CertifiedTransportInput(
        factors["base"], factors["sft"], masses["base"], masses["sft"]
    )
    base_options = Coarse16CertifiedRunnerOptions(
        kappa=args.kappas[0],
        gpu=args.gpu,
        screen_dtype="float32",
    )
    import torch

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    workspace = CudaTVWorkspace.create(
        factors["base"],
        factors["sft"],
        device=f"cuda:{args.gpu}",
        screen_dtype="float32",
        source_block=base_options.source_block,
        target_block=base_options.target_block,
    )
    previous = None
    for kappa in args.kappas:
        parent_kappa = PARENT[kappa]
        if parent_kappa is not None and parent_kappa != previous:
            raise RuntimeError("X14_CHAIN_TOPOLOGY")
        options = replace(base_options, kappa=kappa)
        warm = None
        if parent_kappa is not None:
            options = replace(options, warm_start_parent_kappa=parent_kappa)
            warm = out / f"kappa-{parent_kappa:.1f}" / "certified_working_set.npz"
        rung = out / f"kappa-{kappa:.1f}"
        started = time.monotonic()
        run_coarse16_certified_l1_tv_transport(
            problem, options=options, output_dir=rung, warm_start=warm, workspace=workspace
        )
        elapsed = time.monotonic() - started
        readout = json.loads((rung / "readout.json").read_text())
        cert = json.loads(certificate_path(rung / "pinned_coupling.npz").read_text()).get("certificate", {})
        rec = {
            "event": "x14_rung_certified",
            "kappa": kappa,
            "elapsed_seconds": elapsed,
            "transported_mass": readout.get("transported_mass"),
            "LB": cert.get("LB"),
            "UB": cert.get("UB"),
            "global_LP_gap": cert.get("global_LP_gap"),
            "status": cert.get("status"),
            "accepted": cert.get("accepted"),
        }
        with (out / "x14_rungs.jsonl").open("a") as stream:
            stream.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
        previous = kappa


if __name__ == "__main__":
    main()
