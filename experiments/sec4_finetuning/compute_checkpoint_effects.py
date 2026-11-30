#!/usr/bin/env python3
"""SFT checkpoint trajectory, effect banks: the per-item effect computation used by compute_effect_banks.py
(per-item body of materialize_missing_mass_primitives: _build_item + first_order_item_effects, endpoint
E4_OLMO_7B_BASE_TO_SFT:sft, Instruction lens) run UNCHANGED over all 768 D_func items (D_mass then D_role), with ONLY the SFT endpoint revision replaced by an
intermediate allenai/Olmo-3-7B-Think-SFT checkpoint commit. Writes one float32 activation-effect vector per item
(<out>/<name>/items/<k>.npy, k = position on the 768 axis), resumable."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

LENS = "instruction"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs/experiment.yaml")
    ap.add_argument("--name", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--items", required=True, help="comma list of axis positions, or start:stop, or offset/stride")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--endpoint", default="E4_OLMO_7B_BASE_TO_SFT:sft", choices=("E4_OLMO_7B_BASE_TO_SFT:sft", "E4_OLMO_7B_BASE_TO_SFT:base"))
    a = ap.parse_args()
    assert os.environ.get("MC_MODEL_DTYPE") == "float32" or os.environ.get("X27_DTYPE_PROBE") == "1", \
        "MC_MODEL_DTYPE must be float32 (X27_DTYPE_PROBE=1 only for the parity dtype diagnosis)"

    import numpy as np
    import torch

    import functional_correspondence.model_effect_runtime as mer
    from functional_correspondence.effect_banks_runtime import _build_item
    from functional_correspondence.model_effect_runtime import first_order_item_effects

    ENDPOINT = a.endpoint
    manifest = mer.validate_common_manifest_from_config(a.config)
    ep = next(e for e in manifest.endpoints if e.endpoint_id == ENDPOINT)
    patched = dataclasses.replace(
        manifest,
        endpoints=tuple(dataclasses.replace(e, revision=a.revision) if e.endpoint_id == ENDPOINT else e
                        for e in manifest.endpoints),
    )
    original_revision = ep.revision
    mer.validate_common_manifest_from_config = lambda _p: patched  # revision override only
    mass_ids = tuple(manifest.split_ids[LENS]["D_mass"])
    role_ids = tuple(manifest.split_ids[LENS]["D_role"])
    axis = (*mass_ids, *role_ids)
    assert len(mass_ids) == 256 and len(role_ids) == 512 and len(set(axis)) == 768
    spec = a.items
    if ":" in spec:
        s, e = (int(x) for x in spec.split(":"))
        positions = list(range(s, e))
    elif "/" in spec:
        o, st = (int(x) for x in spec.split("/"))
        positions = list(range(o, 768, st))
    else:
        positions = [int(x) for x in spec.split(",")]
    evidence = {item.stable_id: item for item in manifest.items}
    outdir = a.out / a.name / "items"
    outdir.mkdir(parents=True, exist_ok=True)
    loaded = mer.load_frozen_hf_endpoint(a.config, ENDPOINT, device=torch.device(a.device))
    ident = {"name": a.name, "repository": ep.repository, "revision": a.revision,
             "manifest_revision_replaced": original_revision, "endpoint_id": ENDPOINT, "lens": LENS,
             "model_dtype_param": str(next(loaded.model.parameters()).dtype), "device": a.device,
             "positions": positions}
    (a.out / a.name / f"identity.{os.getpid()}.json").write_text(json.dumps(ident, indent=1))
    act_ids = None
    t0 = time.time()
    for n, k in enumerate(positions):
        dst = outdir / f"{k:03d}.npy"
        if dst.exists():
            continue
        item = _build_item(loaded, evidence[axis[k]], LENS, loaded.input_device)
        res = first_order_item_effects(loaded.model, item, schema_family=loaded.schema_family)
        if act_ids is None:
            act_ids = res.activation_atom_ids
            (a.out / a.name / "activation_atom_ids.json").write_text(json.dumps(list(act_ids)))
        assert res.activation_atom_ids == act_ids
        v = res.activation_effects.detach().cpu().numpy()
        assert v.dtype == np.float32 and np.all(np.isfinite(v))
        tmp = outdir / f".{k:03d}.{os.getpid()}.npy"
        np.save(tmp, v)
        os.replace(tmp, dst)
        print(json.dumps({"name": a.name, "k": k, "item": axis[k], "done": n + 1, "of": len(positions),
                          "s": round(time.time() - t0, 1)}), flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    raise SystemExit(main())
