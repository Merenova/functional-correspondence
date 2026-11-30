"""Exact single-unit removal of activation units, for the exact checks of Section 4.2 and Figure 1b (GPU).

Readout and intervention are the library's (functional_correspondence):
  readout  = model_effect_runtime.natural_scalar_objectives_batch: sum of next-token log-probs over the
             registered scored positions / byte count (Eq. for the lens readouts).
  removal  = joint_effect_runtime.exact_joint_scalar_effects_batch with one NativeActivationAtom and
             strengths=None: the unit's residual write is subtracted at its add site at every position.
  effect   = natural - removed   (ExactJointScalarEffect.effect), the sign convention of the first-order bank
             (grad . write  ~=  R(intact) - R(removed)).
Items are run one at a time (batch of 1, no padding). Models load in float32 on cuda:0 (the first visible GPU).
Run from the repository root (the lens items are read from inputs/lens_items.json).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ["MC_MODEL_DTYPE"] = "float32"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from experiments.sec4_finetuning.same_location_inputs import PAIRS, atom_ids, checked_npy, effects_path  # noqa: E402

ENDPOINTS = {"tulu_base": ("Tulu", "base"), "tulu_sft": ("Tulu", "sft"),
             "olmo_base": ("OLMo", "base"), "olmo_sft": ("OLMo", "sft")}


def first_order(pair: str, side: str, unit: str, cols: list[int]) -> list[float]:
    aids = atom_ids(pair, "instruction")
    row = int(np.where(aids == unit)[0][0])
    bank = checked_npy(effects_path(pair, side, "instruction"))
    return [float(x) for x in np.asarray(bank[row], np.float64)[cols]]


def load(ek: str):
    """Load one endpoint; returns the endpoint, its native activation atoms by id and make_item(lens)."""
    import torch
    from functional_correspondence.atoms.native import enumerate_native_activation_atoms
    from functional_correspondence.inputs import validate_common_manifest
    from functional_correspondence.model_effect_runtime import load_frozen_hf_endpoint, tokenized_registered_item
    pair, side = ENDPOINTS[ek]
    endpoint_id = f"{PAIRS[pair]}:{side}"
    cfg = ROOT / "configs/experiment.yaml"
    t0 = time.time()
    ep = load_frozen_hf_endpoint(cfg, endpoint_id, device=torch.device("cuda:0"))
    assert str(next(ep.model.parameters()).dtype) == "torch.float32"
    assert {p.device.type for p in ep.model.parameters()} == {"cuda"}, "model was split onto CPU"
    manifest = validate_common_manifest(Path("inputs/lens_items.json"), cfg)
    evidence = {e.stable_id: e for e in manifest.items}
    atoms = {a.atom_id: a for a in enumerate_native_activation_atoms(ep.model)}

    def make_item(lens):
        def item(iid: str):
            e = evidence[iid]
            return tokenized_registered_item(ep.tokenizer, canonical_utf8=e.canonical_utf8, lens=lens,
                                             assistant_intervals=e.assistant_intervals,
                                             registered_scored_intervals=dict(e.scored_intervals_by_endpoint)[endpoint_id],
                                             device=ep.input_device)
        return item
    print(f"[{ek}] loaded {endpoint_id} schema={ep.schema_family} in {time.time() - t0:.1f}s", flush=True)
    return ep, atoms, make_item


def exact(ep, atoms, item, unit: str, iids: list[str], natural_cache: dict) -> tuple[list, list, list]:
    from functional_correspondence.joint_effect_runtime import exact_joint_scalar_effects_batch
    from functional_correspondence.model_effect_runtime import natural_scalar_objectives_batch

    nat, rem, eff = [], [], []
    for iid in iids:
        it = item(iid)
        if iid not in natural_cache:
            natural_cache[iid] = natural_scalar_objectives_batch(ep.model, (it,))[0]
        (r,) = exact_joint_scalar_effects_batch(ep.model, (it,), schema_family=ep.schema_family,
                                                atoms=(atoms[unit],), natural=(natural_cache[iid],))
        nat.append(float(r.natural.cpu()))
        rem.append(float(r.removed.cpu()))
        eff.append(float(r.effect.cpu()))
    return nat, rem, eff
