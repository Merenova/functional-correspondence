"""Think-tag rollback and weight reversion: shared item axes, runtime helpers and metrics (importable by
mask_unit_weights.py).

Item axes (the held-out axes, inputs/exact_removal_items.json):
  * Instruction: split instruction/D_E5 (128 items) -> gamma^C / delta^A (rollback definitions) and the greedy
    generation assay (prompt = canonical bytes before the assistant interval, as in the rollback generations).
  * General:     split general/D_E5 (128 items)     -> Delta_gen = mean R_Gen(edited) - mean R_Gen(SFT),
    R = the registered natural lens objective (scored-token log-prob per scored target byte).

Metrics (all over items; the paired bootstrap CIs are computed in paper_reproduce/extract/sec6_rollback.py):
  * tag(text) = response.lstrip().startswith('<think>')
  * gamma_delta_registered(Delta, residual) = (gamma^C, delta^A)   (via two_dimensional_outcome)
  * delta_gen(R_edit, R_sft) = mean(R_edit - R_sft)

Usage from mask_unit_weights.py (weight reversion, no hooks):
    from experiments.sec6_rollback.generate_and_score import load_axes, build_prompts, decode_greedy, score_natural, tag, ...
    decode_greedy(m1, None, prompts, pad, eos) with the reverted SFT model, sel=None.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.sec6_rollback.load_rollback_selections import ROOT  # noqa: F401  (also puts ROOT on sys.path)
from functional_correspondence.effect_banks_runtime import _build_item  # noqa: E402
from functional_correspondence.rollback_selection import two_dimensional_outcome  # noqa: E402
from functional_correspondence.rollback_runtime import (  # noqa: E402
    ActivationBasePatch,
    NaturalCapture,
    layer_selections,
)
from functional_correspondence.exact_removal_items import load_exact_e5_items  # noqa: E402
from functional_correspondence.model_effect_runtime import (  # noqa: E402
    natural_scalar_objectives_batch,
    validate_common_manifest_from_config,
)

CONFIG = ROOT / "configs/experiment.yaml"
ITEMS = ROOT / "inputs/exact_removal_items.json"
EDGE = "E4_OLMO_7B_BASE_TO_SFT"
MAX_NEW = 80            # rollback generations
SCORE_BATCH = 8         # rollback readout outcomes
GEN_BATCH = 16          # rollback generations
# Base / SFT greedy generations on instruction/D_E5 (endpoint-level, from the earlier rollback generation run).
REF_GEN = ROOT / "results/sec6_rollback/think_tag_rollback/generations/natural.generations.jsonl"  # Base / SFT, no intervention


def load_axes(config: Path = CONFIG) -> dict:
    manifest = validate_common_manifest_from_config(config)
    auth = load_exact_e5_items(ITEMS, parent_manifest=manifest)
    ev = {i.stable_id: i for i in auth.items}
    return {"manifest": manifest, "evidence": ev,
            "instruction": list(auth.split_ids["instruction"]["D_E5"]),
            "general": list(auth.split_ids["general"]["D_E5"])}


def build_lens_items(m0, m1, axes: dict, lens: str):
    cpu = torch.device("cpu")
    ids = axes[lens]
    i0 = [_build_item(m0, axes["evidence"][i], lens, cpu) for i in ids]
    i1 = [_build_item(m1, axes["evidence"][i], lens, cpu) for i in ids]
    for a, b in zip(i0, i1, strict=True):
        if not torch.equal(a.input_ids, b.input_ids) or not torch.equal(a.scored_positions, b.scored_positions):
            raise SystemExit(f"X7_TOKEN_ALIGNMENT_MISMATCH:{lens}")
    batches = [list(range(s, min(s + SCORE_BATCH, len(ids)))) for s in range(0, len(ids), SCORE_BATCH)]
    return i0, i1, batches


def build_prompts(m0, m1, axes: dict) -> list[list[int]]:
    out = []
    for iid in axes["instruction"]:
        e = axes["evidence"][iid]
        text = e.canonical_utf8[: e.assistant_intervals[0][0]].decode("utf-8")
        a = m0.tokenizer(text, add_special_tokens=False)["input_ids"]
        b = m1.tokenizer(text, add_special_tokens=False)["input_ids"]
        if a != b:
            raise SystemExit("X7_PROMPT_TOKEN_MISMATCH")
        out.append(b)
    return out


def pad_eos(m0, m1) -> tuple[int, int]:
    tok = m1.tokenizer
    eos = tok.eos_token_id
    vocab = min(m0.model.get_input_embeddings().num_embeddings, m1.model.get_input_embeddings().num_embeddings)
    pad = tok.pad_token_id if tok.pad_token_id is not None and tok.pad_token_id < vocab else eos
    return pad, eos


def atoms_from_indices(idx, scores) -> list[tuple[int, str, int]]:
    ids = [str(v) for v in scores["atom_ids"].tolist()]
    cls = [str(v) for v in scores["atom_class"].tolist()]
    lay = np.asarray(scores["atom_layer"], dtype=np.int64)
    return [(int(lay[i]), cls[i], int(ids[i].rsplit("/", 1)[1])) for i in idx]


def selection_layers(atoms, m1, device):
    return layer_selections(atoms, head_dim=int(m1.model.model.layers[0].self_attn.head_dim), device=device)


def score_natural(model, items, batches) -> list[float]:
    return [float(v.item()) for b in batches for v in natural_scalar_objectives_batch(model, [items[i] for i in b])]


def score_restored(m0, m1, items0, items1, batches, sel) -> list[float]:
    """Rollback ActDiff restoration: per collated batch, capture Base writes then patch them into SFT (both resident)."""
    out: list[float] = []
    for b in batches:
        with NaturalCapture(m0.model, schema_family=m0.schema_family, selections=sel) as cap:
            natural_scalar_objectives_batch(m0.model, [items0[i] for i in b])
        with ActivationBasePatch(m0.model, m1.model, schema_family=m1.schema_family, selections=sel, base_capture=cap):
            out.extend(float(v.item()) for v in natural_scalar_objectives_batch(m1.model, [items1[i] for i in b]))
        del cap
    return out


def decode_greedy(m0, m1, prompts, pad, eos, sel=None, batch_size=GEN_BATCH, device=None) -> list[list[int]]:
    """Rollback generation loop: greedy, left padding, max 80 new tokens; with sel, Base writes on the same
    prefix are restored at every forward step.  m0 may be None when sel is None (e.g. weight-reverted SFT)."""
    device = device or next(m1.model.parameters()).device
    outs: list[list[int]] = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start:start + batch_size]
        L = max(len(b) for b in batch)
        ids = torch.full((len(batch), L), pad, dtype=torch.long, device=device)
        att = torch.zeros((len(batch), L), dtype=torch.long, device=device)
        for j, b in enumerate(batch):
            ids[j, L - len(b):] = torch.tensor(b, device=device)
            att[j, L - len(b):] = 1
        pos = (att.cumsum(-1) - 1).clamp_min(0)
        cache0 = cache1 = None
        step_ids, step_pos = ids, pos
        new = [[] for _ in batch]
        done = torch.zeros(len(batch), dtype=torch.bool, device=device)
        with torch.no_grad():
            for _ in range(MAX_NEW):
                if sel is not None:
                    with NaturalCapture(m0.model, schema_family=m0.schema_family, selections=sel) as cap:
                        o0 = m0.model(input_ids=step_ids, attention_mask=att, position_ids=step_pos,
                                      past_key_values=cache0, use_cache=True)
                    cache0 = o0.past_key_values
                    with ActivationBasePatch(m0.model, m1.model, schema_family=m1.schema_family,
                                             selections=sel, base_capture=cap):
                        o1 = m1.model(input_ids=step_ids, attention_mask=att, position_ids=step_pos,
                                      past_key_values=cache1, use_cache=True)
                else:
                    o1 = m1.model(input_ids=step_ids, attention_mask=att, position_ids=step_pos,
                                  past_key_values=cache1, use_cache=True)
                cache1 = o1.past_key_values
                nxt = o1.logits[:, -1, :].float().argmax(-1)
                nxt = torch.where(done, torch.full_like(nxt, pad), nxt)
                for j in range(len(batch)):
                    if not bool(done[j]):
                        new[j].append(int(nxt[j]))
                done = done | (nxt == eos)
                if bool(done.all()):
                    break
                step_ids = nxt[:, None]
                att = torch.cat([att, torch.ones((len(batch), 1), dtype=att.dtype, device=device)], dim=1)
                step_pos = step_pos[:, -1:] + 1
        outs.extend(new)
        del cache0, cache1
    return outs


def detok(tok, t: list[int]) -> str:
    text = tok.decode(t, skip_special_tokens=False)
    if tok.eos_token and text.endswith(tok.eos_token):
        text = text[: -len(tok.eos_token)]
    return text


def tag(text: str) -> int:
    return int(text.lstrip().startswith("<think>"))


# ---------------------------------------------------------------- metrics
def gamma_delta_registered(delta: np.ndarray, resid: np.ndarray) -> tuple[float, float]:
    p = two_dimensional_outcome(delta, resid)
    return p["changed_recovery_gamma_L1"]["value"], p["agreeing_drift"]["value"]
