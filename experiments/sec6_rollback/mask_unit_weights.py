"""Weight reversion: shared helpers.

Correspondence-guided targeted unlearning by weight reversion.  OLMo-3 7B Base -> Think-SFT, Instruction lens,
ActDiff unit rankings of section 6.1 at kappa*=.6.  For every selected unit the SFT parameters it owns are
permanently replaced by the Base parameters; no activation hooks at inference.

Unit -> owned parameters (ActDiff atom semantics of rollback_runtime / model_effect_runtime):
  native/L/mlp_channel/c     gate_proj.weight row c, up_proj.weight row c, down_proj.weight column c
                             (c indexes the down_proj input h = act(gate x) * (up x), i.e. the ActDiff channel)
  native/L/attention_head/h  q_proj, k_proj, v_proj rows [h*hd, (h+1)*hd) and o_proj columns [h*hd, (h+1)*hd)
                             (h indexes the o_proj input block, i.e. the ActDiff head)
OLMo-3 7B has num_key_value_heads == num_attention_heads == 32 (no GQA), so every k/v row block is owned by
exactly one head; nothing is shared.  Parameters owned by no unit (embeddings, lm_head, input/post norms and
the full-width q_norm/k_norm gains, including their per-head slices) stay SFT: the edit covers only q,k,v
rows and o columns.

Selections, rankings and budgets are the think-tag rollback selection (results/sec6_rollback/think_tag_rollback/
selection.npz, via experiments/sec6_rollback/load_rollback_selections.py); items, prompts, decode loop, scoring and metrics come from
experiments/sec6_rollback/generate_and_score.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT,):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def unit_masks(indices, cls, layer, coord, *, head_dim: int, n_heads: int, n_kv_heads: int):
    """param name -> (rows, cols) owned by the selected units (sorted unique lists)."""
    if n_kv_heads != n_heads:
        raise SystemExit("X8_GQA_NOT_HANDLED")  # OLMo-3 7B: 32 == 32; abort rather than guess a sharing rule
    masks: dict[str, tuple[set[int], set[int]]] = {}

    def add(name, rows=(), cols=()):
        r, c = masks.setdefault(name, (set(), set()))
        r.update(rows)
        c.update(cols)

    for i in np.asarray(indices, np.int64):
        L, k = int(layer[i]), int(coord[i])
        p = f"model.layers.{L}"
        if cls[i] == "mlp_channel":
            add(f"{p}.mlp.gate_proj.weight", rows=[k])
            add(f"{p}.mlp.up_proj.weight", rows=[k])
            add(f"{p}.mlp.down_proj.weight", cols=[k])
        elif cls[i] == "attention_head":
            block = range(k * head_dim, (k + 1) * head_dim)
            for m in ("q_proj", "k_proj", "v_proj"):
                add(f"{p}.self_attn.{m}.weight", rows=block)
            add(f"{p}.self_attn.o_proj.weight", cols=block)
        else:
            raise SystemExit(f"X8_UNKNOWN_CLASS:{cls[i]}")
    return {n: (sorted(r), sorted(c)) for n, (r, c) in sorted(masks.items())}
