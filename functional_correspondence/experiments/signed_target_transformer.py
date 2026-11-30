"""Native four-slot Transformer for the query-conditioned signed-target constructions (section 3.3)."""

from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from functional_correspondence.inputs import derive_seed

SCHEMA = "e2-query-recovery/v1"
ARMS = ("mlp", "attention")
ATOL = 1e-10


@contextmanager
def execution():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(previous)


def draw(label, shape):
    rng = np.random.Generator(np.random.PCG64(derive_seed(1701, f"{SCHEMA}/{label}")))
    return torch.from_numpy(rng.standard_normal(shape))


def _parameter(value):
    return nn.Parameter(value, requires_grad=False)


class Block(nn.Module):
    def __init__(self, index):
        super().__init__()
        self.weights = nn.ParameterDict(
            {
                name: _parameter(draw(f"weights/block{index}/{name}", (4, 4)) / 2)
                for name in ("q", "k", "v", "o", "up", "down")
            }
        )
        self.up_bias = _parameter(torch.zeros(4, dtype=torch.float64))
        self.ln_attn = nn.LayerNorm(4, eps=1e-5, dtype=torch.float64)
        self.ln_mlp = nn.LayerNorm(4, eps=1e-5, dtype=torch.float64)

    def head_states(self, u):
        q, k, v = (
            F.linear(u, self.weights[name]).transpose(1, 2).unsqueeze(-1)
            for name in ("q", "k", "v")
        )
        return torch.softmax(q @ k.transpose(-2, -1), dim=-1) @ v

    def channel_states(self, u):
        return (
            F.gelu(F.linear(u, self.weights["up"], self.up_bias), approximate="none")
            .transpose(1, 2)
            .unsqueeze(-1)
        )

    def forward(self, x, *, arm=None, gates=None, capture=None, fused=False):
        for inventory, norm, state_fn, outgoing in (
            ("attention", self.ln_attn, self.head_states, "o"),
            ("mlp", self.ln_mlp, self.channel_states, "down"),
        ):
            states = state_fn(norm(x))  # example, atom, token, feature(1)
            if arm == inventory and capture is not None:
                capture.append(states)
            if fused:
                contribution = F.linear(states.squeeze(-1).transpose(1, 2), self.weights[outgoing])
            else:
                writes = states * self.weights[outgoing].T[None, :, None, :]
                if arm == inventory and gates is not None:
                    writes = writes * gates[None, :, None, None]
                contribution = writes.sum(1)
            x = x + contribution
        return x


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block(0), Block(1)])
        self.final_norm = nn.LayerNorm(4, eps=1e-5, dtype=torch.float64)
        self.readout = _parameter(draw("weights/readout", (4, 4)) / 2)
        self.requires_grad_(False)
        self.eval()

    def forward(self, x, *, arm=None, gates=None, capture=None, fused=False):
        if arm is not None and arm not in ARMS:
            raise ValueError("unregistered E2 inventory")
        if fused and gates is not None:
            raise ValueError("fused reference uses direct parameter ablation")
        for index, block in enumerate(self.blocks):
            x = block(x, arm=arm if index == 0 else None, gates=gates, capture=capture, fused=fused)
        return F.linear(self.final_norm(x[:, -1]), self.readout)


@dataclass
class Case:
    arm: str
    relation: str
    source: Transformer
    target: Transformer

    @property
    def case_id(self):
        return f"{self.arm}/{self.relation}"


def zero_writes(model, arm, slots):
    result = copy.deepcopy(model)
    result.blocks[0].weights["down" if arm == "mlp" else "o"][:, list(slots)] = 0
    return result


def gated(model, x, arm, slots):
    gates = torch.ones(4, dtype=torch.float64)
    gates[list(slots)] = 0
    return model(x, arm=arm, gates=gates)


def representations(model, x, arm):
    capture = []
    with torch.no_grad():
        model(x, arm=arm, capture=capture)
    return capture[0].transpose(0, 1).reshape(4, -1, 1)


def first_order_effects(model, x, arm):
    gates = torch.ones(4, dtype=torch.float64)
    return torch.stack(
        [
            torch.autograd.functional.jvp(
                lambda g: model(x, arm=arm, gates=g), gates, direction, strict=True
            )[1].detach()
            for direction in torch.eye(4, dtype=torch.float64)
        ]
    )


def parameter_scores(case):
    left, right = case.source.blocks[0], case.target.blocks[0]
    scores = []
    for slot in range(4):
        groups = []
        for block in (left, right):
            if case.arm == "mlp":
                groups.append(
                    torch.cat(
                        [
                            block.weights["up"][slot],
                            block.up_bias[slot : slot + 1],
                            block.weights["down"][:, slot],
                        ]
                    )
                )
            else:
                groups.append(
                    torch.cat(
                        [
                            *(block.weights[name][slot] for name in ("q", "k", "v")),
                            block.weights["o"][:, slot],
                        ]
                    )
                )
        scores.append(float(torch.linalg.vector_norm(groups[1] - groups[0])))
    return scores
