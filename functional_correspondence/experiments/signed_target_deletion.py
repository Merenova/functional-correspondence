"""Analytic-deletion variant of the signed-target constructions.

Reuses the native units, scores, role geometry and allocator of ``signed_target_transformer``.
Only deletion's materialization, input panels and ground-truth verification differ.
"""

from __future__ import annotations


from torch.nn import functional as F

from functional_correspondence.experiments import signed_target_transformer as native


class LinearReadoutTransformer(native.Transformer):
    """All native modules retained; the registered output bypasses final LN."""

    def forward(self, x, *, arm=None, gates=None, capture=None, fused=False):
        if arm is not None and arm not in native.ARMS:
            raise ValueError("unregistered E2 inventory")
        if fused and gates is not None:
            raise ValueError("fused reference uses direct parameter ablation")
        for index, block in enumerate(self.blocks):
            x = block(x, arm=arm if index == 0 else None, gates=gates, capture=capture, fused=fused)
        return F.linear(x[:, -1], self.readout)
