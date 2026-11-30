"""Model-side runtime for the rollback experiment: native diff energies and exact interventions.

Atom write semantics are those of the ActDiff effect-bank runtime
(``model_effect_runtime._activation_removal_hook``):

* MLP channel c at layer l: raw write ``h_c * W_down[:, c]`` (``h`` = down_proj input);
* attention head h at layer l: raw write ``W_o[:, head_h] @ z_h`` (``z`` = o_proj input);
* OLMo (post-norm) scales the raw write by the natural-pass RMSNorm factor
  ``gamma * rsqrt(mean(raw_total^2) + eps)`` of the norm that follows the operator;
  Llama writes are unscaled.

WeightDiff reversion copies Base parameter elements into SFT tensors (tensor-element
union of the selected row/column masks, exactly once) and restores them afterwards.
ActDiff patching replaces, in one simultaneous SFT forward, every selected SFT write
by the Base write captured on the same collated batch (identical token IDs, positions,
and attention mask).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.utils.hooks import RemovableHandle

from functional_correspondence.model_effect_runtime import _runtime_layers


def _rms_inverse(norm: nn.Module, raw_total: torch.Tensor) -> torch.Tensor:
    eps = getattr(norm, "variance_epsilon", None)
    if not isinstance(eps, float):
        raise ValueError("E6_OLMO_RMSNORM_INCOMPATIBLE")
    return torch.rsqrt(torch.mean(raw_total.float() * raw_total.float(), dim=-1, keepdim=True) + eps)


def _gamma(norm: nn.Module) -> torch.Tensor:
    gamma = getattr(norm, "weight", None)
    if not isinstance(gamma, torch.Tensor):
        raise ValueError("E6_OLMO_RMSNORM_INCOMPATIBLE")
    return gamma


@dataclass
class _LayerCapture:
    h: torch.Tensor | None = None  # down_proj input (selected channels or all)
    z: torch.Tensor | None = None  # o_proj input (selected head columns or all)
    r_mlp: torch.Tensor | None = None  # OLMo rsqrt factor after MLP, [B,T,1] f32
    r_attn: torch.Tensor | None = None  # OLMo rsqrt factor after attention


@dataclass
class LayerSelection:
    """Selected native coordinates at one layer (sorted, unique)."""

    channels: torch.Tensor  # long
    heads: torch.Tensor  # long
    head_columns: torch.Tensor  # long, expanded head_dim columns


def layer_selections(
    atoms: Sequence[tuple[int, str, int]], *, head_dim: int, device: torch.device
) -> dict[int, LayerSelection]:
    by_layer: dict[int, tuple[set[int], set[int]]] = {}
    for layer, atom_class, coordinate in atoms:
        channels, heads = by_layer.setdefault(int(layer), (set(), set()))
        if atom_class == "mlp_channel":
            channels.add(int(coordinate))
        elif atom_class == "attention_head":
            heads.add(int(coordinate))
        else:
            raise ValueError("E6_UNKNOWN_ACTIVATION_CLASS")
    result: dict[int, LayerSelection] = {}
    for layer, (channels, heads) in sorted(by_layer.items()):
        head_list = sorted(heads)
        columns = [h * head_dim + k for h in head_list for k in range(head_dim)]
        result[layer] = LayerSelection(
            torch.tensor(sorted(channels), dtype=torch.long, device=device),
            torch.tensor(head_list, dtype=torch.long, device=device),
            torch.tensor(columns, dtype=torch.long, device=device),
        )
    return result


class NaturalCapture:
    """Capture the natural pieces needed to rebuild atom writes at every layer.

    With ``selections`` given, only selected channel/head columns are stored.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        schema_family: str,
        selections: Mapping[int, LayerSelection] | None = None,
        store_device: torch.device | None = None,
    ) -> None:
        self.layers = _runtime_layers(model)
        self.store_device = store_device
        self.schema = schema_family
        self.selections = selections
        self.state: dict[int, _LayerCapture] = {}
        self._handles: list[RemovableHandle] = []

    def _store(self, value: torch.Tensor) -> torch.Tensor:
        return value if self.store_device is None else value.to(self.store_device)

    def _wanted(self, layer: int) -> bool:
        return self.selections is None or layer in self.selections

    def __enter__(self) -> NaturalCapture:
        for index, block in enumerate(self.layers):
            if not self._wanted(index):
                continue
            state = self.state.setdefault(index, _LayerCapture())
            selection = None if self.selections is None else self.selections[index]

            def down_pre(_m, inputs, state=state, selection=selection):
                value = inputs[0]
                state.h = self._store(
                    value.detach()
                    if selection is None
                    else value.detach().index_select(-1, selection.channels)
                )

            def o_pre(_m, inputs, state=state, selection=selection):
                value = inputs[0]
                state.z = self._store(
                    value.detach()
                    if selection is None
                    else value.detach().index_select(-1, selection.head_columns)
                )

            self._handles.append(block.mlp.down_proj.register_forward_pre_hook(down_pre))
            self._handles.append(block.self_attn.o_proj.register_forward_pre_hook(o_pre))
            if self.schema == "olmo":

                def attn_norm_pre(module, inputs, state=state):
                    state.r_attn = self._store(_rms_inverse(module, inputs[0]).detach())

                def mlp_norm_pre(module, inputs, state=state):
                    state.r_mlp = self._store(_rms_inverse(module, inputs[0]).detach())

                self._handles.append(
                    block.post_attention_layernorm.register_forward_pre_hook(attn_norm_pre)
                )
                self._handles.append(
                    block.post_feedforward_layernorm.register_forward_pre_hook(mlp_norm_pre)
                )
        return self

    def __exit__(self, *_exc: object) -> None:
        for handle in reversed(self._handles):
            handle.remove()
        self._handles.clear()


# --------------------------------------------------------------------------- D^A energies


@dataclass
class EnergyAccumulator:
    """Float64 sums over items of per-item token means of ||a1||^2, ||a0||^2, ||a1-a0||^2."""

    count: int
    base: np.ndarray = field(init=False)
    sft: np.ndarray = field(init=False)
    diff: np.ndarray = field(init=False)
    items: int = 0

    def __post_init__(self) -> None:
        self.base = np.zeros(self.count, dtype=np.float64)
        self.sft = np.zeros(self.count, dtype=np.float64)
        self.diff = np.zeros(self.count, dtype=np.float64)


class ActivationEnergyHooks:
    """SFT-side hooks computing per-atom D^A energies against a captured Base batch.

    Atom order within a layer follows ``enumerate_native_activation_atoms``: all MLP
    channels, then all attention heads.  Energies are computed in float64 per token,
    averaged over each item's valid tokens, and summed over items.
    """

    def __init__(
        self,
        base_model: nn.Module,
        sft_model: nn.Module,
        *,
        schema_family: str,
        base_capture: NaturalCapture,
        lengths: Sequence[int],
        layer_offsets: Sequence[int],
        accumulator: EnergyAccumulator,
        constants: dict[int, dict[str, torch.Tensor]] | None = None,
    ) -> None:
        self.base_layers = _runtime_layers(base_model)
        self.sft_layers = _runtime_layers(sft_model)
        self.schema = schema_family
        self.base = base_capture
        self.lengths = list(lengths)
        self.offsets = list(layer_offsets)
        self.acc = accumulator
        self.sft_capture = NaturalCapture(sft_model, schema_family=schema_family)
        self._handles: list[RemovableHandle] = []
        # Weight-only per-layer constants; may be shared across batches by the caller.
        self._constants: dict[int, dict[str, torch.Tensor]] = {} if constants is None else constants

    def _layer_constants(self, index: int) -> dict[str, torch.Tensor]:
        cached = self._constants.get(index)
        if cached is not None:
            return cached
        b0, b1 = self.base_layers[index], self.sft_layers[index]
        dev = b1.mlp.down_proj.weight.device
        W0 = b0.mlp.down_proj.weight.detach().to(dev).double()
        W1 = b1.mlp.down_proj.weight.detach().double()
        O0 = b0.self_attn.o_proj.weight.detach().to(dev).double()
        O1 = b1.self_attn.o_proj.weight.detach().double()
        if self.schema == "olmo":
            gm0 = _gamma(b0.post_feedforward_layernorm).detach().to(dev).double()
            gm1 = _gamma(b1.post_feedforward_layernorm).detach().double()
            ga0 = _gamma(b0.post_attention_layernorm).detach().to(dev).double()
            ga1 = _gamma(b1.post_attention_layernorm).detach().double()
        else:
            gm0 = gm1 = torch.ones(W0.shape[0], dtype=torch.float64, device=W0.device)
            ga0 = ga1 = torch.ones(O0.shape[0], dtype=torch.float64, device=O0.device)
        heads = b1.self_attn.config.num_attention_heads
        head_dim = b1.self_attn.head_dim
        # MLP: per-channel constants sum_d (g_d W_dc)(g'_d W'_dc)
        g11 = ((gm1[:, None] * W1) ** 2).sum(0)
        g00 = ((gm0[:, None] * W0) ** 2).sum(0)
        g10 = ((gm1[:, None] * W1) * (gm0[:, None] * W0)).sum(0)
        # Attention: per-head Gram blocks O_h^T diag(g g') O_h'
        A1 = (ga1[:, None] * O1).reshape(O1.shape[0], heads, head_dim)
        A0 = (ga0[:, None] * O0).reshape(O0.shape[0], heads, head_dim)
        G11 = torch.einsum("dhk,dhl->hkl", A1, A1)
        G00 = torch.einsum("dhk,dhl->hkl", A0, A0)
        G10 = torch.einsum("dhk,dhl->hkl", A1, A0)
        cached = {
            "g11": g11, "g00": g00, "g10": g10, "G11": G11, "G00": G00, "G10": G10,
            "heads": torch.tensor(heads), "head_dim": torch.tensor(head_dim),
        }
        self._constants[index] = cached
        return cached

    def _consume(self, index: int) -> None:
        s1 = self.sft_capture.state[index]
        s0 = self.base.state[index]
        c = self._layer_constants(index)
        heads, head_dim = int(c["heads"]), int(c["head_dim"])
        channels = c["g11"].shape[0]
        offset = self.offsets[index]
        for b, length in enumerate(self.lengths):
            h1 = s1.h[b, :length].double()
            h0 = s0.h[b, :length].to(h1.device).double()
            z1 = s1.z[b, :length].double().reshape(length, heads, head_dim)
            z0 = s0.z[b, :length].to(z1.device).double().reshape(length, heads, head_dim)
            if self.schema == "olmo":
                rm1 = s1.r_mlp[b, :length].double()
                rm0 = s0.r_mlp[b, :length].to(rm1.device).double()
                ra1 = s1.r_attn[b, :length].double()
                ra0 = s0.r_attn[b, :length].to(ra1.device).double()
            else:
                rm1 = rm0 = ra1 = ra0 = torch.ones((length, 1), dtype=torch.float64, device=h1.device)
            u1 = h1 * rm1
            u0 = h0 * rm0
            e1 = (u1 * u1 * c["g11"]).mean(0)
            e0 = (u0 * u0 * c["g00"]).mean(0)
            x10 = (u1 * u0 * c["g10"]).mean(0)
            mlp_diff = (e1 + e0 - 2.0 * x10).clamp_min(0.0)
            q1 = z1 * ra1[:, :, None]
            q0 = z0 * ra0[:, :, None]
            a11 = torch.einsum("thk,hkl,thl->th", q1, c["G11"], q1).mean(0)
            a00 = torch.einsum("thk,hkl,thl->th", q0, c["G00"], q0).mean(0)
            a10 = torch.einsum("thk,hkl,thl->th", q1, c["G10"], q0).mean(0)
            head_diff = (a11 + a00 - 2.0 * a10).clamp_min(0.0)
            sl_m = slice(offset, offset + channels)
            sl_h = slice(offset + channels, offset + channels + heads)
            self.acc.sft[sl_m] += e1.cpu().numpy()
            self.acc.base[sl_m] += e0.cpu().numpy()
            self.acc.diff[sl_m] += mlp_diff.cpu().numpy()
            self.acc.sft[sl_h] += a11.cpu().numpy()
            self.acc.base[sl_h] += a00.cpu().numpy()
            self.acc.diff[sl_h] += head_diff.cpu().numpy()
        # free memory eagerly
        s0.h = s0.z = s0.r_mlp = s0.r_attn = None
        s1.h = s1.z = s1.r_mlp = s1.r_attn = None

    def __enter__(self) -> ActivationEnergyHooks:
        self.sft_capture.__enter__()
        for index, block in enumerate(self.sft_layers):

            def done(_m, _i, _o, index=index):
                self._consume(index)

            self._handles.append(block.register_forward_hook(done))
        return self

    def __exit__(self, *_exc: object) -> None:
        for handle in reversed(self._handles):
            handle.remove()
        self._handles.clear()
        self.sft_capture.__exit__()
        self.acc.items += len(self.lengths)


# ----------------------------------------------------------------- ActDiff Base-write patch


class ActivationBasePatch:
    """Replace selected SFT writes by Base writes from a NaturalCapture of the same batch."""

    def __init__(
        self,
        base_model: nn.Module,
        sft_model: nn.Module,
        *,
        schema_family: str,
        selections: Mapping[int, LayerSelection],
        base_capture: NaturalCapture,
    ) -> None:
        self.base_layers = _runtime_layers(base_model)
        self.sft_layers = _runtime_layers(sft_model)
        self.schema = schema_family
        self.selections = selections
        self.base = base_capture
        self._handles: list[RemovableHandle] = []
        self._current: dict[int, dict[str, torch.Tensor]] = {}
        self._weights: dict[int, dict[str, torch.Tensor]] = {}
        for index, selection in selections.items():
            b0, b1 = self.base_layers[index], self.sft_layers[index]
            d0 = b0.mlp.down_proj.weight.device
            entry = {
                "W0": b0.mlp.down_proj.weight.detach().index_select(1, selection.channels.to(d0)),
                "W1": b1.mlp.down_proj.weight.detach().index_select(1, selection.channels),
                "O0": b0.self_attn.o_proj.weight.detach().index_select(1, selection.head_columns.to(d0)),
                "O1": b1.self_attn.o_proj.weight.detach().index_select(1, selection.head_columns),
            }
            if schema_family == "olmo":
                entry["gm0"] = _gamma(b0.post_feedforward_layernorm).detach().float()
                entry["gm1"] = _gamma(b1.post_feedforward_layernorm).detach().float()
                entry["ga0"] = _gamma(b0.post_attention_layernorm).detach().float()
                entry["ga1"] = _gamma(b1.post_attention_layernorm).detach().float()
            self._weights[index] = {k: v.to(b1.mlp.down_proj.weight.device) for k, v in entry.items()}

    def _raw(self, values: torch.Tensor | None, weight: torch.Tensor) -> torch.Tensor | None:
        if values is None or weight.shape[1] == 0:
            return None
        return torch.nn.functional.linear(values.to(weight.device), weight)

    def __enter__(self) -> ActivationBasePatch:
        for index, selection in self.selections.items():
            block = self.sft_layers[index]
            current = self._current.setdefault(index, {})
            weights = self._weights[index]
            base_state = self.base.state[index]

            def down_pre(_m, inputs, current=current, selection=selection):
                current["h"] = inputs[0].index_select(-1, selection.channels)

            def o_pre(_m, inputs, current=current, selection=selection):
                current["z"] = inputs[0].index_select(-1, selection.head_columns)

            self._handles.append(block.mlp.down_proj.register_forward_pre_hook(down_pre))
            self._handles.append(block.self_attn.o_proj.register_forward_pre_hook(o_pre))
            has_mlp = selection.channels.numel() > 0
            has_attn = selection.head_columns.numel() > 0
            if self.schema == "llama":

                def down_out(_m, _i, output, current=current, weights=weights, base_state=base_state):
                    raw1 = self._raw(current.pop("h"), weights["W1"])
                    raw0 = self._raw(base_state.h, weights["W0"])
                    return output + (raw0 - raw1).to(output.dtype)

                def o_out(_m, _i, output, current=current, weights=weights, base_state=base_state):
                    raw1 = self._raw(current.pop("z"), weights["O1"])
                    raw0 = self._raw(base_state.z, weights["O0"])
                    return output + (raw0 - raw1).to(output.dtype)

                if has_mlp:
                    self._handles.append(block.mlp.down_proj.register_forward_hook(down_out))
                if has_attn:
                    self._handles.append(block.self_attn.o_proj.register_forward_hook(o_out))
            else:

                def mlp_norm(module, inputs, output, current=current, weights=weights, base_state=base_state):
                    r1 = _rms_inverse(module, inputs[0])
                    raw1 = self._raw(current.pop("h"), weights["W1"]).float() * (weights["gm1"] * r1)
                    raw0 = self._raw(base_state.h, weights["W0"]).float() * (
                        weights["gm0"] * base_state.r_mlp.to(r1.device)
                    )
                    return output + (raw0 - raw1).to(output.dtype)

                def attn_norm(module, inputs, output, current=current, weights=weights, base_state=base_state):
                    r1 = _rms_inverse(module, inputs[0])
                    raw1 = self._raw(current.pop("z"), weights["O1"]).float() * (weights["ga1"] * r1)
                    raw0 = self._raw(base_state.z, weights["O0"]).float() * (
                        weights["ga0"] * base_state.r_attn.to(r1.device)
                    )
                    return output + (raw0 - raw1).to(output.dtype)

                if has_mlp:
                    self._handles.append(
                        block.post_feedforward_layernorm.register_forward_hook(mlp_norm)
                    )
                if has_attn:
                    self._handles.append(
                        block.post_attention_layernorm.register_forward_hook(attn_norm)
                    )
        return self

    def __exit__(self, *_exc: object) -> None:
        for handle in reversed(self._handles):
            handle.remove()
        self._handles.clear()
        self._current.clear()


# -------------------------------------------------------------- WeightDiff Base reversion


@contextmanager
def weight_base_reversion(
    base_model: nn.Module,
    sft_model: nn.Module,
    masks: Mapping[str, tuple[Sequence[int], Sequence[int]]],
) -> Iterator[dict[str, int]]:
    """W1[S] <- W0[S] for the tensor-element union of rows R and columns C; restore after.

    ``masks`` maps parameter name -> (rows, columns).  Only the touched row/column
    blocks of the SFT tensor are saved (on its device), so the memory overhead is the
    intervention size, not the model size.  Base may live on another device.
    Yields realized union element counts.
    """

    base_params = dict(base_model.named_parameters())
    sft_params = dict(sft_model.named_parameters())
    saved: dict[str, tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]] = {}
    counts: dict[str, int] = {}
    try:
        with torch.no_grad():
            for name, (rows, cols) in masks.items():
                target = sft_params[name]
                source = base_params[name]
                if target.shape != source.shape or target.ndim != 2:
                    raise ValueError("E6_WEIGHT_REVERSION_SHAPE_MISMATCH")
                r = torch.tensor(sorted(set(rows)), dtype=torch.long, device=target.device) if rows else None
                c = torch.tensor(sorted(set(cols)), dtype=torch.long, device=target.device) if cols else None
                saved[name] = (
                    r,
                    None if r is None else target.index_select(0, r).clone(),
                    c,
                    None if c is None else target.index_select(1, c).clone(),
                )
                if r is not None:
                    target.index_copy_(0, r, source.index_select(0, r.to(source.device)).to(target.device))
                if c is not None:
                    target.index_copy_(1, c, source.index_select(1, c.to(source.device)).to(target.device))
                n_r = 0 if r is None else int(r.numel())
                n_c = 0 if c is None else int(c.numel())
                counts[name] = n_r * target.shape[1] + n_c * target.shape[0] - n_r * n_c
        yield counts
    finally:
        with torch.no_grad():
            for name, (r, row_block, c, col_block) in saved.items():
                target = sft_params[name]
                if c is not None:
                    target.index_copy_(1, c, col_block)
                if r is not None:
                    target.index_copy_(0, r, row_block)
        for name, (r, row_block, c, col_block) in saved.items():
            target = sft_params[name]
            if (r is not None and not torch.equal(target.index_select(0, r), row_block)) or (
                c is not None and not torch.equal(target.index_select(1, c), col_block)
            ):
                raise RuntimeError("E6_WEIGHT_RESTORE_FAILED")


def weight_group_statistics(
    base_model: nn.Module,
    sft_model: nn.Module,
    *,
    slices: Sequence[object],
    members: np.ndarray,
) -> dict[str, np.ndarray]:
    """Float64 per-group ||W1_g||^2, ||W0_g||^2, ||W1_g - W0_g||^2 over native slices."""

    base_params = dict(base_model.named_parameters())
    sft_params = dict(sft_model.named_parameters())
    fine = len(slices)
    w1 = np.zeros(fine, dtype=np.float64)
    w0 = np.zeros(fine, dtype=np.float64)
    dw = np.zeros(fine, dtype=np.float64)
    by_param: dict[tuple[str, str], list[int]] = {}
    for index, atom in enumerate(slices):
        by_param.setdefault((atom.parameter_name, atom.axis), []).append(index)  # type: ignore[attr-defined]
    with torch.no_grad():
        for (name, axis), indices in by_param.items():
            a1 = sft_params[name].detach().double()
            a0 = base_params[name].detach().double().to(a1.device)
            dim = 1 if axis == "output" else 0
            s1 = (a1 * a1).sum(dim).cpu().numpy()
            s0 = (a0 * a0).sum(dim).cpu().numpy()
            sd = ((a1 - a0) ** 2).sum(dim).cpu().numpy()
            coords = np.array([slices[i].coordinate for i in indices], dtype=np.int64)  # type: ignore[attr-defined]
            w1[indices] = s1[coords]
            w0[indices] = s0[coords]
            dw[indices] = sd[coords]
            del a1, a0
    return {
        "sft_energy": w1[members].sum(axis=1),
        "base_energy": w0[members].sum(axis=1),
        "difference_energy": dw[members].sum(axis=1),
    }
