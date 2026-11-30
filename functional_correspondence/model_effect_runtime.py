"""Minimal HF scalar-effect producer with stable FP32 effect extraction."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Literal

import torch
from torch import nn
from torch.utils.hooks import RemovableHandle

from functional_correspondence.atoms.native import (
    NativeActivationAtom,
    NativeWeightSlice,
    enumerate_native_activation_atoms,
    enumerate_native_weight_slices,
)
from functional_correspondence.execution_contract import model_execution_contract
from functional_correspondence.inputs import canonical_byte_intervals, validate_common_manifest
from functional_correspondence.lenses import predictive_objective

SchemaFamily = Literal["olmo", "llama"]


@dataclass(frozen=True, slots=True)
class LensItemTensors:
    """One tokenized, frozen item with its registered scalar objective span."""

    input_ids: torch.Tensor
    scored_positions: torch.Tensor
    scored_target_bytes: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.input_ids, torch.Tensor)
            or self.input_ids.dtype is not torch.long
            or self.input_ids.ndim != 2
            or self.input_ids.shape[0] != 1
            or self.input_ids.shape[1] < 2
        ):
            raise ValueError("model effects require one nonempty [1, token] LongTensor item")
        if (
            not isinstance(self.scored_positions, torch.Tensor)
            or self.scored_positions.dtype is not torch.long
            or self.scored_positions.ndim != 1
            or self.scored_positions.numel() == 0
            or bool(torch.any(self.scored_positions < 0))
            or bool(torch.any(self.scored_positions >= self.input_ids.shape[1] - 1))
        ):
            raise ValueError("model effects require nonempty valid scored prediction positions")
        if type(self.scored_target_bytes) is not int or self.scored_target_bytes <= 0:
            raise ValueError("model effects require a positive canonical scored-byte denominator")


@dataclass(frozen=True, slots=True)
class EffectObservation:
    """One streamed first-order scalar effect; write energy is ActDiff-only."""

    causal_level: Literal["weight", "activation"]
    atom_id: str
    effect: torch.Tensor
    representation_energy: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class FirstOrderItemEffects:
    """Native-order float32 first-order effects from one model pass."""

    objective: torch.Tensor
    weight_atom_ids: tuple[str, ...]
    weight_effects: torch.Tensor
    activation_atom_ids: tuple[str, ...]
    activation_effects: torch.Tensor
    activation_representation_energy: torch.Tensor


@dataclass(frozen=True, slots=True)
class _BatchedLensItems:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    scored_mask: torch.Tensor
    scored_target_bytes: torch.Tensor
    lengths: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ItemBatchParityDiagnostic:
    """The unchanged batch comparison rendered as a reportable parity record."""

    check: Literal["first_order", "exact_full_dose"]
    status: Literal["PASS", "FAIL"]
    evidence: tuple[str, ...]

    @property
    def blocks_execution(self) -> bool:
        """Nonfinite values and invalid identities remain scientific/runtime failures."""

        return any(
            "nonfinite" in detail
            or "invalid_shape_or_dtype" in detail
            or detail.endswith("identity")
            for detail in self.evidence
        )


@dataclass(frozen=True, slots=True)
class LoadedEndpoint:
    endpoint_id: str
    schema_family: SchemaFamily
    model: nn.Module
    tokenizer: object
    input_device: torch.device = torch.device("cpu")


@dataclass(frozen=True, slots=True)
class EndpointPlacement:
    """The one direct placement policy used by real endpoint loads."""

    input_device: torch.device
    device_map: dict[str, int | str] | None

    @property
    def is_hybrid(self) -> bool:
        return self.device_map is not None


class EndpointPlacementUnavailable(RuntimeError):
    """A required float32 placement cannot be built on the visible hardware."""


_GPU_STATIC_FRACTION = 0.80


def _schema_family(runtime_class: str) -> SchemaFamily:
    if "Olmo2" in runtime_class or "Olmo3" in runtime_class:
        return "olmo"
    # Llama and Qwen2/Qwen2.5 share the pre-norm residual structure: the MLP
    # output and attention output[0] are the residual writes, no post-norm
    # rescaling.  Qwen2's q/k/v biases do not touch the write (o_proj is
    # bias-free), so the "llama" capture and patch hooks apply verbatim.
    # Match Qwen2 by its module path, not its class name: Qwen2MoE (modeling_qwen2_moe) and
    # the Qwen2-VL families (modeling_qwen2_vl, modeling_qwen2_5_vl) carry "Qwen2" in the
    # class name but not this residual structure, and must not be admitted here.
    if "Llama" in runtime_class or "modeling_qwen2." in runtime_class:
        return "llama"
    raise ValueError("frozen endpoint runtime class is not a registered OLMo/Llama/Qwen2 schema")


def load_frozen_hf_endpoint(
    config_path: Path, endpoint_id: str, *, device: torch.device
) -> LoadedEndpoint:
    """Load exactly one endpoint declared by the validated common manifest."""

    manifest = validate_common_manifest_from_config(config_path)
    endpoint = next(
        (candidate for candidate in manifest.endpoints if candidate.endpoint_id == endpoint_id),
        None,
    )
    if endpoint is None:
        raise ValueError("requested endpoint is absent from the frozen common manifest")
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        execution = model_execution_contract()
        tokenizer = AutoTokenizer.from_pretrained(endpoint.repository, revision=endpoint.revision)
        model = AutoModelForCausalLM.from_pretrained(
            endpoint.repository,
            revision=endpoint.revision,
            dtype=execution.model_dtype,
            attn_implementation=execution.attention_backend,
            low_cpu_mem_usage=True,
        ).eval()
    except OSError as error:
        raise RuntimeError(f"BLOCKED_ENDPOINT_ACCESS: {endpoint_id}") from error
    try:
        placement = _place_endpoint(
            model, requested_device=device, dtype=execution.model_dtype
        )
    except EndpointPlacementUnavailable:
        raise
    except RuntimeError as error:
        if "out of memory" in str(error).lower():
            raise EndpointPlacementUnavailable("BLOCKED_E3_MULTI_DEVICE_PLACEMENT") from error
        raise
    _require_supported_model(model)
    model._lens_input_device = placement.input_device  # type: ignore[attr-defined]
    model._lens_endpoint_id = endpoint_id  # type: ignore[attr-defined]
    return LoadedEndpoint(
        endpoint_id,
        _schema_family(endpoint.runtime_class),
        model,
        tokenizer,
        placement.input_device,
    )


def validate_common_manifest_from_config(config_path: Path):
    """Read the one frozen manifest path; no secondary model registry is introduced."""

    import yaml

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    try:
        manifest_path = Path(config["datasets"]["final_common_manifest"]["path"])
    except (KeyError, TypeError) as error:
        raise ValueError("scientific config lacks final common manifest") from error
    return validate_common_manifest(manifest_path, config_path)


def _named_layer_container(model: nn.Module) -> tuple[str, tuple[nn.Module, ...]]:
    """Return the canonical decoder-layer container and its registered path."""

    candidates = (
        ("model.layers", getattr(getattr(model, "model", None), "layers", None)),
        ("layers", getattr(model, "layers", None)),
        (
            "language_model.model.layers",
            getattr(getattr(getattr(model, "language_model", None), "model", None), "layers", None),
        ),
    )
    for path, layers in candidates:
        if (
            isinstance(layers, (nn.ModuleList, list, tuple))
            and layers
            and all(isinstance(layer, nn.Module) for layer in layers)
        ):
            return path, tuple(layers)
    raise EndpointPlacementUnavailable("BLOCKED_E3_MULTI_DEVICE_PLACEMENT")


def _embedding_path(model: nn.Module) -> str:
    candidates = (
        ("model.embed_tokens", getattr(getattr(model, "model", None), "embed_tokens", None)),
        ("model.embed", getattr(getattr(model, "model", None), "embed", None)),
        ("embed_tokens", getattr(model, "embed_tokens", None)),
        ("embed", getattr(model, "embed", None)),
    )
    for path, module in candidates:
        if isinstance(module, nn.Module):
            return path
    raise EndpointPlacementUnavailable("BLOCKED_E3_MULTI_DEVICE_PLACEMENT")


def _module_bytes(module: nn.Module) -> int:
    return sum(
        parameter.numel() * parameter.element_size()
        for parameter in module.parameters(recurse=True)
    )


def _gpu_static_budget(device_index: int) -> int:
    try:
        return int(
            torch.cuda.get_device_properties(device_index).total_memory * _GPU_STATIC_FRACTION
        )
    except (AssertionError, RuntimeError) as error:
        raise EndpointPlacementUnavailable("BLOCKED_E3_MULTI_DEVICE_PLACEMENT") from error


def _hybrid_device_map(
    model: nn.Module,
    *,
    first_device: int,
    second_device: int | None,
    gpu_budget_bytes: int,
) -> dict[str, int | str]:
    """Place contiguous decoder layers on available GPUs, leaving the suffix on CPU.

    This is intentionally one policy, not an auto-tuned scheduler.  CPU is a
    valid final tier on this host; Accelerate supplies only the module-boundary
    tensor moves required for the fixed model forward.
    """

    if gpu_budget_bytes <= 0:
        raise ValueError("hybrid placement requires a positive GPU static budget")
    layer_path, layers = _named_layer_container(model)
    embed_path = _embedding_path(model)
    mapping: dict[str, int | str] = {embed_path: first_device}
    used = [_module_bytes(model.get_submodule(embed_path)), 0]
    current = 0
    for index, layer in enumerate(layers):
        size = _module_bytes(layer)
        if current == 0 and used[0] + size > gpu_budget_bytes:
            current = 1
        if current == 1:
            if second_device is None or used[1] + size > gpu_budget_bytes:
                mapping[f"{layer_path}.{index}"] = "cpu"
                continue
            mapping[f"{layer_path}.{index}"] = second_device
            used[1] += size
            continue
        mapping[f"{layer_path}.{index}"] = first_device
        used[0] += size
    # ``dispatch_model`` needs every parameter covered, but mapping the root
    # module to CPU would offload its GPU children before their hooks attach.
    # Assign only the otherwise-uncovered parameter parents to CPU.
    for parameter_name, _parameter in model.named_parameters():
        if any(parameter_name.startswith(prefix + ".") for prefix in mapping):
            continue
        parent, _separator, _leaf = parameter_name.rpartition(".")
        if not parent:
            raise EndpointPlacementUnavailable("BLOCKED_E3_MULTI_DEVICE_PLACEMENT")
        mapping[parent] = "cpu"
    for buffer_name, _buffer in model.named_buffers():
        if any(buffer_name.startswith(prefix + ".") for prefix in mapping):
            continue
        parent, _separator, _leaf = buffer_name.rpartition(".")
        if not parent:
            raise EndpointPlacementUnavailable("BLOCKED_E3_MULTI_DEVICE_PLACEMENT")
        # Root-level helpers such as rotary embeddings run before decoder
        # blocks, alongside the embedding output on the first GPU.
        mapping[parent] = first_device
    return mapping


def _placement_for_model(model: nn.Module, *, requested_device: torch.device) -> EndpointPlacement:
    """Choose direct single-GPU or fixed GPU-to-CPU placement mechanically."""

    if requested_device.type != "cuda":
        return EndpointPlacement(requested_device, None)
    if not torch.cuda.is_available():
        raise EndpointPlacementUnavailable("BLOCKED_E3_DEVICE_UNAVAILABLE")
    index = requested_device.index if requested_device.index is not None else 0
    one_budget = _gpu_static_budget(index)
    total = _module_bytes(model)
    if total <= one_budget:
        return EndpointPlacement(torch.device(f"cuda:{index}"), None)
    second = next(
        (candidate for candidate in range(torch.cuda.device_count()) if candidate != index), None
    )
    budget = one_budget if second is None else min(one_budget, _gpu_static_budget(second))
    return EndpointPlacement(
        torch.device(f"cuda:{index}"),
        _hybrid_device_map(
            model,
            first_device=index,
            second_device=second,
            gpu_budget_bytes=budget,
        ),
    )


def _place_endpoint(
    model: nn.Module, *, requested_device: torch.device, dtype: torch.dtype
) -> EndpointPlacement:
    """Apply the fixed placement in the resolved operational model dtype."""

    if dtype not in {torch.float32, torch.bfloat16}:
        raise ValueError("endpoint placement requires float32 or bfloat16")

    placement = _placement_for_model(model, requested_device=requested_device)
    if placement.device_map is None:
        model.to(device=placement.input_device, dtype=dtype)
        return placement
    _apply_hybrid_module_placement(model, placement, dtype=dtype)
    return placement


def _move_nested_to_device(value: object, device: torch.device) -> object:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(_move_nested_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [_move_nested_to_device(item, device) for item in value]
    if isinstance(value, dict):
        return {key: _move_nested_to_device(item, device) for key, item in value.items()}
    return value


def _module_input_transfer_hook(
    device: torch.device,
) -> Callable[[nn.Module, tuple[object, ...], dict[str, object]], tuple[object, object]]:
    def hook(
        _module: nn.Module, args: tuple[object, ...], kwargs: dict[str, object]
    ) -> tuple[object, object]:
        return _move_nested_to_device(args, device), _move_nested_to_device(kwargs, device)

    return hook


def _apply_hybrid_module_placement(
    model: nn.Module,
    placement: EndpointPlacement,
    *,
    dtype: torch.dtype = torch.float32,
) -> None:
    """Move fixed modules and retain autograd-preserving boundary transfer hooks.

    CPU offload hooks are unsuitable here: they discard gradients for offloaded
    registered weight atoms.  Keeping the CPU suffix resident and explicitly
    moving only module inputs preserves ordinary eager float32 autograd.
    """

    if placement.device_map is None:
        raise ValueError("hybrid module placement requires a device map")
    handles: list[RemovableHandle] = []
    try:
        for path, target in placement.device_map.items():
            module = model.get_submodule(path)
            device = torch.device(f"cuda:{target}" if isinstance(target, int) else target)
            module.to(device=device, dtype=dtype)
            if path != _embedding_path(model):
                handles.append(
                    module.register_forward_pre_hook(
                        _module_input_transfer_hook(device), with_kwargs=True
                    )
                )
    except (AttributeError, RuntimeError, ValueError) as error:
        for handle in reversed(handles):
            handle.remove()
        raise EndpointPlacementUnavailable("BLOCKED_E3_MULTI_DEVICE_PLACEMENT") from error
    # Handles are operational state of the loaded endpoint and must survive
    # the model forward; the endpoint is released after its bank is complete.
    model._lens_placement_handles = handles  # type: ignore[attr-defined]


def _model_input_device(model: nn.Module) -> torch.device:
    configured = getattr(model, "_lens_input_device", None)
    if isinstance(configured, torch.device):
        return configured
    for path in ("model.embed_tokens", "model.embed", "embed_tokens", "embed"):
        try:
            module = model.get_submodule(path)
        except AttributeError:
            continue
        parameter = next(module.parameters(recurse=True), None)
        if isinstance(parameter, torch.Tensor):
            return parameter.device
    parameter = next(model.parameters(), None)
    if not isinstance(parameter, torch.Tensor):
        raise ValueError("registered model has no input device")
    return parameter.device


def tokenized_registered_item(
    tokenizer: object,
    *,
    canonical_utf8: bytes,
    lens: Literal["general", "instruction"],
    assistant_intervals: tuple[tuple[int, int], ...],
    registered_scored_intervals: tuple[tuple[int, int], ...],
    device: torch.device,
) -> LensItemTensors:
    """Reconstruct one frozen lens objective from tokenizer offsets and byte spans."""

    encoded = tokenizer(  # type: ignore[operator]
        canonical_utf8.decode("utf-8"), add_special_tokens=False, return_offsets_mapping=True
    )
    ids = encoded.get("input_ids")
    offsets = encoded.get("offset_mapping")
    if not isinstance(ids, list) or not isinstance(offsets, list) or len(ids) < 2:
        raise ValueError("endpoint tokenizer produced an invalid item")
    intervals = canonical_byte_intervals(
        canonical_utf8, tuple((int(start), int(end)) for start, end in offsets)
    )
    if lens == "general":
        selected_intervals = registered_scored_intervals
        denominator = len(canonical_utf8)
    else:
        selected_intervals = tuple(
            interval
            for interval in intervals
            if any(
                interval[0] < interval_end and interval_start < interval[1]
                for interval_start, interval_end in assistant_intervals
            )
        )
        if selected_intervals != registered_scored_intervals:
            raise ValueError("instruction target span differs from frozen endpoint preflight")
        denominator = sum(end - start for start, end in assistant_intervals)
    positions = torch.tensor(
        [
            index - 1
            for index, interval in enumerate(intervals)
            if index > 0 and interval in selected_intervals
        ],
        dtype=torch.long,
        device=device,
    )
    return LensItemTensors(
        input_ids=torch.tensor([ids], dtype=torch.long, device=device),
        scored_positions=positions,
        scored_target_bytes=denominator,
    )


def _require_float32_model(model: nn.Module) -> None:
    if not isinstance(model, nn.Module):
        raise TypeError("model effect runtime requires a torch module")
    for parameter in model.parameters():
        if parameter.is_floating_point() and parameter.dtype is not torch.float32:
            raise TypeError("registered model effect computation requires float32 parameters")


def _require_supported_model(model: nn.Module) -> torch.dtype:
    """Require one uniform registered execution dtype and return it."""

    if not isinstance(model, nn.Module):
        raise TypeError("model effect runtime requires a torch module")
    dtypes = {
        parameter.dtype for parameter in model.parameters() if parameter.is_floating_point()
    }
    if len(dtypes) != 1 or not dtypes.issubset({torch.float32, torch.bfloat16}):
        raise TypeError("registered model effect computation requires uniform float32/bfloat16")
    return next(iter(dtypes))


def _enable_deterministic_backend() -> None:
    try:
        torch.use_deterministic_algorithms(True)
    except RuntimeError as error:
        raise RuntimeError("BLOCKED_UNSUPPORTED_DETERMINISTIC_BACKEND") from error


def _reraise_deterministic_error(error: RuntimeError) -> None:
    message = str(error).lower()
    markers = (
        "deterministic implementation",
        "deterministic algorithms",
        "nondeterministic",
        "operation is not deterministic",
        "use_deterministic_algorithms(true)",
    )
    if any(marker in message for marker in markers) or (
        "cublas" in message and "deterministic" in message
    ):
        raise RuntimeError("BLOCKED_UNSUPPORTED_DETERMINISTIC_BACKEND") from error
    raise error


def _runtime_layers(model: nn.Module) -> tuple[nn.Module, ...]:
    candidates = (
        getattr(getattr(model, "model", None), "layers", None),
        getattr(model, "layers", None),
        getattr(getattr(getattr(model, "language_model", None), "model", None), "layers", None),
    )
    for layers in candidates:
        if isinstance(layers, (nn.ModuleList, list, tuple)) and all(
            isinstance(layer, nn.Module) for layer in layers
        ):
            return tuple(layers)
    raise ValueError("registered model lacks ordered decoder layers")


def _target_token_log_probabilities(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """Return selected next-token log probabilities without a full log-softmax tensor."""

    predictions = logits[:, :-1, :]
    targets = input_ids[:, 1:].to(logits.device)
    selected = predictions.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return selected - torch.logsumexp(predictions, dim=-1)


def _objective(model: nn.Module, item: LensItemTensors) -> torch.Tensor:
    outputs = model(input_ids=item.input_ids, use_cache=False)
    logits = getattr(outputs, "logits", None)
    if not isinstance(logits, torch.Tensor) or not logits.is_floating_point():
        raise TypeError("registered model output logits must be floating tensors")
    logits = logits.float()
    token_log_probabilities = _target_token_log_probabilities(logits, item.input_ids)
    mask = torch.zeros_like(token_log_probabilities, dtype=torch.bool)
    mask[:, item.scored_positions.to(logits.device)] = True
    return predictive_objective(
        token_log_probabilities, mask, scored_target_bytes=item.scored_target_bytes
    )


def _collate_lens_items(
    items: Sequence[LensItemTensors],
    *,
    device: torch.device,
    pad_to_length: int | None = None,
) -> _BatchedLensItems:
    if not items:
        raise ValueError("per-example batching requires at least one item")
    lengths = tuple(int(item.input_ids.shape[1]) for item in items)
    natural_maximum = max(lengths)
    maximum = natural_maximum if pad_to_length is None else pad_to_length
    if isinstance(maximum, bool) or maximum < natural_maximum:
        raise ValueError("batch padding length must cover every registered item")
    input_ids = torch.zeros((len(items), maximum), dtype=torch.long, device=device)
    attention_mask = torch.zeros_like(input_ids)
    scored_mask = torch.zeros((len(items), maximum - 1), dtype=torch.bool, device=device)
    denominators = torch.empty(len(items), dtype=torch.float32, device=device)
    for index, item in enumerate(items):
        length = lengths[index]
        input_ids[index, :length] = item.input_ids[0].to(device)
        attention_mask[index, :length] = 1
        scored_mask[index, item.scored_positions.to(device)] = True
        denominators[index] = item.scored_target_bytes
    return _BatchedLensItems(
        input_ids,
        attention_mask,
        scored_mask,
        denominators,
        lengths,
    )


def _batched_objectives(model: nn.Module, items: _BatchedLensItems) -> torch.Tensor:
    outputs = model(
        input_ids=items.input_ids,
        attention_mask=items.attention_mask,
        use_cache=False,
    )
    logits = getattr(outputs, "logits", None)
    if not isinstance(logits, torch.Tensor) or not logits.is_floating_point():
        raise TypeError("registered model output logits must be floating tensors")
    logits = logits.float()
    token_log_probabilities = _target_token_log_probabilities(logits, items.input_ids)
    if not bool(torch.all(torch.isfinite(token_log_probabilities))):
        raise ValueError("token_log_prob must be finite")
    scored_mask = items.scored_mask.to(logits.device)
    return torch.sum(
        torch.where(scored_mask, token_log_probabilities, 0.0),
        dim=1,
        dtype=torch.float32,
    ) / items.scored_target_bytes.to(logits.device)


@dataclass(slots=True)
class _LayerWrites:
    mlp_input: torch.Tensor | None = None
    mlp_intermediate: torch.Tensor | None = None
    attention_pre_output: torch.Tensor | None = None
    attention_node: torch.Tensor | None = None
    mlp_node: torch.Tensor | None = None
    attention_scale: torch.Tensor | None = None
    mlp_scale: torch.Tensor | None = None
    attention_residual: torch.Tensor | None = None
    mlp_residual: torch.Tensor | None = None


class _ActivationWriteCapture:
    """One natural-pass layer capture; atom writes are never materialized."""

    def __init__(
        self,
        model: nn.Module,
        *,
        schema_family: SchemaFamily,
    ) -> None:
        self._layers = _runtime_layers(model)
        self._schema_family = schema_family
        self._state = {layer: _LayerWrites() for layer in range(len(self._layers))}
        self._handles: list[RemovableHandle] = []

    def __enter__(self) -> _ActivationWriteCapture:
        for layer, block in enumerate(self._layers):
            state = self._state[layer]
            attention = block.self_attn
            mlp = block.mlp
            self._handles.append(mlp.register_forward_pre_hook(self._mlp_pre_hook(state)))
            self._handles.append(
                attention.o_proj.register_forward_pre_hook(self._attention_pre_hook(state))
            )
            if self._schema_family == "llama":
                self._handles.append(
                    attention.register_forward_hook(self._llama_attention_hook(state))
                )
                self._handles.append(mlp.register_forward_hook(self._llama_mlp_hook(block, state)))
            else:
                self._handles.append(
                    block.register_forward_pre_hook(self._olmo_block_pre_hook(state))
                )
                self._handles.append(
                    mlp.register_forward_pre_hook(self._olmo_mlp_residual_hook(state))
                )
                self._handles.append(
                    mlp.register_forward_hook(self._olmo_mlp_output_hook(block, state))
                )
                self._handles.append(
                    block.post_attention_layernorm.register_forward_hook(
                        self._olmo_attention_norm_hook(state)
                    )
                )
                self._handles.append(
                    block.post_feedforward_layernorm.register_forward_hook(
                        self._olmo_mlp_norm_hook(layer, block, state)
                    )
                )
                self._handles.append(
                    block.register_forward_hook(
                        self._olmo_block_output_hook(state), prepend=True
                    )
                )
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exception_type, exception, traceback
        for handle in reversed(self._handles):
            handle.remove()

    @staticmethod
    def _mlp_pre_hook(state: _LayerWrites) -> Callable[[nn.Module, tuple[object, ...]], None]:
        def hook(_module: nn.Module, inputs: tuple[object, ...]) -> None:
            if len(inputs) != 1 or not isinstance(inputs[0], torch.Tensor):
                raise ValueError("MLP hook received invalid hidden states")
            state.mlp_input = inputs[0].detach()

        return hook

    @staticmethod
    def _attention_pre_hook(
        state: _LayerWrites,
    ) -> Callable[[nn.Module, tuple[object, ...]], None]:
        def hook(_module: nn.Module, inputs: tuple[object, ...]) -> None:
            if len(inputs) != 1 or not isinstance(inputs[0], torch.Tensor):
                raise ValueError("attention projection hook received invalid hidden states")
            state.attention_pre_output = inputs[0].detach()

        return hook

    def _llama_attention_hook(
        self, state: _LayerWrites
    ) -> Callable[[nn.Module, tuple[object, ...], object], object]:
        def hook(_module: nn.Module, _inputs: tuple[object, ...], output: object) -> object:
            if not isinstance(output, tuple) or not isinstance(output[0], torch.Tensor):
                raise ValueError("Llama attention hook received invalid output")
            output[0].retain_grad()
            state.attention_node = output[0]
            return output

        return hook

    def _llama_mlp_hook(
        self, block: nn.Module, state: _LayerWrites
    ) -> Callable[[nn.Module, tuple[object, ...], object], object]:
        def hook(_module: nn.Module, _inputs: tuple[object, ...], output: object) -> object:
            if not isinstance(output, torch.Tensor):
                raise ValueError("Llama MLP hook received invalid output")
            output.retain_grad()
            state.mlp_node = output
            self._freeze_mlp_intermediate(block, state)
            return output

        return hook

    def _olmo_mlp_output_hook(
        self, block: nn.Module, state: _LayerWrites
    ) -> Callable[[nn.Module, tuple[object, ...], object], object]:
        def hook(_module: nn.Module, _inputs: tuple[object, ...], output: object) -> object:
            if not isinstance(output, torch.Tensor):
                raise ValueError("OLMo MLP hook received invalid output")
            self._freeze_mlp_intermediate(block, state)
            return output

        return hook

    @staticmethod
    def _olmo_block_pre_hook(
        state: _LayerWrites,
    ) -> Callable[[nn.Module, tuple[object, ...]], None]:
        def hook(_module: nn.Module, inputs: tuple[object, ...]) -> None:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                raise ValueError("OLMo block hook received invalid hidden states")
            state.attention_residual = inputs[0].detach()

        return hook

    @staticmethod
    def _olmo_mlp_residual_hook(
        state: _LayerWrites,
    ) -> Callable[[nn.Module, tuple[object, ...]], None]:
        def hook(_module: nn.Module, inputs: tuple[object, ...]) -> None:
            if (
                len(inputs) != 1
                or not isinstance(inputs[0], torch.Tensor)
                or state.attention_residual is None
                or state.attention_node is None
            ):
                raise ValueError("OLMo attention residual-add capture is incomplete")
            _reference_envelope(
                inputs[0].detach(),
                state.attention_residual.to(device=inputs[0].device)
                + state.attention_node.detach().to(device=inputs[0].device),
            )
            state.mlp_residual = inputs[0].detach()
            state.attention_residual = None

        return hook

    @staticmethod
    def _olmo_block_output_hook(
        state: _LayerWrites,
    ) -> Callable[[nn.Module, tuple[object, ...], object], object]:
        def hook(_module: nn.Module, _inputs: tuple[object, ...], output: object) -> object:
            if (
                not isinstance(output, torch.Tensor)
                or state.mlp_residual is None
                or state.mlp_node is None
            ):
                raise ValueError("OLMo MLP residual-add capture is incomplete")
            _reference_envelope(
                output.detach(),
                state.mlp_residual.to(device=output.device)
                + state.mlp_node.detach().to(device=output.device),
            )
            state.mlp_residual = None
            return output

        return hook

    @staticmethod
    def _olmo_attention_norm_hook(
        state: _LayerWrites,
    ) -> Callable[[nn.Module, tuple[object, ...], object], object]:
        def hook(_module: nn.Module, _inputs: tuple[object, ...], output: object) -> object:
            if not isinstance(output, torch.Tensor):
                raise ValueError("OLMo attention RMSNorm hook received invalid output")
            output.retain_grad()
            state.attention_node = output
            state.attention_scale = _olmo_scale(_module, _inputs, output)
            return output

        return hook

    def _olmo_mlp_norm_hook(
        self, layer: int, block: nn.Module, state: _LayerWrites
    ) -> Callable[[nn.Module, tuple[object, ...], object], object]:
        def hook(_module: nn.Module, _inputs: tuple[object, ...], output: object) -> object:
            if not isinstance(output, torch.Tensor):
                raise ValueError("OLMo MLP RMSNorm hook received invalid output")
            output.retain_grad()
            state.mlp_node = output
            state.mlp_scale = _olmo_scale(_module, _inputs, output)
            return output

        return hook

    def layer(self, index: int) -> tuple[nn.Module, _LayerWrites]:
        return self._layers[index], self._state[index]

    def clear_retained_gradients(self) -> None:
        for state in self._state.values():
            if state.attention_node is not None:
                state.attention_node.grad = None
            if state.mlp_node is not None:
                state.mlp_node.grad = None

    @staticmethod
    def _freeze_mlp_intermediate(block: nn.Module, state: _LayerWrites) -> None:
        if state.mlp_input is None:
            raise ValueError("MLP input was not captured")
        mlp = block.mlp
        state.mlp_intermediate = (
            mlp.act_fn(mlp.gate_proj(state.mlp_input)) * mlp.up_proj(state.mlp_input)
        ).detach()
        state.mlp_input = None


def _olmo_scale(
    module: nn.Module, inputs: tuple[object, ...], output: torch.Tensor
) -> torch.Tensor:
    if (
        len(inputs) != 1
        or not isinstance(inputs[0], torch.Tensor)
        or not isinstance(getattr(module, "weight", None), torch.Tensor)
        or not isinstance(getattr(module, "variance_epsilon", None), float)
    ):
        raise ValueError("OLMo RMSNorm has an incompatible registered surface")
    raw = inputs[0]
    gamma = module.weight
    scale = gamma * torch.rsqrt(
        torch.mean(raw.float() * raw.float(), dim=-1, keepdim=True) + module.variance_epsilon
    )
    if scale.shape != output.shape or scale.dtype is not torch.float32:
        raise ValueError("OLMo shared RMSNorm scale is incompatible with residual output")
    return scale.detach()


class _WeightGradientContractions:
    """Contract registered slices immediately when each leaf gradient lands."""

    def __init__(self, model: nn.Module, atoms: tuple[NativeWeightSlice, ...]) -> None:
        self._parameters = dict(model.named_parameters())
        grouped: dict[str, list[NativeWeightSlice]] = {}
        for atom in atoms:
            grouped.setdefault(atom.parameter_name, []).append(atom)
        self._atoms_by_parameter = {
            name: tuple(parameter_atoms) for name, parameter_atoms in grouped.items()
        }
        if any(name not in self._parameters for name in self._atoms_by_parameter):
            raise ValueError("registered weight atom parameter is absent")
        self._parameter_order = tuple(self._atoms_by_parameter)
        self._axis_by_parameter: dict[str, Literal["input", "output"]] = {}
        for name, parameter_atoms in self._atoms_by_parameter.items():
            axis = parameter_atoms[0].axis
            if any(atom.axis != axis for atom in parameter_atoms):
                raise ValueError("registered weight parameter has incompatible slice axes")
            self._axis_by_parameter[name] = axis
        self._effects_by_parameter: dict[str, torch.Tensor] = {}
        self._handles: list[RemovableHandle] = []

    def __enter__(self) -> _WeightGradientContractions:
        for name, parameter in self._parameters.items():
            if not parameter.requires_grad:
                continue
            self._handles.append(parameter.register_post_accumulate_grad_hook(self._hook(name)))
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exception_type, exception, traceback
        for handle in reversed(self._handles):
            handle.remove()

    def _hook(self, name: str) -> Callable[[torch.Tensor], None]:
        atoms = self._atoms_by_parameter.get(name, ())
        axis = self._axis_by_parameter.get(name)

        def hook(parameter: torch.Tensor) -> None:
            gradient = parameter.grad
            if gradient is not None and gradient.dtype not in {torch.float32, torch.bfloat16}:
                raise TypeError("registered parameter gradients must be float32/bfloat16")
            if atoms:
                if gradient is None:
                    values = torch.zeros(
                        parameter.shape[0 if axis == "output" else 1],
                        dtype=torch.float32,
                        device=parameter.device,
                    )
                elif axis == "output":
                    values = torch.sum(
                        gradient.float() * parameter.float(), dim=1, dtype=torch.float32
                    )
                else:
                    values = torch.sum(
                        gradient.float() * parameter.float(), dim=0, dtype=torch.float32
                    )
                self._effects_by_parameter[name] = values.detach()
            parameter.grad = None

        return hook

    def effect(self, atom: NativeWeightSlice) -> torch.Tensor:
        try:
            values = self._effects_by_parameter[atom.parameter_name]
        except KeyError as error:
            raise ValueError("registered weight gradient contraction is unavailable") from error
        return values[atom.coordinate]

    def effects(self) -> torch.Tensor:
        """Return native-order parameter vectors without rebuilding scalar atoms."""

        try:
            chunks = [self._effects_by_parameter[name] for name in self._parameter_order]
        except KeyError as error:
            raise ValueError("registered weight gradient contraction is unavailable") from error
        if not chunks:
            raise ValueError("registered native weight inventory must be nonempty")
        if all(chunk.device == chunks[0].device for chunk in chunks):
            return torch.cat(chunks)
        return torch.cat([chunk.detach().cpu() for chunk in chunks])

    def begin_backward(self) -> None:
        self._effects_by_parameter.clear()


def _reference_envelope(left: torch.Tensor, right: torch.Tensor) -> None:
    if left.shape != right.shape or not left.is_floating_point() or not right.is_floating_point():
        raise ValueError("registered residual-add values must be comparable floating tensors")
    left_dtype = left.dtype
    left = left.float()
    # Reproduce the residual-write storage rounding before applying the
    # established FP32 comparison envelope.
    right = right.to(dtype=left_dtype).float()
    tolerance = (
        64.0
        * torch.finfo(torch.float32).eps
        * torch.maximum(torch.ones_like(left), torch.maximum(left.abs(), right.abs()))
    )
    if not bool(torch.all((left - right).abs() <= tolerance)):
        raise ValueError("registered activation write does not match the residual-add boundary")


def _mlp_effects(
    block: nn.Module,
    state: _LayerWrites,
    *,
    batch_index: int | None = None,
    valid_length: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if state.mlp_intermediate is None or state.mlp_node is None or state.mlp_node.grad is None:
        raise ValueError("MLP residual-add capture is incomplete")
    mlp = block.mlp
    intermediate = state.mlp_intermediate
    weight = mlp.down_proj.weight
    gradient = state.mlp_node.grad.detach()
    if batch_index is None:
        energy_intermediate = intermediate
        energy_scale = state.mlp_scale
        energy_denominator = intermediate.shape[1]
    else:
        if valid_length is None or not 0 < valid_length <= intermediate.shape[1]:
            raise ValueError("batched MLP energy requires one valid native span length")
        energy_intermediate = intermediate[batch_index : batch_index + 1, :valid_length]
        energy_scale = (
            None
            if state.mlp_scale is None
            else state.mlp_scale[batch_index : batch_index + 1, :valid_length]
        )
        energy_denominator = valid_length
    intermediate_fp32 = intermediate.float()
    weight_fp32 = weight.float()
    gradient_fp32 = gradient.float()
    energy_intermediate_fp32 = energy_intermediate.float()
    if state.mlp_scale is None:
        _reference_envelope(
            state.mlp_node.detach(), torch.nn.functional.linear(intermediate, weight)
        )
        projected_gradient = torch.nn.functional.linear(gradient_fp32, weight_fp32.T)
        effects = torch.sum(
            intermediate_fp32 * projected_gradient, dim=(0, 1), dtype=torch.float32
        )
        energy = torch.sum(
            energy_intermediate_fp32 * energy_intermediate_fp32,
            dim=(0, 1),
            dtype=torch.float32,
        ) * torch.sum(weight_fp32 * weight_fp32, dim=0, dtype=torch.float32)
    else:
        scale = state.mlp_scale.float()
        projected_gradient = torch.nn.functional.linear(gradient_fp32 * scale, weight_fp32.T)
        effects = torch.sum(
            intermediate_fp32 * projected_gradient, dim=(0, 1), dtype=torch.float32
        )
        assert energy_scale is not None
        energy_scale_fp32 = energy_scale.float()
        coefficient = torch.einsum(
            "btd,di->bti",
            energy_scale_fp32 * energy_scale_fp32,
            weight_fp32 * weight_fp32,
        )
        energy = torch.sum(
            energy_intermediate_fp32 * energy_intermediate_fp32 * coefficient,
            dim=(0, 1),
            dtype=torch.float32,
        )
    return effects.detach(), (energy / energy_denominator).detach()


def _attention_effects(
    block: nn.Module,
    state: _LayerWrites,
    *,
    batch_index: int | None = None,
    valid_length: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        state.attention_pre_output is None
        or state.attention_node is None
        or state.attention_node.grad is None
    ):
        raise ValueError("attention residual-add capture is incomplete")
    attention = block.self_attn
    values = state.attention_pre_output
    weight = attention.o_proj.weight
    gradient = state.attention_node.grad.detach()
    heads = attention.config.num_attention_heads
    head_dim = attention.head_dim
    if type(heads) is not int or type(head_dim) is not int or heads * head_dim != values.shape[-1]:
        raise ValueError("registered attention head layout is incompatible")
    if batch_index is None:
        energy_values = values
        energy_scale = state.attention_scale
        energy_denominator = values.shape[1]
    else:
        if valid_length is None or not 0 < valid_length <= values.shape[1]:
            raise ValueError("batched attention energy requires one valid native span length")
        energy_values = values[batch_index : batch_index + 1, :valid_length]
        energy_scale = (
            None
            if state.attention_scale is None
            else state.attention_scale[batch_index : batch_index + 1, :valid_length]
        )
        energy_denominator = valid_length
    values_fp32 = values.float()
    weight_fp32 = weight.float()
    gradient_fp32 = gradient.float()
    energy_values_fp32 = energy_values.float()
    if state.attention_scale is None:
        _reference_envelope(
            state.attention_node.detach(), torch.nn.functional.linear(values, weight)
        )
        projected_gradient = torch.nn.functional.linear(gradient_fp32, weight_fp32.T)
        effects = torch.sum(
            (values_fp32 * projected_gradient).reshape(
                values.shape[0], values.shape[1], heads, head_dim
            ),
            dim=(0, 1, 3),
            dtype=torch.float32,
        )
        energy = torch.einsum(
            "bthk,dhk->h",
            (energy_values_fp32 * energy_values_fp32).reshape(
                1, energy_values.shape[1], heads, head_dim
            ),
            (weight_fp32 * weight_fp32).reshape(weight.shape[0], heads, head_dim),
        )
    else:
        scale = state.attention_scale.float()
        projected_gradient = torch.nn.functional.linear(gradient_fp32 * scale, weight_fp32.T)
        effects = torch.sum(
            (values_fp32 * projected_gradient).reshape(
                values.shape[0], values.shape[1], heads, head_dim
            ),
            dim=(0, 1, 3),
            dtype=torch.float32,
        )
        assert energy_scale is not None
        energy_scale_fp32 = energy_scale.float()
        energy = torch.einsum(
            "btd,dhk,bthk->h",
            energy_scale_fp32 * energy_scale_fp32,
            (weight_fp32 * weight_fp32).reshape(weight.shape[0], heads, head_dim),
            (energy_values_fp32 * energy_values_fp32).reshape(
                1, energy_values.shape[1], heads, head_dim
            ),
        )
    return effects.detach(), (energy / energy_denominator).detach()


def _native_effect_tensor(values: list[torch.Tensor]) -> torch.Tensor:
    """Stack native scalar views, preserving hybrid-device order when necessary."""

    if not values:
        raise ValueError("registered native effect inventory must be nonempty")
    if any(value.dtype is not torch.float32 or value.ndim != 0 for value in values):
        raise ValueError("registered native effects must be scalar float32 tensors")
    if all(value.device == values[0].device for value in values):
        return torch.stack(values)
    chunks: list[torch.Tensor] = []
    start = 0
    while start < len(values):
        device = values[start].device
        end = start + 1
        while end < len(values) and values[end].device == device:
            end += 1
        chunks.append(torch.stack(values[start:end]).detach().cpu())
        start = end
    return torch.cat(chunks)


def _activation_atoms_by_layer(
    atoms: Sequence[NativeActivationAtom], layer_count: int
) -> tuple[tuple[NativeActivationAtom, ...], ...]:
    """Partition the canonical activation inventory with one linear scan."""

    grouped: list[list[NativeActivationAtom]] = [[] for _ in range(layer_count)]
    for atom in atoms:
        grouped[atom.layer].append(atom)
    return tuple(tuple(layer_atoms) for layer_atoms in grouped)


def first_order_item_effects(
    model: nn.Module,
    item: LensItemTensors,
    *,
    schema_family: SchemaFamily,
) -> FirstOrderItemEffects:
    """Compute every native first-order effect in one forward/backward pass."""

    _enable_deterministic_backend()
    _require_supported_model(model)
    model.eval()
    device = _model_input_device(model)
    runtime_item = LensItemTensors(
        item.input_ids.to(device), item.scored_positions.to(device), item.scored_target_bytes
    )
    weight_atoms = enumerate_native_weight_slices(model)
    activation_atoms = enumerate_native_activation_atoms(model)
    weight_atom_ids = tuple(atom.atom_id for atom in weight_atoms)
    activation_atom_ids = tuple(atom.atom_id for atom in activation_atoms)
    runtime_layers = _runtime_layers(model)
    activation_atoms_by_layer = _activation_atoms_by_layer(
        activation_atoms, len(runtime_layers)
    )
    try:
        model.zero_grad(set_to_none=True)
        with (
            _WeightGradientContractions(model, weight_atoms) as weights,
            _ActivationWriteCapture(model, schema_family=schema_family) as captures,
        ):
            objective = _objective(model, runtime_item)
            objective.backward()
            objective_value = objective.detach().clone()
            weight_effects = weights.effects()
            activation_effect_values: list[torch.Tensor] = []
            activation_energy_values: list[torch.Tensor] = []
            for layer, block in enumerate(runtime_layers):
                state = captures.layer(layer)[1]
                mlp_effects, mlp_energy = _mlp_effects(block, state)
                attention_effects, attention_energy = _attention_effects(block, state)
                for atom in activation_atoms_by_layer[layer]:
                    if atom.atom_class == "mlp_channel":
                        activation_effect_values.append(mlp_effects[atom.coordinate])
                        activation_energy_values.append(mlp_energy[atom.coordinate])
                    else:
                        activation_effect_values.append(attention_effects[atom.coordinate])
                        activation_energy_values.append(attention_energy[atom.coordinate])
            activation_effects = _native_effect_tensor(activation_effect_values)
            activation_representation_energy = _native_effect_tensor(activation_energy_values)
    except RuntimeError as error:
        _reraise_deterministic_error(error)
    finally:
        model.zero_grad(set_to_none=True)
    return FirstOrderItemEffects(
        objective_value,
        weight_atom_ids,
        weight_effects,
        activation_atom_ids,
        activation_effects,
        activation_representation_energy,
    )


def first_order_item_effects_batch(
    model: nn.Module,
    items: Sequence[LensItemTensors],
    *,
    schema_family: SchemaFamily,
    pad_to_length: int | None = None,
) -> tuple[FirstOrderItemEffects, ...]:
    """Reuse one padded forward while preserving one backward and result per item."""

    if not items:
        raise ValueError("per-example batching requires at least one item")
    if len(items) == 1:
        return (first_order_item_effects(model, items[0], schema_family=schema_family),)
    _enable_deterministic_backend()
    _require_supported_model(model)
    model.eval()
    device = _model_input_device(model)
    runtime_items = _collate_lens_items(
        items,
        device=device,
        pad_to_length=pad_to_length,
    )
    weight_atoms = enumerate_native_weight_slices(model)
    activation_atoms = enumerate_native_activation_atoms(model)
    weight_atom_ids = tuple(atom.atom_id for atom in weight_atoms)
    activation_atom_ids = tuple(atom.atom_id for atom in activation_atoms)
    runtime_layers = _runtime_layers(model)
    activation_atoms_by_layer = _activation_atoms_by_layer(
        activation_atoms, len(runtime_layers)
    )
    results: list[FirstOrderItemEffects] = []
    try:
        model.zero_grad(set_to_none=True)
        with (
            _WeightGradientContractions(model, weight_atoms) as weights,
            _ActivationWriteCapture(model, schema_family=schema_family) as captures,
        ):
            objectives = _batched_objectives(model, runtime_items)
            for item_index, objective in enumerate(objectives.unbind()):
                model.zero_grad(set_to_none=True)
                weights.begin_backward()
                captures.clear_retained_gradients()
                objective.backward(retain_graph=item_index + 1 < len(items))
                weight_effects = weights.effects()
                activation_effect_values: list[torch.Tensor] = []
                activation_energy_values: list[torch.Tensor] = []
                for layer, block in enumerate(runtime_layers):
                    state = captures.layer(layer)[1]
                    mlp_effects, mlp_energy = _mlp_effects(
                        block,
                        state,
                        batch_index=item_index,
                        valid_length=runtime_items.lengths[item_index],
                    )
                    attention_effects, attention_energy = _attention_effects(
                        block,
                        state,
                        batch_index=item_index,
                        valid_length=runtime_items.lengths[item_index],
                    )
                    for atom in activation_atoms_by_layer[layer]:
                        if atom.atom_class == "mlp_channel":
                            activation_effect_values.append(mlp_effects[atom.coordinate])
                            activation_energy_values.append(mlp_energy[atom.coordinate])
                        else:
                            activation_effect_values.append(attention_effects[atom.coordinate])
                            activation_energy_values.append(attention_energy[atom.coordinate])
                results.append(
                    FirstOrderItemEffects(
                        objective.detach().clone(),
                        weight_atom_ids,
                        weight_effects,
                        activation_atom_ids,
                        _native_effect_tensor(activation_effect_values),
                        _native_effect_tensor(activation_energy_values),
                    )
                )
    except RuntimeError as error:
        _reraise_deterministic_error(error)
    finally:
        model.zero_grad(set_to_none=True)
    return tuple(results)


def _fp32_batch_parity_error(
    name: str,
    expected: torch.Tensor,
    actual: torch.Tensor,
    atom_ids: tuple[str, ...],
) -> str | None:
    """Return diagnostics when FP32 values exceed the registered 64-epsilon bound."""

    reference = expected.detach().reshape(-1)
    candidate = actual.detach().reshape(-1)
    if (
        expected.dtype is not torch.float32
        or actual.dtype is not torch.float32
        or reference.shape != candidate.shape
        or reference.numel() != len(atom_ids)
    ):
        return f"{name}:invalid_shape_or_dtype"
    if not bool(torch.all(torch.isfinite(reference))) or not bool(
        torch.all(torch.isfinite(candidate))
    ):
        return f"{name}:nonfinite"
    left = reference.to(dtype=torch.float64)
    right = candidate.to(dtype=torch.float64)
    difference = torch.abs(right - left)
    scale = torch.maximum(torch.abs(left), torch.abs(right))
    bound = 64.0 * torch.finfo(torch.float32).eps * scale
    zero_mismatch = (left == 0.0) != (right == 0.0)
    sign_mismatch = torch.signbit(left) != torch.signbit(right)
    mismatch = (difference > bound) | zero_mismatch | sign_mismatch
    if not bool(torch.any(mismatch)):
        return None
    relative = torch.where(scale > 0.0, difference / scale, torch.zeros_like(scale))
    largest = int(torch.argmax(difference).item())
    return (
        f"{name}:max_abs={float(torch.max(difference)):.9g},"
        f"max_rel={float(torch.max(relative)):.9g},"
        f"mismatch_count={int(torch.count_nonzero(mismatch))},"
        f"largest_atom={atom_ids[largest]},"
        f"zero_mismatch={int(torch.count_nonzero(zero_mismatch))},"
        f"sign_mismatch={int(torch.count_nonzero(sign_mismatch))}"
    )


def exact_item_batch_parity_diagnostic(
    model: nn.Module,
    items: Sequence[LensItemTensors],
    *,
    schema_family: SchemaFamily,
    pad_to_length: int | None = None,
) -> ItemBatchParityDiagnostic:
    """Run the registered first-order comparison without changing its tolerance."""

    if len(items) < 2:
        raise ValueError("item batch parity requires at least two registered items")
    sequential = tuple(
        first_order_item_effects(model, item, schema_family=schema_family) for item in items
    )
    batched = first_order_item_effects_batch(
        model,
        items,
        schema_family=schema_family,
        pad_to_length=pad_to_length,
    )
    errors: list[str] = []
    for item_index, (expected, actual) in enumerate(zip(sequential, batched, strict=True)):
        if actual.weight_atom_ids != expected.weight_atom_ids:
            errors.append(f"item={item_index}:weight_atom_identity")
            continue
        if actual.activation_atom_ids != expected.activation_atom_ids:
            errors.append(f"item={item_index}:activation_atom_identity")
            continue
        fields = (
            ("objective", expected.objective, actual.objective, ("scalar",)),
            (
                "weight",
                expected.weight_effects,
                actual.weight_effects,
                expected.weight_atom_ids,
            ),
            (
                "activation",
                expected.activation_effects,
                actual.activation_effects,
                expected.activation_atom_ids,
            ),
            (
                "representation_energy",
                expected.activation_representation_energy,
                actual.activation_representation_energy,
                expected.activation_atom_ids,
            ),
        )
        for name, reference, candidate, atom_ids in fields:
            error = _fp32_batch_parity_error(name, reference, candidate, atom_ids)
            if error is not None:
                errors.append(f"item={item_index}:{error}")
    return ItemBatchParityDiagnostic(
        "first_order",
        "FAIL" if errors else "PASS",
        tuple(errors),
    )


def require_exact_item_batch_parity(
    model: nn.Module,
    items: Sequence[LensItemTensors],
    *,
    schema_family: SchemaFamily,
    pad_to_length: int | None = None,
) -> None:
    """Fail closed unless batching stays within the registered FP32 roundoff bound."""

    diagnostic = exact_item_batch_parity_diagnostic(
        model,
        items,
        schema_family=schema_family,
        pad_to_length=pad_to_length,
    )
    if diagnostic.status == "FAIL":
        raise RuntimeError("BLOCKED_ITEM_BATCH_PARITY:" + ";".join(diagnostic.evidence))


def _weight_module(block: nn.Module, atom: NativeWeightSlice) -> nn.Linear:
    group = "self_attn" if atom.atom_class in {"q_proj", "k_proj", "v_proj", "o_proj"} else "mlp"
    module = getattr(getattr(block, group), atom.atom_class, None)
    if not isinstance(module, nn.Linear):
        raise ValueError("registered weight slice module is absent")
    return module


def _validated_natural_scalar(natural: torch.Tensor) -> torch.Tensor:
    if (
        not isinstance(natural, torch.Tensor)
        or natural.dtype is not torch.float32
        or natural.ndim != 0
        or not bool(torch.isfinite(natural))
    ):
        raise ValueError("precomputed natural objective must be a finite scalar float32 tensor")
    return natural.detach().clone()


def natural_scalar_objectives_batch(
    model: nn.Module,
    items: Sequence[LensItemTensors],
    *,
    pad_to_length: int | None = None,
) -> tuple[torch.Tensor, ...]:
    """Evaluate natural scalar objectives once for an operational item batch."""

    _enable_deterministic_backend()
    _require_supported_model(model)
    model.eval()
    runtime_items = _collate_lens_items(
        items, device=_model_input_device(model), pad_to_length=pad_to_length
    )
    try:
        with torch.no_grad():
            values = _batched_objectives(model, runtime_items)
    except RuntimeError as error:
        _reraise_deterministic_error(error)
    return tuple(_validated_natural_scalar(value) for value in values.unbind())
