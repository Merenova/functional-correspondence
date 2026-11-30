"""Bounded image-model (section 6.2) execution over the shared image-model primitives."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image

from functional_correspondence.experiments.image_audits import (
    evaluate_restricted_d1,
)
from functional_correspondence.experiments.image_datasets import (
    D1A_ENDPOINTS,
    D1A_PREPROCESSING,
    D1A_V2_CLASS_FAMILY,
    D1A_V2_CLASS_IDS,
    D1A_V2_CLASS_NAME,
    D1A_V2_DATASET_REPOSITORY,
    D1A_V2_DATASET_REVISION,
    D1A_V2_ITEMS_PER_CLASS,
    D1A_V2_SPLIT_PER_CLASS,
    D1AEndpointIdentity,
    D1ASide,
    D1AV2Item,
    D1AV2Manifest,
    select_d1a_v2_items,
)
from functional_correspondence.experiments.image_block_effects import (
    d1a_parameter_names,
    evaluate_block_first_order_effects,
)
from functional_correspondence.runner import write_parquet_atomic

_D1A_RAW_SCHEMA = "mechanism-correspondence.d1a.raw.v1"
_D1A_V2_TRANSPORT_CACHE_SCHEMA = "d1a-v2-post-effect-transport-checkpoint/v1"


class D1AEffectRuntimeUnavailable(RuntimeError):
    """The image-model endpoint runtime cannot be opened mechanically."""

    def __init__(self, status: str) -> None:
        self.status = status
        super().__init__(status)


@dataclass(frozen=True, slots=True)
class D1AEffectBank:
    """Already-screened primitive image-model effects in registered atom order."""

    source_atom_ids: tuple[str, ...]
    target_atom_ids: tuple[str, ...]
    source_screen_effects: np.ndarray
    target_screen_effects: np.ndarray
    source_mass_effects: np.ndarray
    target_mass_effects: np.ndarray
    source_role_effects: np.ndarray
    target_role_effects: np.ndarray
    source_exact_effects: np.ndarray
    target_exact_effects: np.ndarray


@dataclass(frozen=True, slots=True)
class D1AEffectBundle:
    """The independent WeightDiff and ActDiff image-model arms."""

    weight: D1AEffectBank
    activation: D1AEffectBank
    activation_controls: D1AEffectBank | None = None


@dataclass(frozen=True, slots=True)
class D1AActivationFirstOrder:
    """Native MLP-channel effects in the shared projected-logit codomain."""

    atom_ids: tuple[str, ...]
    first_order: torch.Tensor


def correct_class_log_probability(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Return the unprojected registered class-conditioned scalar objective."""

    if logits.ndim != 2 or labels.shape != (logits.shape[0],):
        raise ValueError("D1a v2 logits/labels must be [item,class] and [item]")
    if (
        labels.dtype != torch.long
        or bool(torch.any(labels < 0))
        or bool(torch.any(labels >= logits.shape[1]))
    ):
        raise ValueError("D1a v2 labels are outside the classifier codomain")
    return torch.log_softmax(logits, dim=-1).gather(1, labels[:, None]).squeeze(1)


def d1a_v2_class_role_effects(
    effects: np.ndarray, class_ids: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate scalar item effects into the frozen orthogonal class coordinates."""

    values = np.asarray(effects, dtype=np.float64)
    if values.ndim == 3 and values.shape[2] == 1:
        values = values[:, :, 0]
    if values.ndim != 2 or values.shape[1] != len(class_ids) or not np.all(np.isfinite(values)):
        raise ValueError("D1a v2 role effects must be finite atom-by-item scalars")
    classes = tuple(sorted(set(class_ids), key=lambda value: value.encode("utf-8")))
    if not classes or any(not value for value in classes):
        raise ValueError("D1a v2 class IDs must be nonempty")
    energy = np.empty((values.shape[0], len(classes)), dtype=np.float64)
    for index, class_id in enumerate(classes):
        selected = np.asarray([value == class_id for value in class_ids], dtype=np.bool_)
        energy[:, index] = np.mean(values[:, selected] ** 2, axis=1, dtype=np.float64)
    total = np.sum(energy, axis=1, dtype=np.float64)
    defined = total != 0.0
    profiles = np.full_like(energy, np.nan)
    profiles[defined] = energy[defined] / total[defined, None]
    return profiles, defined


def _parameter_names(atom_ids: tuple[str, ...]) -> tuple[str, ...]:
    """Recover the model registry names from canonical image-model block atom IDs."""

    prefix = "block/"
    if any(not atom_id.startswith(prefix) or len(atom_id) == len(prefix) for atom_id in atom_ids):
        raise ValueError("D1a screened atom IDs must be canonical block IDs")
    return tuple(atom_id.removeprefix(prefix) for atom_id in atom_ids)


def _d1a_activation_site_names(side: D1ASide) -> tuple[str, ...]:
    parameter_side = "deit" if side == "base" else "swin"
    suffix = ".fc1.weight"
    return tuple(
        parameter_name.removesuffix(suffix)
        for parameter_name in d1a_parameter_names(parameter_side)
        if parameter_name.endswith(suffix)
    )


def _download_d1a_weight(endpoint: D1AEndpointIdentity) -> Path:
    """Fetch the one timm safetensors weight file at its pinned HF revision."""

    try:
        from huggingface_hub import hf_hub_download

        path = Path(
            hf_hub_download(
                repo_id=endpoint.repository,
                filename="model.safetensors",
                revision=endpoint.revision,
            )
        )
    except (ImportError, OSError, ValueError) as error:
        raise RuntimeError("D1a pinned endpoint weights are unavailable") from error
    return path


def _load_d1a_endpoint(timm: object, endpoint: D1AEndpointIdentity) -> torch.nn.Module:
    """Fetch one pinned weight file, then let timm open it from the same HF revision."""

    _download_d1a_weight(endpoint)
    create_model = getattr(timm, "create_model", None)
    if not callable(create_model):
        raise RuntimeError("timm runtime does not expose create_model")
    model = create_model(f"hf-hub:{endpoint.repository}@{endpoint.revision}", pretrained=True)
    if not isinstance(model, torch.nn.Module):
        raise RuntimeError("timm runtime did not construct a torch module")
    return model


def _d1a_activation_sites(
    model: torch.nn.Module, site_names: tuple[str, ...]
) -> tuple[tuple[str, torch.nn.Module, torch.nn.Linear], ...]:
    if not site_names or len(set(site_names)) != len(site_names):
        raise ValueError("D1a MLP activation sites must be nonempty and unique")
    modules = dict(model.named_modules())
    sites: list[tuple[str, torch.nn.Module, torch.nn.Linear]] = []
    for site_name in site_names:
        site = modules.get(site_name)
        fc2 = getattr(site, "fc2", None)
        if not isinstance(site, torch.nn.Module) or not isinstance(fc2, torch.nn.Linear):
            raise ValueError(f"D1a MLP activation site {site_name!r} lacks a linear fc2 write")
        sites.append((site_name, site, fc2))
    return tuple(sites)


def _d1a_activation_readout(
    model: torch.nn.Module,
    args: tuple[Any, ...],
    readout: Callable[[Any], torch.Tensor],
    *,
    runtime_device_type: str = "cpu",
    runtime_dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    for name, parameter in model.named_parameters():
        if parameter.device.type != runtime_device_type or parameter.dtype != runtime_dtype:
            raise ValueError(
                f"D1a activation parameter {name!r} differs from the registered runtime"
            )
    output = readout(model(*args))
    if (
        not isinstance(output, torch.Tensor)
        or output.ndim != 2
        or output.device.type != runtime_device_type
        or output.dtype != runtime_dtype
        or not bool(torch.all(torch.isfinite(output)))
    ):
        raise ValueError("D1a activation readout must be finite CPU float64 [item, coordinate]")
    return output


@contextmanager
def _capture_d1a_mlp_inputs(
    sites: tuple[tuple[str, torch.nn.Module, torch.nn.Linear], ...],
    *,
    runtime_device_type: str,
    runtime_dtype: torch.dtype,
) -> Iterator[dict[str, torch.Tensor]]:
    captured: dict[str, torch.Tensor] = {}
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def capture(site_name: str) -> Callable[[torch.nn.Module, tuple[object, ...]], None]:
        def hook(_module: torch.nn.Module, inputs: tuple[object, ...]) -> None:
            if len(inputs) != 1 or not isinstance(inputs[0], torch.Tensor):
                raise ValueError("D1a fc2 activation write must have one tensor input")
            hidden = inputs[0]
            if (
                hidden.ndim < 2
                or hidden.device.type != runtime_device_type
                or hidden.dtype != runtime_dtype
            ):
                raise ValueError("D1a fc2 activation write differs from the registered runtime")
            captured[site_name] = hidden

        return hook

    try:
        for site_name, _site, fc2 in sites:
            handles.append(fc2.register_forward_pre_hook(capture(site_name)))
        yield captured
    finally:
        for handle in handles:
            handle.remove()


def evaluate_d1a_mlp_activation_first_order(
    model: torch.nn.Module,
    args: tuple[Any, ...],
    *,
    site_names: tuple[str, ...],
    readout: Callable[[Any], torch.Tensor],
    runtime_device_type: str = "cpu",
    runtime_dtype: torch.dtype = torch.float64,
) -> D1AActivationFirstOrder:
    """Measure each native MLP hidden-channel residual write at registered sites."""

    sites = _d1a_activation_sites(model, site_names)
    with _capture_d1a_mlp_inputs(
        sites,
        runtime_device_type=runtime_device_type,
        runtime_dtype=runtime_dtype,
    ) as captured:
        natural = _d1a_activation_readout(
            model,
            args,
            readout,
            runtime_device_type=runtime_device_type,
            runtime_dtype=runtime_dtype,
        )
        inputs = tuple(captured[site_name] for site_name, _site, _fc2 in sites)
        if len(inputs) != len(sites):
            raise ValueError("D1a endpoint did not execute every registered MLP activation site")
        if any(hidden.shape[0] != natural.shape[0] for hidden in inputs):
            raise ValueError("D1a MLP write batch dimensions must match the functional readout")
        effects = {
            site_name: torch.empty(
                (fc2.in_features, natural.shape[0], natural.shape[1]),
                dtype=natural.dtype,
                device=natural.device,
            )
            for site_name, _site, fc2 in sites
        }
        for coordinate in range(natural.shape[1]):
            gradients = torch.autograd.grad(
                natural[:, coordinate].sum(),
                inputs,
                retain_graph=coordinate + 1 < natural.shape[1],
            )
            for (site_name, _site, _fc2), hidden, gradient in zip(
                sites, inputs, gradients, strict=True
            ):
                reduction_axes = tuple(range(1, hidden.ndim - 1))
                effects[site_name][:, :, coordinate] = (
                    (gradient * hidden).sum(dim=reduction_axes).transpose(0, 1)
                )
    atom_ids = tuple(
        f"activation/{site_name}/channel/{channel}"
        for site_name, _site, fc2 in sites
        for channel in range(fc2.in_features)
    )
    return D1AActivationFirstOrder(
        atom_ids=atom_ids,
        first_order=torch.cat(
            tuple(effects[site_name] for site_name, _site, _fc2 in sites)
        ).detach(),
    )


def _parse_d1a_activation_atom(atom_id: str) -> tuple[str, int]:
    prefix = "activation/"
    marker = "/channel/"
    if not atom_id.startswith(prefix) or marker not in atom_id:
        raise ValueError("D1a activation atom must name an MLP channel write")
    site_name, coordinate_text = atom_id.removeprefix(prefix).rsplit(marker, 1)
    try:
        coordinate = int(coordinate_text)
    except ValueError as error:
        raise ValueError("D1a activation atom channel must be an integer") from error
    if not site_name or coordinate < 0:
        raise ValueError("D1a activation atom has an invalid site or channel")
    return site_name, coordinate


@contextmanager
def _remove_d1a_mlp_channel(
    fc2: torch.nn.Linear, *, channel: int, strength: float
) -> Iterator[None]:
    if not 0 <= channel < fc2.in_features:
        raise ValueError("D1a activation channel is out of range for its fc2 write")

    def remove(_module: torch.nn.Module, inputs: tuple[object, ...]) -> tuple[torch.Tensor]:
        if len(inputs) != 1 or not isinstance(inputs[0], torch.Tensor):
            raise ValueError("D1a fc2 activation write must have one tensor input")
        hidden = inputs[0]
        intervened = hidden.clone()
        intervened[..., channel] = hidden[..., channel] * (1.0 - strength)
        return (intervened,)

    handle = fc2.register_forward_pre_hook(remove)
    try:
        yield
    finally:
        handle.remove()


def d1a_local_readiness(root: Path) -> int:
    """Validate the image effect-bank endpoints and ImageNet class/sample surface."""

    try:
        if set(D1A_ENDPOINTS) != {"base", "derivative"}:
            raise ValueError("D1a endpoint identities are incomplete")
        _, _, inventory = _d1a_v2_source(root)
        _ = select_d1a_v2_items(inventory)
    except (D1AEffectRuntimeUnavailable, OSError, ValueError, RuntimeError) as error:
        status = error.status if isinstance(error, D1AEffectRuntimeUnavailable) else str(error)
        print(f"d1a.readiness: {status}")
        return 2
    print("d1a.readiness: READY_D1A_APPLICATION_NECESSITY_V2")
    return 0


def _result_rows(bank: D1AEffectBank, *, causal_level: str = "weight") -> list[dict[str, object]]:
    audit = evaluate_restricted_d1(
        source_atom_ids=bank.source_atom_ids,
        target_atom_ids=bank.target_atom_ids,
        source_mass_effects=bank.source_mass_effects,
        target_mass_effects=bank.target_mass_effects,
        source_role_effects=bank.source_role_effects,
        target_role_effects=bank.target_role_effects,
        source_exact_effects=bank.source_exact_effects,
        target_exact_effects=bank.target_exact_effects,
    )
    rows: list[dict[str, object]] = []
    for side, atom_ids, effects in (
        ("base", bank.source_atom_ids, bank.source_screen_effects),
        ("derivative", bank.target_atom_ids, bank.target_screen_effects),
    ):
        scores = np.linalg.norm(effects, axis=2).mean(axis=1)
        rows.extend(
            {
                "kind": "screen",
                "causal_level": causal_level,
                "status": audit.status,
                "reason": audit.reason,
                "side": side,
                "atom_id": atom_id,
                "source_atom_id": None,
                "target_atom_id": None,
                "screen_score": float(score),
                "source_amount": None,
                "target_amount": None,
                "source_mass": None,
                "target_mass": None,
                "first_order_cost": None,
                "exact_cost": None,
                "absolute_error": None,
                "pair_status": None,
                "kappa": None,
                "transported_mass": None,
            }
            for atom_id, score in zip(atom_ids, scores, strict=True)
        )
    for source_index, source_atom_id in enumerate(audit.source_atom_ids):
        for target_index, target_atom_id in enumerate(audit.target_atom_ids):
            pair_defined = bool(audit.exact_fidelity.pair_defined[source_index, target_index])
            first_defined = bool(
                audit.exact_fidelity.first_order_defined[source_index, target_index]
            )
            pair_reason = (
                None
                if pair_defined
                else "first_order_role_undefined"
                if not first_defined
                else "exact_effect_undefined"
            )
            rows.append(
                {
                    "kind": "pair",
                    "causal_level": causal_level,
                    "status": audit.status,
                    "reason": pair_reason or audit.reason,
                    "side": None,
                    "atom_id": None,
                    "source_atom_id": source_atom_id,
                    "target_atom_id": target_atom_id,
                    "screen_score": None,
                    "source_amount": float(audit.source_amount[source_index]),
                    "target_amount": float(audit.target_amount[target_index]),
                    "source_mass": float(audit.source_mass[source_index]),
                    "target_mass": float(audit.target_mass[target_index]),
                    "first_order_cost": (
                        float(audit.first_order_cost[source_index, target_index])
                        if first_defined
                        else None
                    ),
                    "exact_cost": (
                        float(audit.exact_fidelity.exact_cost[source_index, target_index])
                        if pair_defined
                        else None
                    ),
                    "absolute_error": (
                        float(audit.exact_fidelity.absolute_error[source_index, target_index])
                        if pair_defined
                        else None
                    ),
                    "pair_status": "DEFINED" if pair_defined else "UNAVAILABLE",
                    "kappa": None,
                    "transported_mass": None,
                }
            )
    if audit.path is not None:
        rows.extend(
            {
                "kind": "path",
                "causal_level": causal_level,
                "status": audit.status,
                "reason": audit.reason,
                "side": None,
                "atom_id": None,
                "source_atom_id": None,
                "target_atom_id": None,
                "screen_score": None,
                "source_amount": None,
                "target_amount": None,
                "source_mass": None,
                "target_mass": None,
                "first_order_cost": None,
                "exact_cost": None,
                "absolute_error": None,
                "pair_status": None,
                "kappa": point.kappa,
                "transported_mass": point.transported_mass,
            }
            for point in audit.path.points
        )
    return rows


def _raw_metadata(bank: D1AEffectBank | D1AEffectBundle) -> dict[bytes, bytes]:
    metadata = {
        b"schema": _D1A_RAW_SCHEMA.encode(),
        b"base_endpoint_revision": D1A_ENDPOINTS["base"].revision.encode(),
        b"derivative_endpoint_revision": D1A_ENDPOINTS["derivative"].revision.encode(),
    }
    if isinstance(bank, D1AEffectBundle):
        metadata[b"causal_levels"] = b"weight,activation"
        return metadata
    metadata[b"causal_level"] = b"weight"
    return metadata


def _write_raw(bank: D1AEffectBank | D1AEffectBundle, path: Path) -> None:
    if isinstance(bank, D1AEffectBundle):
        rows = _result_rows(bank.weight, causal_level="weight") + _result_rows(
            bank.activation, causal_level="activation"
        )
        if bank.activation_controls is not None:
            for side, atom_ids, effects in (
                (
                    "base",
                    bank.activation_controls.source_atom_ids,
                    bank.activation_controls.source_screen_effects,
                ),
                (
                    "derivative",
                    bank.activation_controls.target_atom_ids,
                    bank.activation_controls.target_screen_effects,
                ),
            ):
                scores = np.linalg.norm(effects, axis=2).mean(axis=1)
                rows.extend(
                    {
                        "kind": "coarse_control",
                        "causal_level": "activation",
                        "status": "CONTROL",
                        "reason": "whole_mlp_only",
                        "side": side,
                        "atom_id": atom_id,
                        "source_atom_id": None,
                        "target_atom_id": None,
                        "screen_score": float(score),
                        "source_amount": None,
                        "target_amount": None,
                        "source_mass": None,
                        "target_mass": None,
                        "first_order_cost": None,
                        "exact_cost": None,
                        "absolute_error": None,
                        "pair_status": None,
                        "kappa": None,
                        "transported_mass": None,
                    }
                    for atom_id, score in zip(atom_ids, scores, strict=True)
                )
    else:
        rows = _result_rows(bank)
    table = pa.Table.from_pylist(rows).replace_schema_metadata(_raw_metadata(bank))
    write_parquet_atomic(table, path)


__all__ = [
    "D1AEffectBank",
    "D1AEffectBundle",
    "D1AActivationFirstOrder",
    "D1AEffectRuntimeUnavailable",
    "d1a_local_readiness",
    "evaluate_d1a_mlp_activation_first_order",
    "run_d1a_job",
]


def _d1a_v2_source(root: Path) -> tuple[Path, dict[str, int], dict[str, tuple[str, ...]]]:
    value = os.environ.get("D1A_IMAGENET_ROOT")
    image_root = Path(value) if value else root / "artifacts/sec6_crossarch/imagenet"
    registry_path = image_root / "imagenet_class_index.json"
    validation_root = image_root / "val"
    if not registry_path.is_file():
        raise D1AEffectRuntimeUnavailable("BLOCKED_D1A_IMAGENET_ARTIFACT_ACCESS")
    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise D1AEffectRuntimeUnavailable(
            f"BLOCKED_D1A_IMAGENET_ARTIFACT_ACCESS: {error}"
        ) from error
    if not isinstance(registry, dict) or len(registry) != 1000:
        raise D1AEffectRuntimeUnavailable("BLOCKED_D1A_IMAGENET_CLASS_REGISTRY")
    class_to_index: dict[str, int] = {}
    for key, value_row in registry.items():
        if (
            not isinstance(key, str)
            or not key.isdigit()
            or not isinstance(value_row, list)
            or not value_row
            or not isinstance(value_row[0], str)
        ):
            raise D1AEffectRuntimeUnavailable("BLOCKED_D1A_IMAGENET_CLASS_REGISTRY")
        class_to_index[value_row[0]] = int(key)
    if len(class_to_index) != 1000 or set(class_to_index.values()) != set(range(1000)):
        raise D1AEffectRuntimeUnavailable("BLOCKED_D1A_IMAGENET_CLASS_REGISTRY")
    inventory: dict[str, tuple[str, ...]] = {}
    for class_id in class_to_index:
        class_root = validation_root / class_id
        inventory[class_id] = (
            tuple(
                path.relative_to(image_root).as_posix()
                for path in sorted(class_root.iterdir(), key=lambda path: path.name.encode("utf-8"))
                if path.is_file()
            )
            if class_root.is_dir()
            else ()
        )
    return image_root, class_to_index, inventory


def _d1a_v2_manifest(root: Path) -> tuple[D1AV2Manifest, Path, dict[str, int]]:
    image_root, class_to_index, inventory = _d1a_v2_source(root)
    output = root / "artifacts/sec6_crossarch/item_manifest.parquet"
    if output.is_file():
        persisted_rows = pq.read_table(output).to_pylist()
        required_keys = {
            "protocol",
            "source_repository",
            "source_revision",
            "class_family",
            "class_id",
            "class_name",
            "class_index",
            "item_id",
            "split",
        }
        split_counts = {
            split: count * len(D1A_V2_CLASS_IDS)
            for split, count in D1A_V2_SPLIT_PER_CLASS.items()
        }
        valid = (
            len(persisted_rows) == D1A_V2_ITEMS_PER_CLASS * len(D1A_V2_CLASS_IDS)
            and all(isinstance(row, dict) and set(row) == required_keys for row in persisted_rows)
            and tuple(dict.fromkeys(row["class_id"] for row in persisted_rows))
            == D1A_V2_CLASS_IDS
            and len({row["item_id"] for row in persisted_rows}) == len(persisted_rows)
            and {
                split: sum(row["split"] == split for row in persisted_rows)
                for split in D1A_V2_SPLIT_PER_CLASS
            }
            == split_counts
        )
        if valid:
            for class_id in D1A_V2_CLASS_IDS:
                class_rows = [row for row in persisted_rows if row["class_id"] == class_id]
                if len(class_rows) != D1A_V2_ITEMS_PER_CLASS or {
                    split: sum(row["split"] == split for row in class_rows)
                    for split in D1A_V2_SPLIT_PER_CLASS
                } != D1A_V2_SPLIT_PER_CLASS:
                    valid = False
                    break
                for row in class_rows:
                    if (
                        row["protocol"] != "D-APPLICATION-NECESSITY-V2"
                        or row["source_repository"] != D1A_V2_DATASET_REPOSITORY
                        or row["source_revision"] != D1A_V2_DATASET_REVISION
                        or row["class_family"] != D1A_V2_CLASS_FAMILY[class_id]
                        or row["class_name"] != D1A_V2_CLASS_NAME[class_id]
                        or row["class_index"] != class_to_index[class_id]
                        or row["item_id"] not in inventory[class_id]
                    ):
                        valid = False
                        break
                if not valid:
                    break
        if not valid:
            raise D1AEffectRuntimeUnavailable("BLOCKED_D1A_V2_MANIFEST_PARENT_MISMATCH")
        manifest = D1AV2Manifest(
            tuple(
                D1AV2Item(row["class_id"], row["item_id"], row["split"])
                for row in persisted_rows
            )
        )
        return manifest, image_root, class_to_index

    manifest = select_d1a_v2_items(inventory)
    rows = [
        {
            "protocol": "D-APPLICATION-NECESSITY-V2",
            "source_repository": D1A_V2_DATASET_REPOSITORY,
            "source_revision": D1A_V2_DATASET_REVISION,
            "class_family": D1A_V2_CLASS_FAMILY[row.class_id],
            "class_id": row.class_id,
            "class_name": D1A_V2_CLASS_NAME[row.class_id],
            "class_index": class_to_index[row.class_id],
            "item_id": row.item_id,
            "split": row.split,
        }
        for row in manifest
    ]
    write_parquet_atomic(pa.Table.from_pylist(rows), output)
    return manifest, image_root, class_to_index


def _d1a_v2_image_tensor(
    image_root: Path, item_ids: tuple[str, ...], side: D1ASide
) -> torch.Tensor:
    config = D1A_PREPROCESSING[side]
    arrays: list[np.ndarray] = []
    for item_id in item_ids:
        path = image_root / item_id
        with Image.open(path) as source:
            image = source.convert("RGB")
        scale_size = int(config.size / config.crop_pct)
        width, height = image.size
        short, long_ = (width, height) if width <= height else (height, width)
        resized_short, resized_long = scale_size, int(scale_size * long_ / short)
        resized_size = (
            (resized_short, resized_long) if width <= height else (resized_long, resized_short)
        )
        resized = image.resize(resized_size, Image.Resampling.BICUBIC)
        left = (resized.width - config.size) // 2
        top = (resized.height - config.size) // 2
        cropped = resized.crop((left, top, left + config.size, top + config.size))
        pixels = np.asarray(cropped, dtype=np.float32).transpose(2, 0, 1) / 255.0
        mean = np.asarray(config.mean, dtype=np.float32).reshape(3, 1, 1)
        std = np.asarray(config.std, dtype=np.float32).reshape(3, 1, 1)
        arrays.append((pixels - mean) / std)
    return torch.from_numpy(np.stack(arrays))


def _d1a_v2_split_rows(
    manifest: D1AV2Manifest, split: str
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    rows = tuple(row for row in manifest if row.split == split)
    return tuple(row.item_id for row in rows), tuple(row.class_id for row in rows)


def materialize_d1a_v2_effects(root: Path) -> Path:
    """Materialize first-order full inventories without opening D_test outcomes."""

    output = root / "artifacts/sec6_crossarch/effects.npz"
    if output.is_file():
        manifest_path = root / "artifacts/sec6_crossarch/item_manifest.parquet"
        if not manifest_path.is_file():
            raise D1AEffectRuntimeUnavailable("BLOCKED_D1A_V2_EFFECT_PARENT_MISSING")
        with np.load(output, allow_pickle=False) as cached:
            if (
                "protocol" not in cached.files
                or str(cached["protocol"].item()) != "D-APPLICATION-NECESSITY-V2"
            ):
                raise D1AEffectRuntimeUnavailable("BLOCKED_D1A_V2_EFFECT_PARENT_MISMATCH")
        return output
    try:
        import timm
    except ImportError as error:
        raise D1AEffectRuntimeUnavailable("BLOCKED_D1A_RUNTIME_DEPENDENCY: timm==0.9.16") from error
    manifest, image_root, class_to_index = _d1a_v2_manifest(root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    item_batch_size = max(
        1,
        int(os.environ.get("D1A_ITEM_BATCH_SIZE", os.environ.get("MC_ITEM_BATCH_SIZE", "8"))),
    )
    arrays: dict[str, np.ndarray] = {}
    identities: dict[str, np.ndarray] = {}
    for side in ("base", "derivative"):
        model = _load_d1a_endpoint(timm, D1A_ENDPOINTS[side])
        model = model.to(dtype=torch.float32, device=device).eval()
        parameter_names = d1a_parameter_names("deit" if side == "base" else "swin")
        site_names = _d1a_activation_site_names(side)
        try:
            for split in ("D_mass", "D_role", "D_adj"):
                item_ids, class_ids = _d1a_v2_split_rows(manifest, split)
                weight_chunks: list[torch.Tensor] = []
                activation_chunks: list[torch.Tensor] = []
                weight_ids: tuple[str, ...] | None = None
                activation_ids: tuple[str, ...] | None = None
                for start in range(0, len(item_ids), item_batch_size):
                    stop = min(start + item_batch_size, len(item_ids))
                    inputs = _d1a_v2_image_tensor(image_root, item_ids[start:stop], side).to(
                        device=device
                    )
                    labels = torch.as_tensor(
                        [class_to_index[class_id] for class_id in class_ids[start:stop]],
                        dtype=torch.long,
                        device=device,
                    )

                    def readout(
                        output_value: object,
                        *,
                        registered_labels: torch.Tensor = labels,
                    ) -> torch.Tensor:
                        if not isinstance(output_value, torch.Tensor):
                            raise ValueError("D1a v2 endpoint must return logits")
                        return correct_class_log_probability(output_value, registered_labels)[
                            :, None
                        ]

                    chunk_weight_ids, weight_effects = evaluate_block_first_order_effects(
                        model,
                        (inputs,),
                        parameter_names=parameter_names,
                        readout=readout,
                    )
                    activation_effects = evaluate_d1a_mlp_activation_first_order(
                        model,
                        (inputs,),
                        site_names=site_names,
                        readout=readout,
                        runtime_device_type=device.type,
                        runtime_dtype=torch.float32,
                    )
                    if weight_ids is not None and chunk_weight_ids != weight_ids:
                        raise ValueError("D1a v2 Weight atom order changed across item batches")
                    if activation_ids is not None and activation_effects.atom_ids != activation_ids:
                        raise ValueError("D1a v2 Activation atom order changed across item batches")
                    weight_ids = chunk_weight_ids
                    activation_ids = activation_effects.atom_ids
                    weight_chunks.append(weight_effects.detach().cpu())
                    activation_chunks.append(activation_effects.first_order.detach().cpu())
                assert weight_ids is not None and activation_ids is not None
                arrays[f"{side}_weight_{split[2:].lower()}"] = (
                    torch.cat(weight_chunks, dim=1).numpy().astype(np.float32)
                )
                arrays[f"{side}_activation_{split[2:].lower()}"] = (
                    torch.cat(activation_chunks, dim=1).numpy().astype(np.float32)
                )
                identities[f"{split[2:].lower()}_item_ids"] = np.asarray(item_ids)
                identities[f"{split[2:].lower()}_class_ids"] = np.asarray(class_ids)
            identities[f"{side}_weight_atom_ids"] = np.asarray(weight_ids)
            identities[f"{side}_activation_atom_ids"] = np.asarray(activation_ids)
        finally:
            del model
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".npz.tmp")
    with temporary.open("wb") as handle:
        np.savez(
            handle,
            protocol=np.asarray("D-APPLICATION-NECESSITY-V2"),
            **identities,
            **arrays,
        )
    temporary.replace(output)
    return output


__all__.extend(
    (
        "correct_class_log_probability",
        "d1a_v2_class_role_effects",
        "materialize_d1a_v2_effects",
    )
)


@dataclass(frozen=True, slots=True)
class _D1AV2LevelResult:
    level: str
    source_ids: tuple[str, ...]
    target_ids: tuple[str, ...]
    source_mass: np.ndarray
    target_mass: np.ndarray
    source_profiles: np.ndarray
    target_profiles: np.ndarray
    source_defined_indices: np.ndarray
    target_defined_indices: np.ndarray
    path: object
    sparse: bool


def _require_d1a_v2_transport_inputs(
    directory: Path,
    source_mass: np.ndarray,
    target_mass: np.ndarray,
    source_profiles: np.ndarray,
    target_profiles: np.ndarray,
    *,
    level: str,
    direction: str,
    kappas: tuple[float, ...],
    source_ids: tuple[str, ...],
    target_ids: tuple[str, ...],
    solver_settings: object,
) -> None:
    """Record the exact post-effect transport inputs once, then require them on reuse."""

    from functional_correspondence.experiments.coupling_paths import _require_e4_cache_inputs

    _require_e4_cache_inputs(
        directory,
        "transport-inputs",
        settings={
            "cache_schema": _D1A_V2_TRANSPORT_CACHE_SCHEMA,
            "level": level,
            "direction": direction,
            "kappas": list(kappas),
            "source_ids": list(source_ids),
            "target_ids": list(target_ids),
            "solver_settings": (
                asdict(solver_settings) if is_dataclass(solver_settings) else repr(solver_settings)
            ),
        },
        arrays={
            name: np.ascontiguousarray(np.asarray(values, dtype=np.float64))
            for name, values in (
                ("source_mass", source_mass),
                ("target_mass", target_mass),
                ("source_profiles", source_profiles),
                ("target_profiles", target_profiles),
            )
        },
        error="BLOCKED_D1A_V2_POST_EFFECT_TRANSPORT_INPUTS_DIFFER",
    )


def _d1a_v2_write_transport_progress(path: Path, record: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _d1a_v2_load_sparse_transport_checkpoint(
    path: Path, *, width: int, kappa: float
) -> object | None:
    if not path.is_file():
        return None
    from functional_correspondence.correspondence.partial_ot import SparsePartialCoupling

    try:
        with np.load(path, allow_pickle=False) as cached:
            if (
                str(cached["cache_schema"].item()) != _D1A_V2_TRANSPORT_CACHE_SCHEMA
                or int(cached["width"].item()) != width
                or float(cached["kappa"].item()) != kappa
            ):
                raise ValueError("checkpoint width or kappa differs")
            return SparsePartialCoupling(
                source_index=np.asarray(cached["source_index"], dtype=np.uint32),
                target_index=np.asarray(cached["target_index"], dtype=np.uint32),
                flow=np.asarray(cached["flow"], dtype=np.float64),
                benefit=float(cached["benefit"].item()),
                stage1_benefit=float(cached["stage1_benefit"].item()),
                source_capacity_dual=np.asarray(cached["source_capacity_dual"], dtype=np.float64),
                target_capacity_dual=np.asarray(cached["target_capacity_dual"], dtype=np.float64),
            )
    except (KeyError, OSError, ValueError) as error:
        raise RuntimeError("BLOCKED_D1A_V2_POST_EFFECT_TRANSPORT_CACHE_INVALID") from error


def _d1a_v2_write_sparse_transport_checkpoint(
    path: Path,
    *,
    width: int,
    kappa: float,
    coupling: object,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez(
            handle,
            cache_schema=np.asarray(_D1A_V2_TRANSPORT_CACHE_SCHEMA),
            width=np.asarray(width),
            kappa=np.asarray(kappa),
            source_index=np.asarray(coupling.source_index, dtype=np.uint32),
            target_index=np.asarray(coupling.target_index, dtype=np.uint32),
            flow=np.asarray(coupling.flow, dtype=np.float64),
            benefit=np.asarray(coupling.benefit),
            stage1_benefit=np.asarray(coupling.stage1_benefit),
            source_capacity_dual=np.asarray(coupling.source_capacity_dual, dtype=np.float64),
            target_capacity_dual=np.asarray(coupling.target_capacity_dual, dtype=np.float64),
        )
    temporary.replace(path)


def _d1a_v2_adaptive_activation_path(
    *,
    root: Path,
    source_mass: np.ndarray,
    target_mass: np.ndarray,
    source_profiles: np.ndarray,
    target_profiles: np.ndarray,
    kappas: tuple[float, ...],
    direction: str,
    source_ids: tuple[str, ...],
    target_ids: tuple[str, ...],
    solver_settings: object,
    initial_width: int = 64,
) -> object:
    """Run the image-model sparse estimator with resumable width/kappa units.

    The graph construction, sparse solve, and omitted-edge certificate are the
    shared implementations.  Completed couplings and certified Stage-1
    components both live under one level/direction directory whose recorded
    transport inputs and solver settings must match exactly; only the former
    may satisfy a completed kappa on resume.
    """

    from functional_correspondence.correspondence import partial_ot, profile_retrieval
    from functional_correspondence.experiments.coupling_paths import (
        _load_e4_component_checkpoints,
        _write_e4_component_checkpoint,
    )

    source = profile_retrieval._normalized_exact_profiles(source_profiles, "source")
    target = profile_retrieval._normalized_exact_profiles(target_profiles, "target")
    if source.shape[1] != target.shape[1]:
        raise ValueError("source and target profiles require one shared coordinate axis")
    if not kappas:
        raise ValueError("adaptive exact path requires registered kappas")
    maximum_width = max(len(source), len(target))
    width = min(initial_width, maximum_width)
    if width <= 0:
        raise ValueError("initial_width must be positive")
    checkpoint_root = root / "artifacts/sec6_crossarch/post_effect_transport" / f"activation-{direction}"
    _require_d1a_v2_transport_inputs(
        checkpoint_root,
        source_mass,
        target_mass,
        source,
        target,
        level="activation",
        direction=direction,
        kappas=kappas,
        source_ids=source_ids,
        target_ids=target_ids,
        solver_settings=solver_settings,
    )
    progress_path = checkpoint_root / "activation-progress.json"
    while True:
        graph = profile_retrieval.exact_bidirectional_profile_graph(
            source,
            target,
            width=width,
            source_ids=source_ids,
            target_ids=target_ids,
            block_size=min(256, 4096),
        )
        rows, columns, costs = graph.coo()
        couplings: dict[float, object] = {}
        for completed, kappa in enumerate(kappas, start=1):
            checkpoint = checkpoint_root / f"width-{width}-kappa-{kappa.hex()}.npz"
            coupling = _d1a_v2_load_sparse_transport_checkpoint(
                checkpoint,
                width=width,
                kappa=kappa,
            )
            state = "reused"
            if coupling is None:
                component_checkpoints = _load_e4_component_checkpoints(
                    checkpoint_root,
                    kappa=float(kappa),
                    result_requirement="stage2",
                )

                def write_component_checkpoint(
                    checkpoint: partial_ot.SparseComponentCheckpoint,
                    kappa_value: float = float(kappa),
                ) -> None:
                    _write_e4_component_checkpoint(
                        checkpoint_root,
                        kappa=kappa_value,
                        checkpoint=checkpoint,
                    )

                coupling = partial_ot.solve_sparse_partial_coupling(
                    source_mass,
                    target_mass,
                    rows,
                    columns,
                    costs,
                    kappa=kappa,
                    solver_settings=solver_settings,
                    component_checkpoints=component_checkpoints,
                    on_component_checkpoint=write_component_checkpoint,
                )
                _d1a_v2_write_sparse_transport_checkpoint(
                    checkpoint,
                    width=width,
                    kappa=kappa,
                    coupling=coupling,
                )
                state = "completed"
            couplings[kappa] = coupling
            _d1a_v2_write_transport_progress(
                progress_path,
                {
                    "protocol": "D-APPLICATION-NECESSITY-V2",
                    "cache_schema": _D1A_V2_TRANSPORT_CACHE_SCHEMA,
                    "level": "activation",
                    "direction": direction,
                    "width": width,
                    "completed_kappas": list(kappas[:completed]),
                    "total_kappas": len(kappas),
                },
            )
            print(
                f"d1a.progress: activation width={width} kappa={kappa} "
                f"{state} ({completed}/{len(kappas)})"
            )
        if profile_retrieval._omitted_edges_are_strictly_excluded(
            source,
            target,
            graph,
            couplings,
            tolerance=solver_settings.primary_tolerance,
            query_block_size=256,
            target_block_size=4096,
        ):
            return profile_retrieval.AdaptiveExactSparsePath(graph, couplings, width, True)
        if width == maximum_width:
            raise RuntimeError("UNCERTIFIED_OMITTED_OPTIMAL_FACE_EDGE")
        width = min(2 * width, maximum_width)


def _d1a_v2_profile_cost(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source_norm = np.linalg.norm(source, axis=1)
    target_norm = np.linalg.norm(target, axis=1)
    denominator = source_norm[:, None] * target_norm[None, :]
    cosine = np.divide(
        source @ target.T,
        denominator,
        out=np.full((len(source), len(target)), np.nan),
        where=denominator != 0.0,
    )
    tolerance = 64.0 * np.finfo(np.float64).eps
    if np.any(cosine[np.isfinite(cosine)] < -tolerance) or np.any(
        cosine[np.isfinite(cosine)] > 1.0 + tolerance
    ):
        raise ValueError("NUMERICAL_INVALID_ROLE_COST")
    return 1.0 - np.clip(cosine, 0.0, 1.0)


def _d1a_v2_level_result(
    level: str,
    source_ids: tuple[str, ...],
    target_ids: tuple[str, ...],
    source_mass_effects: np.ndarray,
    target_mass_effects: np.ndarray,
    source_role_effects: np.ndarray,
    target_role_effects: np.ndarray,
    role_class_ids: tuple[str, ...],
    *,
    root: Path,
    solver_settings: object,
) -> _D1AV2LevelResult:
    from functional_correspondence.experiments.image_audits import D1_KAPPAS, vector_amount_and_mass
    from functional_correspondence.experiments.coupling_paths import evaluate_correspondence_path

    _, source_mass = vector_amount_and_mass(source_mass_effects)
    _, target_mass = vector_amount_and_mass(target_mass_effects)
    source_profiles, source_defined = d1a_v2_class_role_effects(source_role_effects, role_class_ids)
    target_profiles, target_defined = d1a_v2_class_role_effects(target_role_effects, role_class_ids)
    source_indices = np.flatnonzero(source_defined)
    target_indices = np.flatnonzero(target_defined)
    if source_indices.size == 0 or target_indices.size == 0:
        raise ValueError("D1a v2 has no positive defined-role mass")
    if level == "weight":
        cost = _d1a_v2_profile_cost(source_profiles, target_profiles)
        path = evaluate_correspondence_path(
            source_mass,
            target_mass,
            cost,
            registered_kappas=D1_KAPPAS,
            source_role_defined=source_defined,
            target_role_defined=target_defined,
        )
        sparse = False
    else:
        # Keep the complete normalized mass while placing undefined-role atoms
        # outside the graph-addressable prefix.  They then remain unmatched,
        # as required, without entering exact profile retrieval.
        source_solver_mass = np.concatenate(
            (source_mass[source_indices], source_mass[~source_defined])
        )
        target_solver_mass = np.concatenate(
            (target_mass[target_indices], target_mass[~target_defined])
        )
        path = _d1a_v2_adaptive_activation_path(
            root=root,
            source_mass=source_solver_mass,
            target_mass=target_solver_mass,
            source_profiles=source_profiles[source_indices],
            target_profiles=target_profiles[target_indices],
            kappas=D1_KAPPAS,
            direction="deit_to_swin",
            source_ids=tuple(source_ids[index] for index in source_indices),
            target_ids=tuple(target_ids[index] for index in target_indices),
            solver_settings=solver_settings,
        )
        sparse = True
    return _D1AV2LevelResult(
        level,
        source_ids,
        target_ids,
        source_mass,
        target_mass,
        source_profiles,
        target_profiles,
        source_indices,
        target_indices,
        path,
        sparse,
    )


def _d1a_v2_flow_vector(
    result: _D1AV2LevelResult, source_index: int, *, reverse: bool = False
) -> np.ndarray:
    from functional_correspondence.experiments.image_audits import D1_PRIMARY_KAPPA

    if not result.sparse:
        point = next(point for point in result.path.points if point.kappa == D1_PRIMARY_KAPPA)
        return (
            np.asarray(point.coupling[:, source_index], dtype=np.float64)
            if reverse
            else np.asarray(point.coupling[source_index], dtype=np.float64)
        )
    coupling = result.path.couplings[D1_PRIMARY_KAPPA]
    source_defined = result.target_defined_indices if reverse else result.source_defined_indices
    target_defined = result.source_defined_indices if reverse else result.target_defined_indices
    values = np.zeros(
        len(result.source_ids) if reverse else len(result.target_ids), dtype=np.float64
    )
    location = np.flatnonzero(source_defined == source_index)
    if location.size == 0:
        return values
    local_source = int(location[0])
    rows = coupling.target_index if reverse else coupling.source_index
    columns = coupling.source_index if reverse else coupling.target_index
    selected = rows == local_source
    np.add.at(values, target_defined[columns[selected]], coupling.flow[selected])
    return values


def _d1a_v2_selected_sources(result: _D1AV2LevelResult, *, reverse: bool) -> tuple[int, ...]:
    identifiers = result.target_ids if reverse else result.source_ids
    totals = [
        float(np.sum(_d1a_v2_flow_vector(result, index, reverse=reverse)))
        for index in range(len(identifiers))
    ]
    return tuple(
        sorted(
            (index for index, value in enumerate(totals) if value > 0.0),
            key=lambda index: (-totals[index], identifiers[index].encode("utf-8")),
        )[:5]
    )


@contextmanager
def _d1a_v2_weight_support(
    model: torch.nn.Module, atom_ids: tuple[str, ...], coefficients: np.ndarray
) -> Iterator[None]:
    parameters = dict(model.named_parameters())
    names = _parameter_names(atom_ids)
    values = np.asarray(coefficients, dtype=np.float64)
    if values.shape != (len(names),) or np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("D1a v2 weight coefficients are invalid")
    originals = tuple(parameters[name].detach().clone() for name in names)
    try:
        with torch.no_grad():
            for name, coefficient in zip(names, values, strict=True):
                parameters[name].mul_(1.0 - float(coefficient))
        yield
    finally:
        with torch.no_grad():
            for name, original in zip(names, originals, strict=True):
                parameters[name].copy_(original)


def _d1a_v2_exact_support(
    model: torch.nn.Module,
    side: D1ASide,
    level: str,
    atom_ids: tuple[str, ...],
    coefficients: np.ndarray,
    inputs: torch.Tensor,
    labels: torch.Tensor,
) -> np.ndarray:
    def readout(output: object) -> torch.Tensor:
        if not isinstance(output, torch.Tensor):
            raise ValueError("D1a v2 endpoint must return logits")
        return correct_class_log_probability(output, labels)[:, None]

    with torch.no_grad():
        natural = readout(model(inputs)).detach()
        if level == "weight":
            context = _d1a_v2_weight_support(model, atom_ids, coefficients)
            with context:
                removed = readout(model(inputs)).detach()
        else:
            sites = _d1a_activation_sites(
                model,
                tuple(
                    dict.fromkeys(_parse_d1a_activation_atom(atom_id)[0] for atom_id in atom_ids)
                ),
            )
            fc2_by_site = {site_name: fc2 for site_name, _module, fc2 in sites}
            with ExitStack() as stack:
                for atom_id, coefficient in zip(atom_ids, coefficients, strict=True):
                    site_name, channel = _parse_d1a_activation_atom(atom_id)
                    stack.enter_context(
                        _remove_d1a_mlp_channel(
                            fc2_by_site[site_name],
                            channel=channel,
                            strength=float(coefficient),
                        )
                    )
                removed = readout(model(inputs)).detach()
    return (natural - removed).to(dtype=torch.float64, device="cpu").numpy()


def _d1a_v2_pairwise(
    source_profile: np.ndarray,
    target_profiles: np.ndarray,
    target_ids: tuple[str, ...],
    count: int,
) -> tuple[str, ...]:
    costs = _d1a_v2_profile_cost(source_profile[None, :], target_profiles)[0]
    return tuple(
        target_ids[index]
        for index in sorted(
            (index for index in range(len(target_ids)) if np.isfinite(costs[index])),
            key=lambda index: (costs[index], target_ids[index].encode("utf-8")),
        )[:count]
    )


def run_d1a_job(  # noqa: F811
    root: Path,
    *,
    materialize_effects: Callable[[Path], D1AEffectBank | D1AEffectBundle] | None = None,
) -> int:
    """Run the full-inventory, 50-class image effect-bank audit."""

    # An injected effect bundle is accepted only as a unit-test seam.
    if materialize_effects is not None:
        try:
            _write_raw(materialize_effects(root), root / "results/sec6_crossarch/effect_bank_audit/raw.parquet")
        except D1AEffectRuntimeUnavailable as error:
            print(f"d1a.run: {error.status}")
            return 2
        return 0
    from functional_correspondence.correspondence.partial_ot import (
        load_registered_transport_solver_settings,
    )
    from functional_correspondence.experiments.image_audits import (
        D1_KAPPAS,
        D1_PRIMARY_KAPPA,
        exact_adjudication_metrics,
        fit_simplex_min_norm,
        minimum_flow_prefix,
    )

    try:
        effects_path = materialize_d1a_v2_effects(root)
        manifest, image_root, class_to_index = _d1a_v2_manifest(root)
        with np.load(effects_path, allow_pickle=False) as source:
            if str(source["protocol"].item()) != "D-APPLICATION-NECESSITY-V2":
                raise ValueError("D1a v2 effect protocol differs")
            arrays = {
                key: np.asarray(source[key], dtype=np.float64)
                for key in source.files
                if key.endswith(("_mass", "_role", "_adj"))
            }
            ids = {
                (side, level): tuple(
                    str(value) for value in source[f"{side}_{level}_atom_ids"].tolist()
                )
                for side in ("base", "derivative")
                for level in ("weight", "activation")
            }
            role_classes = tuple(str(value) for value in source["role_class_ids"].tolist())
        solver_settings = load_registered_transport_solver_settings(root)
        results = {
            level: _d1a_v2_level_result(
                level,
                ids[("base", level)],
                ids[("derivative", level)],
                arrays[f"base_{level}_mass"],
                arrays[f"derivative_{level}_mass"],
                arrays[f"base_{level}_role"],
                arrays[f"derivative_{level}_role"],
                role_classes,
                root=root,
                solver_settings=solver_settings,
            )
            for level in ("weight", "activation")
        }
    except (D1AEffectRuntimeUnavailable, OSError, KeyError, RuntimeError, ValueError) as error:
        status = error.status if isinstance(error, D1AEffectRuntimeUnavailable) else str(error)
        print(f"d1a.run: {status}")
        return 2

    cases: list[dict[str, object]] = []
    for level, result in results.items():
        for reverse in (False, True):
            source_ids = result.target_ids if reverse else result.source_ids
            target_ids = result.source_ids if reverse else result.target_ids
            source_profiles = result.target_profiles if reverse else result.source_profiles
            target_profiles = result.source_profiles if reverse else result.target_profiles
            for source_index in _d1a_v2_selected_sources(result, reverse=reverse):
                flow = _d1a_v2_flow_vector(result, source_index, reverse=reverse)
                pot = minimum_flow_prefix(target_ids, flow)
                pairwise = _d1a_v2_pairwise(
                    source_profiles[source_index], target_profiles, target_ids, len(pot)
                )
                cases.append(
                    {
                        "level": level,
                        "reverse": reverse,
                        "source_index": source_index,
                        "source_atom_id": source_ids[source_index],
                        "pot": pot,
                        "pairwise": pairwise,
                        "outgoing_flow": float(np.sum(flow, dtype=np.float64)),
                    }
                )

    try:
        import timm

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        models = {
            side: _load_d1a_endpoint(timm, D1A_ENDPOINTS[side])
            .to(dtype=torch.float32, device=device)
            .eval()
            for side in ("base", "derivative")
        }
        split_inputs: dict[tuple[str, str], tuple[torch.Tensor, torch.Tensor]] = {}
        for side in ("base", "derivative"):
            for split in ("D_adj", "D_test"):
                item_ids, class_ids = _d1a_v2_split_rows(manifest, split)
                split_inputs[(side, split)] = (
                    _d1a_v2_image_tensor(image_root, item_ids, side).to(device=device),
                    torch.as_tensor(
                        [class_to_index[class_id] for class_id in class_ids], dtype=torch.long
                    ),
                )
        calibration_atoms: dict[str, set[str]] = {"base": set(), "derivative": set()}
        for case in cases:
            if case["level"] != "weight":
                continue
            source_side = "derivative" if case["reverse"] else "base"
            target_side = "base" if case["reverse"] else "derivative"
            calibration_atoms[source_side].add(str(case["source_atom_id"]))
            calibration_atoms[target_side].update(case["pot"])
            calibration_atoms[target_side].update(case["pairwise"])
        selected_weight_dose: float | None = None
        calibration_rows: list[dict[str, object]] = []
        for dose in (2.0**-8, 2.0**-10, 2.0**-12):
            passes = True
            defined_count = 0
            dose_rows: list[dict[str, object]] = []
            for side in ("base", "derivative"):
                adj_inputs, adj_labels = split_inputs[(side, "D_adj")]
                atom_order = ids[(side, "weight")]
                ordered_calibration_atoms = sorted(
                    calibration_atoms[side], key=lambda value: value.encode("utf-8")
                )
                for atom_id in ordered_calibration_atoms:
                    atom_index = atom_order.index(atom_id)
                    first = arrays[f"{side}_weight_adj"][atom_index]
                    energy = float(np.sum(first * first, dtype=np.float64))
                    if energy == 0.0:
                        dose_rows.append(
                            {
                                "epsilon": dose,
                                "side": side,
                                "atom_id": atom_id,
                                "status": "UNAVAILABLE_ZERO_FIRST_ORDER_ENERGY",
                                "relative_error": None,
                                "cosine": None,
                            }
                        )
                        continue
                    observed = (
                        _d1a_v2_exact_support(
                            models[side],
                            side,
                            "weight",
                            (atom_id,),
                            np.asarray([dose]),
                            adj_inputs,
                            adj_labels,
                        )
                        / dose
                    )
                    relative_error = float(np.linalg.norm(observed - first) / np.linalg.norm(first))
                    cosine = float(
                        np.sum(observed * first, dtype=np.float64)
                        / (np.linalg.norm(observed) * np.linalg.norm(first))
                    )
                    defined_count += 1
                    atom_passes = relative_error <= 0.10 and cosine >= 0.99
                    passes = passes and atom_passes
                    dose_rows.append(
                        {
                            "epsilon": dose,
                            "side": side,
                            "atom_id": atom_id,
                            "status": "DEFINED",
                            "relative_error": relative_error,
                            "cosine": cosine,
                            "passes": atom_passes,
                        }
                    )
            calibration_rows.extend(dose_rows)
            if passes and defined_count > 0:
                selected_weight_dose = dose
                break
        calibration_path = root / "artifacts/sec6_crossarch/weight_dose_calibration.json"
        calibration_path.parent.mkdir(parents=True, exist_ok=True)
        calibration_path.write_text(
            json.dumps(
                {
                    "status": (
                        "selected"
                        if selected_weight_dose is not None
                        else "UNAVAILABLE_NO_LINEAR_D1A_WEIGHT_DOSE"
                    ),
                    "epsilon": selected_weight_dose,
                    "rows": calibration_rows,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n",
            encoding="utf-8",
        )
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"d1a.run: EXECUTION_FAILURE: {error}")
        return 2

    rows: list[dict[str, object]] = []
    for level, result in results.items():
        for kappa in D1_KAPPAS:
            transported = (
                float(np.sum(result.path.couplings[kappa].flow, dtype=np.float64))
                if result.sparse
                else next(
                    point.transported_mass for point in result.path.points if point.kappa == kappa
                )
            )
            rows.append(
                {
                    "kind": "path",
                    "protocol": "D-APPLICATION-NECESSITY-V2",
                    "causal_level": level,
                    "direction": "deit_to_swin",
                    "source_atom_id": None,
                    "method": "partial_ot",
                    "support_atom_ids": None,
                    "support_size": None,
                    "kappa": kappa,
                    "transported_mass": transported,
                    "normalized_error": None,
                    "signed_alignment": None,
                    "status": "DEFINED",
                    "reason": None,
                }
            )
    try:
        for case in cases:
            level = str(case["level"])
            reverse = bool(case["reverse"])
            source_side: D1ASide = "derivative" if reverse else "base"
            target_side: D1ASide = "base" if reverse else "derivative"
            source_index = int(case["source_index"])
            source_atom_id = str(case["source_atom_id"])
            dose = selected_weight_dose if level == "weight" else 1.0
            if dose is None:
                for method in ("partial_ot", "pairwise"):
                    chosen_support = case["pot" if method == "partial_ot" else "pairwise"]
                    rows.append(
                        {
                            "kind": "adjudication",
                            "protocol": "D-APPLICATION-NECESSITY-V2",
                            "causal_level": level,
                            "direction": f"{source_side}_to_{target_side}",
                            "source_atom_id": source_atom_id,
                            "method": method,
                            "support_atom_ids": json.dumps(chosen_support),
                            "support_size": len(chosen_support),
                            "kappa": D1_PRIMARY_KAPPA,
                            "transported_mass": case["outgoing_flow"],
                            "normalized_error": None,
                            "signed_alignment": None,
                            "status": "UNAVAILABLE_NO_LINEAR_D1A_WEIGHT_DOSE",
                            "reason": None,
                        }
                    )
                continue
            source_test_inputs, source_test_labels = split_inputs[(source_side, "D_test")]
            source_test = _d1a_v2_exact_support(
                models[source_side],
                source_side,
                level,
                (source_atom_id,),
                np.asarray([dose]),
                source_test_inputs,
                source_test_labels,
            )
            source_adj = arrays[f"{source_side}_{level}_adj"][source_index]
            for method, support_ids in (
                ("partial_ot", case["pot"]),
                ("pairwise", case["pairwise"]),
            ):
                target_order = ids[(target_side, level)]
                target_indices = tuple(target_order.index(atom_id) for atom_id in support_ids)
                fit = fit_simplex_min_norm(
                    source_adj,
                    arrays[f"{target_side}_{level}_adj"][np.asarray(target_indices)],
                    total_dose=float(dose),
                )
                target_test_inputs, target_test_labels = split_inputs[(target_side, "D_test")]
                target_test = _d1a_v2_exact_support(
                    models[target_side],
                    target_side,
                    level,
                    support_ids,
                    fit.coefficients,
                    target_test_inputs,
                    target_test_labels,
                )
                metrics = exact_adjudication_metrics(source_test, target_test)
                rows.append(
                    {
                        "kind": "adjudication",
                        "protocol": "D-APPLICATION-NECESSITY-V2",
                        "causal_level": level,
                        "direction": f"{source_side}_to_{target_side}",
                        "source_atom_id": source_atom_id,
                        "method": method,
                        "support_atom_ids": json.dumps(support_ids),
                        "support_size": len(support_ids),
                        "coefficients": json.dumps(fit.coefficients.tolist()),
                        "kappa": D1_PRIMARY_KAPPA,
                        "transported_mass": case["outgoing_flow"],
                        "normalized_error": metrics.normalized_error,
                        "signed_alignment": metrics.signed_alignment,
                        "status": metrics.status,
                        "reason": None,
                    }
                )
        fields = sorted(set().union(*(row.keys() for row in rows)))
        rectangular = [{field: row.get(field) for field in fields} for row in rows]
        write_parquet_atomic(pa.Table.from_pylist(rectangular), root / "results/sec6_crossarch/effect_bank_audit/raw.parquet")
    except (RuntimeError, ValueError) as error:
        print(f"d1a.run: EXECUTION_FAILURE: {error}")
        return 2
    finally:
        for model in models.values():
            del model
    return 0
