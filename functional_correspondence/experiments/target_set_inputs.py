"""Section 5.2 target-set helpers: fixed-support selection, screened oracle, and transfer evaluation."""

from __future__ import annotations

# NumPy reductions expose dynamic scalar types to the type checker.
# pyright: reportAny=false, reportUnknownArgumentType=false
from collections.abc import Callable
from pathlib import Path


from functional_correspondence.exact_removal_items import resolved_exact_e5_items
from functional_correspondence.inputs import (
    InputMaterializationError,
    validate_common_manifest,
)


class _E5NotReadyError(Exception):
    """An operational target-set input has not been materialized yet."""


def _default_e5_atom_enumerator(endpoint: object, level: str) -> tuple[object, ...]:
    from functional_correspondence.atoms.native import (
        enumerate_native_activation_atoms,
        enumerate_native_weight_slices,
    )

    model = getattr(endpoint, "model", None)
    if level == "activation":
        return tuple(enumerate_native_activation_atoms(model))
    if level == "weight":
        return tuple(enumerate_native_weight_slices(model))
    raise ValueError("E5 causal level is invalid")


def _default_e5_item_builder(
    root: Path,
) -> Callable[[object, tuple[str, ...], str], dict[str, object]]:
    config_path = root / "configs" / "experiment.yaml"
    try:
        import yaml

        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        manifest_path = Path(config["datasets"]["final_common_manifest"]["path"])
        manifest = validate_common_manifest(manifest_path, config_path)
    except (OSError, KeyError, TypeError, yaml.YAMLError, InputMaterializationError) as error:
        raise _E5NotReadyError("PENDING_FROZEN_E5_ITEM_MANIFEST") from error
    held_out = resolved_exact_e5_items(root, manifest)
    evidence_by_id = {evidence.stable_id: evidence for evidence in held_out.items}

    def build(endpoint: object, item_ids: tuple[str, ...], lens: str) -> dict[str, object]:
        from functional_correspondence.model_effect_runtime import tokenized_registered_item

        endpoint_id = getattr(endpoint, "endpoint_id", None)
        tokenizer = getattr(endpoint, "tokenizer", None)
        input_device = getattr(endpoint, "input_device", None)
        if not isinstance(endpoint_id, str) or input_device is None:
            raise ValueError("E5 endpoint loader returned an invalid endpoint")
        items: dict[str, object] = {}
        for item_id in item_ids:
            try:
                evidence = evidence_by_id[item_id]
                scored = dict(evidence.scored_intervals_by_endpoint)[endpoint_id]
            except KeyError as error:
                raise ValueError("frozen E5 item lacks endpoint evidence") from error
            items[item_id] = tokenized_registered_item(
                tokenizer,
                canonical_utf8=evidence.canonical_utf8,
                lens=lens,  # type: ignore[arg-type]
                assistant_intervals=evidence.assistant_intervals,
                registered_scored_intervals=scored,
                device=input_device,
            )
        return items

    return build
