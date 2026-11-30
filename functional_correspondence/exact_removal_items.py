"""Direct-N held-out item inventory layered over the common lens manifest.

The held-out removal runs see only the resolved ordered item axes; how the
inventory was first built is not part of this module.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from functional_correspondence.inputs import (
    CommonLensManifest,
    InputMaterializationError,
    TokenizedItemEvidence,
)

_VERSION = "where-function-goes/exact-e5-items/v1"
DEFAULT_ITEMS_NAME = "exact_removal_items.json"


@dataclass(frozen=True, slots=True)
class ExactE5Items:
    """One direct item inventory for held-out exact-removal runs."""

    split_ids: Mapping[str, Mapping[str, tuple[str, ...]]]
    items: tuple[TokenizedItemEvidence, ...]


def _parse_item(value: object) -> TokenizedItemEvidence:
    if not isinstance(value, dict):
        raise ValueError("item is not an object")
    expected = {
        "stable_id",
        "canonical_utf8_hex",
        "assistant_intervals",
        "valid_by_endpoint",
        "scored_intervals_by_endpoint",
    }
    if set(value) != expected:
        raise ValueError("item fields differ")
    return TokenizedItemEvidence(
        stable_id=str(value["stable_id"]),
        canonical_utf8=bytes.fromhex(str(value["canonical_utf8_hex"])),
        assistant_intervals=tuple(tuple(pair) for pair in value["assistant_intervals"]),
        valid_by_endpoint=tuple(tuple(record) for record in value["valid_by_endpoint"]),
        scored_intervals_by_endpoint=tuple(
            (str(endpoint_id), tuple(tuple(pair) for pair in intervals))
            for endpoint_id, intervals in value["scored_intervals_by_endpoint"]
        ),
    )


def load_exact_e5_items(
    path: Path, *, parent_manifest: CommonLensManifest
) -> ExactE5Items:
    """Load a direct-N item inventory and validate it against its parent lens manifest."""

    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise ValueError("item inventory is not an object")
        if document.get("authority_version") != _VERSION:
            raise ValueError("item inventory version differs")
        raw_splits = document.get("split_ids")
        raw_items = document.get("items")
        if not isinstance(raw_splits, dict) or not isinstance(raw_items, list):
            raise ValueError("item inventory axes are absent")
        parsed: dict[str, Mapping[str, tuple[str, ...]]] = {}
        allocated: list[str] = []
        for lens in ("general", "instruction"):
            lens_splits = raw_splits.get(lens)
            if not isinstance(lens_splits, dict) or set(lens_splits) != {"D_exact", "D_E5"}:
                raise ValueError(f"{lens} split fields differ")
            values: dict[str, tuple[str, ...]] = {}
            for name in ("D_exact", "D_E5"):
                ids = lens_splits.get(name)
                if not isinstance(ids, list) or not ids or not all(
                    isinstance(item_id, str) and item_id for item_id in ids
                ):
                    raise ValueError(f"{lens}:{name} IDs are invalid")
                values[name] = tuple(ids)
                allocated.extend(ids)
            parsed[lens] = MappingProxyType(values)
        if len(allocated) != len(set(allocated)):
            raise ValueError("direct item axes overlap")
        forbidden = {
            item_id
            for lens in ("general", "instruction")
            for name in ("D_mass", "D_role", "D_parity")
            for item_id in parent_manifest.split_ids[lens][name]
        }
        if forbidden.intersection(allocated):
            raise ValueError("direct held-out axes overlap E4 or parity items")
        items = tuple(_parse_item(value) for value in raw_items)
        items_by_id = {item.stable_id: item for item in items}
        if len(items_by_id) != len(items) or set(items_by_id) != set(allocated):
            raise ValueError("item evidence is not the exact allocated union")
        endpoint_ids = tuple(endpoint.endpoint_id for endpoint in parent_manifest.endpoints)
        for item in items:
            if tuple(record[0] for record in item.valid_by_endpoint) != endpoint_ids or not all(
                bool(record[1]) for record in item.valid_by_endpoint
            ):
                raise ValueError("item is not valid under all historical endpoints")
            if tuple(record[0] for record in item.scored_intervals_by_endpoint) != endpoint_ids:
                raise ValueError("item scored endpoint order differs")
        return ExactE5Items(MappingProxyType(parsed), items)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise InputMaterializationError(
            "INVALID_EXACT_E5_ITEMS", str(error)
        ) from error


def resolved_exact_e5_items(
    root: Path, parent_manifest: CommonLensManifest
) -> ExactE5Items:
    """Return direct-N axes, falling back to the original 32-item axes."""

    path = root / "inputs" / DEFAULT_ITEMS_NAME
    if path.is_file():
        return load_exact_e5_items(path, parent_manifest=parent_manifest)
    split_ids = MappingProxyType(
        {
            lens: MappingProxyType(
                {
                    "D_exact": tuple(parent_manifest.split_ids[lens]["D_exact"]),
                    # Minimal test fixtures may omit D_E5.  The target-set runs
                    # reject an empty axis before execution.
                    "D_E5": tuple(parent_manifest.split_ids[lens].get("D_E5", ())),
                }
            )
            for lens in ("general", "instruction")
        }
    )
    selected = {
        item_id
        for lens in ("general", "instruction")
        for name in ("D_exact", "D_E5")
        for item_id in split_ids[lens][name]
    }
    items = tuple(
        item
        for item in getattr(parent_manifest, "items", ())
        if item.stable_id in selected
    )
    return ExactE5Items(split_ids, items)
