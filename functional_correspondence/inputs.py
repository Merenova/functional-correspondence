"""Immutable, all-endpoint executable input manifests for the lens campaign."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

_SEED_NAMESPACE = b"where-function-goes/v1/"
_MANIFEST_VERSION = "where-function-goes/common-lens-manifest/v1"
_MANIFEST_FIELDS = frozenset(
    {
        "endpoints",
        "items",
        "manifest_version",
        "split_ids",
    }
)
_ENDPOINT_FIELDS = frozenset(
    {
        "endpoint_id",
        "repository",
        "revision",
        "runtime_class",
    }
)
_ENDPOINT_REGISTRY_FIELDS = frozenset(
    {
        "endpoint_id",
        "repository",
        "revision",
        "runtime_class",
    }
)
_ITEM_FIELDS = frozenset(
    {
        "assistant_intervals",
        "canonical_utf8_hex",
        "scored_intervals_by_endpoint",
        "stable_id",
        "valid_by_endpoint",
    }
)


class InputMaterializationError(RuntimeError):
    """A frozen-input failure that must remain distinct from a successful manifest."""

    def __init__(self, status: str, reason: str) -> None:
        self.status = status
        self.reason = reason
        super().__init__(f"{status}: {reason}")


@dataclass(frozen=True, slots=True)
class EndpointIdentity:
    endpoint_id: str
    repository: str
    revision: str
    runtime_class: str


@dataclass(frozen=True, slots=True)
class TokenizedItemEvidence:
    stable_id: str
    canonical_utf8: bytes
    assistant_intervals: tuple[tuple[int, int], ...]
    valid_by_endpoint: tuple[tuple[str, bool, str | None], ...]
    scored_intervals_by_endpoint: tuple[tuple[str, tuple[tuple[int, int], ...]], ...]


@dataclass(frozen=True, slots=True)
class CommonLensManifest:
    endpoints: tuple[EndpointIdentity, ...]
    split_ids: Mapping[str, Mapping[str, tuple[str, ...]]]
    items: tuple[TokenizedItemEvidence, ...]


@dataclass(frozen=True, slots=True)
class CandidateItem:
    """One canonical source item before all-endpoint tokenizer preflight."""

    lens: str
    stable_id: str
    canonical_utf8: bytes
    assistant_intervals: tuple[tuple[int, int], ...] = ()


TokenizerOffsets = Callable[[EndpointIdentity, CandidateItem], Sequence[tuple[int, int]]]


def derive_seed(campaign_seed: int, label: str) -> int:
    """Derive the registered uint64 ranking seed."""

    if not isinstance(campaign_seed, int) or isinstance(campaign_seed, bool) or campaign_seed < 0:
        raise ValueError("campaign seed must be a nonnegative integer")
    if not isinstance(label, str) or not label:
        raise ValueError("ranking label must be nonempty text")
    payload = _SEED_NAMESPACE + str(campaign_seed).encode("ascii") + b"/" + label.encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _endpoint_document(endpoint: EndpointIdentity) -> dict[str, Any]:
    return {
        "endpoint_id": endpoint.endpoint_id,
        "repository": endpoint.repository,
        "revision": endpoint.revision,
        "runtime_class": endpoint.runtime_class,
    }


def _item_document(item: TokenizedItemEvidence) -> dict[str, Any]:
    return {
        "stable_id": item.stable_id,
        "canonical_utf8_hex": item.canonical_utf8.hex(),
        "assistant_intervals": [list(interval) for interval in item.assistant_intervals],
        "valid_by_endpoint": [list(record) for record in item.valid_by_endpoint],
        "scored_intervals_by_endpoint": [
            [endpoint_id, [list(interval) for interval in intervals]]
            for endpoint_id, intervals in item.scored_intervals_by_endpoint
        ],
    }


def _manifest_payload(manifest: CommonLensManifest) -> dict[str, Any]:
    return {
        "manifest_version": _MANIFEST_VERSION,
        "endpoints": [_endpoint_document(endpoint) for endpoint in manifest.endpoints],
        "split_ids": {
            lens: {name: list(ids) for name, ids in splits.items()}
            for lens, splits in manifest.split_ids.items()
        },
        "items": [_item_document(item) for item in manifest.items],
    }


def _freeze_splits(
    split_ids: Mapping[str, Mapping[str, tuple[str, ...]]],
) -> Mapping[str, Mapping[str, tuple[str, ...]]]:
    return MappingProxyType(
        {
            lens: MappingProxyType({name: tuple(ids) for name, ids in splits.items()})
            for lens, splits in split_ids.items()
        }
    )


def _require_mapping(value: Any, description: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise InputMaterializationError(
            "MANIFEST_VALIDATION_FAILED", f"{description} must be a mapping"
        )
    return value


def _require_exact_fields(
    value: Any, expected: frozenset[str], description: str
) -> Mapping[str, Any]:
    mapping = _require_mapping(value, description)
    if frozenset(mapping) != expected:
        raise InputMaterializationError(
            "MANIFEST_VALIDATION_FAILED",
            f"{description} fields differ from the frozen schema",
        )
    return mapping


def _require_fields(value: Any, required: frozenset[str], description: str) -> Mapping[str, Any]:
    mapping = _require_mapping(value, description)
    if not required <= frozenset(mapping):
        raise InputMaterializationError(
            "MANIFEST_VALIDATION_FAILED",
            f"{description} lacks fields of the frozen schema",
        )
    return mapping


def _validate_candidate_shape(candidate: CandidateItem, minimum: int, maximum: int) -> str | None:
    if not isinstance(candidate.canonical_utf8, bytes):
        return "canonical_utf8_not_bytes"
    try:
        candidate.canonical_utf8.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return "canonical_utf8_not_strict_utf8"
    if not minimum <= len(candidate.canonical_utf8) <= maximum:
        return "canonical_length_out_of_range"
    previous = 0
    for start, end in candidate.assistant_intervals:
        if not 0 <= start < end <= len(candidate.canonical_utf8) or start < previous:
            return "invalid_assistant_intervals"
        previous = end
    if candidate.lens == "instruction" and not candidate.assistant_intervals:
        return "missing_assistant_intervals"
    if candidate.lens == "general" and candidate.assistant_intervals:
        return "general_item_has_assistant_intervals"
    return None


def canonical_byte_intervals(
    canonical_utf8: bytes, offsets: Sequence[tuple[int, int]]
) -> tuple[tuple[int, int], ...]:
    """Map tokenizer character offsets to canonical, contiguous UTF-8 byte spans."""

    try:
        text = canonical_utf8.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise ValueError("unmappable") from error
    byte_offsets = [0]
    for character in text:
        byte_offsets.append(byte_offsets[-1] + len(character.encode("utf-8")))
    result: list[tuple[int, int]] = []
    previous_end = 0
    for index, offset in enumerate(offsets):
        if not isinstance(offset, tuple) or len(offset) != 2:
            raise ValueError("inconsistent")
        start, end = offset
        if not isinstance(start, int) or not isinstance(end, int):
            raise ValueError("inconsistent")
        if start < 0 or end > len(text):
            raise ValueError("unmappable")
        if start >= end:
            raise ValueError("zero_width" if index == 0 else "inconsistent")
        if index and start < previous_end:
            raise ValueError("non_monotone")
        if start != previous_end:
            raise ValueError("inconsistent")
        result.append((byte_offsets[start], byte_offsets[end]))
        previous_end = end
    if not result or previous_end != len(text):
        raise ValueError("inconsistent")
    return tuple(result)


def _preflight_candidate(
    candidate: CandidateItem,
    endpoints: Sequence[EndpointIdentity],
    tokenize: TokenizerOffsets,
    minimum: int,
    maximum: int,
) -> TokenizedItemEvidence:
    shape_error = _validate_candidate_shape(candidate, minimum, maximum)
    if shape_error is not None:
        return TokenizedItemEvidence(candidate.stable_id, candidate.canonical_utf8, (), (), ())
    validity: list[tuple[str, bool, str | None]] = []
    scored: list[tuple[str, tuple[tuple[int, int], ...]]] = []
    for endpoint in endpoints:
        try:
            intervals = canonical_byte_intervals(
                candidate.canonical_utf8, tuple(tokenize(endpoint, candidate))
            )
            if candidate.lens == "instruction":
                intervals = tuple(
                    interval
                    for interval in intervals
                    if any(
                        interval[0] < end and start < interval[1]
                        for start, end in candidate.assistant_intervals
                    )
                )
            if not intervals:
                raise ValueError("no_scored_tokens")
        except (TypeError, ValueError) as error:
            validity.append((endpoint.endpoint_id, False, str(error)))
        else:
            validity.append((endpoint.endpoint_id, True, None))
            scored.append((endpoint.endpoint_id, intervals))
    return TokenizedItemEvidence(
        stable_id=candidate.stable_id,
        canonical_utf8=candidate.canonical_utf8,
        assistant_intervals=candidate.assistant_intervals,
        valid_by_endpoint=tuple(validity),
        scored_intervals_by_endpoint=tuple(scored),
    )


def build_common_manifest_from_ranked(
    config: Mapping[str, Any],
    endpoints: Sequence[EndpointIdentity],
    candidates: Mapping[str, Iterable[CandidateItem]],
    tokenize: TokenizerOffsets,
) -> CommonLensManifest:
    """Allocate from already deduplicated, frozen-ranked candidate streams."""

    datasets = _require_mapping(config.get("datasets"), "datasets")
    length = _require_mapping(datasets.get("canonical_length_bytes"), "canonical_length_bytes")
    counts = _require_mapping(datasets.get("counts_per_lens"), "counts_per_lens")
    split_order = tuple(datasets.get("split_order", ()))
    if split_order != ("D_mass", "D_role", "D_exact", "D_E5"):
        raise InputMaterializationError("MANIFEST_VALIDATION_FAILED", "unregistered split order")
    if any(not isinstance(counts.get(name), int) or counts[name] <= 0 for name in split_order):
        raise InputMaterializationError(
            "MANIFEST_VALIDATION_FAILED", "split counts must be positive integers"
        )
    if len(endpoints) != 8 or len({endpoint.endpoint_id for endpoint in endpoints}) != 8:
        raise InputMaterializationError(
            "PROVENANCE_CONFLICT", "exactly eight distinct endpoints are required"
        )
    minimum, maximum = length.get("minimum"), length.get("maximum")
    if (
        not isinstance(minimum, int)
        or not isinstance(maximum, int)
        or minimum <= 0
        or minimum > maximum
    ):
        raise InputMaterializationError(
            "MANIFEST_VALIDATION_FAILED", "invalid canonical byte bounds"
        )

    required = sum(int(counts[name]) for name in split_order) + 1
    splits: dict[str, dict[str, tuple[str, ...]]] = {}
    selected: list[TokenizedItemEvidence] = []
    for lens in ("general", "instruction"):
        valid: list[TokenizedItemEvidence] = []
        reasons: set[str] = set()
        for candidate in candidates.get(lens, ()):
            if candidate.lens != lens:
                raise InputMaterializationError(
                    "PROVENANCE_CONFLICT", f"mixed lens candidates in {lens}"
                )
            evidence = _preflight_candidate(candidate, endpoints, tokenize, minimum, maximum)
            if len(evidence.valid_by_endpoint) == len(endpoints) and all(
                is_valid for _, is_valid, _ in evidence.valid_by_endpoint
            ):
                valid.append(evidence)
                if len(valid) == required:
                    break
            else:
                reasons.update(
                    reason
                    for _, is_valid, reason in evidence.valid_by_endpoint
                    if not is_valid and reason is not None
                )
        if len(valid) < required:
            raise InputMaterializationError(
                "INSUFFICIENT_GLOBALLY_VALID_ITEMS",
                (
                    f"{lens} has {len(valid)} globally valid items; {required} required; "
                    f"invalid={','.join(sorted(reasons))}"
                ),
            )
        cursor = 0
        lens_splits: dict[str, tuple[str, ...]] = {}
        for split_name in split_order:
            count = int(counts[split_name])
            lens_splits[split_name] = tuple(
                item.stable_id for item in valid[cursor : cursor + count]
            )
            cursor += count
        lens_splits["D_parity"] = (valid[cursor].stable_id,)
        splits[lens] = lens_splits
        selected.extend(valid)

    return CommonLensManifest(tuple(endpoints), _freeze_splits(splits), tuple(selected))


def write_common_manifest(path: Path, manifest: CommonLensManifest) -> None:
    """Atomically write the manifest."""

    document = _manifest_payload(manifest)
    encoded = json.dumps(document, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(encoded)
    temporary.replace(path)


def _registered_endpoints(config: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    models = _require_mapping(config.get("models"), "models")
    edges = _require_mapping(models.get("edges"), "models.edges")
    values: list[tuple[str, str]] = []
    for edge in edges.values():
        edge_mapping = _require_mapping(edge, "edge")
        for role in ("base", "sft"):
            endpoint = _require_mapping(edge_mapping.get(role), f"edge.{role}")
            repository, revision = endpoint.get("repository"), endpoint.get("revision")
            if not isinstance(repository, str) or not isinstance(revision, str):
                raise InputMaterializationError(
                    "MANIFEST_VALIDATION_FAILED", "registered endpoint is incomplete"
                )
            values.append((repository, revision))
    return tuple(values)


def _load_manifest(document: Mapping[str, Any]) -> CommonLensManifest:
    try:
        _require_fields(document, _MANIFEST_FIELDS, "manifest")
        if document["manifest_version"] != _MANIFEST_VERSION:
            raise InputMaterializationError(
                "MANIFEST_VALIDATION_FAILED", "manifest version differs"
            )
        raw_endpoints = document["endpoints"]
        raw_items = document["items"]
        if not isinstance(raw_endpoints, list) or not isinstance(raw_items, list):
            raise InputMaterializationError(
                "MANIFEST_VALIDATION_FAILED", "endpoints and items must be arrays"
            )
        endpoints = tuple(_endpoint_identity_from_document(value) for value in raw_endpoints)
        raw_splits = _require_mapping(document["split_ids"], "split_ids")
        parsed_splits: dict[str, dict[str, tuple[str, ...]]] = {}
        for lens, raw_lens_splits in raw_splits.items():
            lens_splits = _require_mapping(raw_lens_splits, f"{lens} split")
            parsed_splits[lens] = {}
            for name, raw_ids in lens_splits.items():
                if not isinstance(raw_ids, list) or not all(
                    isinstance(item_id, str) for item_id in raw_ids
                ):
                    raise InputMaterializationError(
                        "MANIFEST_VALIDATION_FAILED", f"{lens}:{name} split IDs must be an array"
                    )
                parsed_splits[lens][name] = tuple(raw_ids)
        split_ids = _freeze_splits(parsed_splits)
        items = tuple(
            TokenizedItemEvidence(
                stable_id=_require_exact_fields(value, _ITEM_FIELDS, "item")["stable_id"],
                canonical_utf8=bytes.fromhex(
                    _require_exact_fields(value, _ITEM_FIELDS, "item")["canonical_utf8_hex"]
                ),
                assistant_intervals=tuple(
                    tuple(interval)
                    for interval in _require_exact_fields(value, _ITEM_FIELDS, "item")[
                        "assistant_intervals"
                    ]
                ),
                valid_by_endpoint=tuple(
                    tuple(record)
                    for record in _require_exact_fields(value, _ITEM_FIELDS, "item")[
                        "valid_by_endpoint"
                    ]
                ),
                scored_intervals_by_endpoint=tuple(
                    (endpoint_id, tuple(tuple(interval) for interval in intervals))
                    for endpoint_id, intervals in _require_exact_fields(
                        value, _ITEM_FIELDS, "item"
                    )["scored_intervals_by_endpoint"]
                ),
            )
            for value in raw_items
        )
        return CommonLensManifest(endpoints, split_ids, items)
    except (KeyError, TypeError, ValueError) as error:
        raise InputMaterializationError(
            "MANIFEST_VALIDATION_FAILED", f"invalid manifest document: {error}"
        ) from error


def _endpoint_identity_from_document(value: Any) -> EndpointIdentity:
    record = _require_fields(value, _ENDPOINT_FIELDS, "endpoint")
    return EndpointIdentity(
        endpoint_id=record["endpoint_id"],
        repository=record["repository"],
        revision=record["revision"],
        runtime_class=record["runtime_class"],
    )


def _registered_endpoint_identities(config: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    datasets = _require_mapping(config.get("datasets"), "datasets")
    records = datasets.get("endpoint_identities")
    if not isinstance(records, list) or len(records) != 8:
        raise InputMaterializationError(
            "MANIFEST_VALIDATION_FAILED", "eight endpoint identity records are required"
        )
    return tuple(
        {
            name: _require_fields(record, _ENDPOINT_REGISTRY_FIELDS, "endpoint identity")[name]
            for name in sorted(_ENDPOINT_REGISTRY_FIELDS)
        }
        for record in records
    )


def _validate_endpoint_records(
    manifest: CommonLensManifest, expected: tuple[dict[str, Any], ...]
) -> None:
    if len(manifest.endpoints) != 8 or len({item.endpoint_id for item in manifest.endpoints}) != 8:
        raise InputMaterializationError(
            "MANIFEST_VALIDATION_FAILED", "eight unique endpoints required"
        )
    actual = tuple(
        {
            "endpoint_id": endpoint.endpoint_id,
            "repository": endpoint.repository,
            "revision": endpoint.revision,
            "runtime_class": endpoint.runtime_class,
        }
        for endpoint in manifest.endpoints
    )
    if actual != expected:
        raise InputMaterializationError(
            "PROVENANCE_CONFLICT", "endpoint identity differs from the scientific config"
        )


def _validate_splits_and_items(manifest: CommonLensManifest, config: Mapping[str, Any]) -> None:
    datasets = _require_mapping(config.get("datasets"), "datasets")
    split_order = datasets.get("split_order")
    counts = _require_mapping(datasets.get("counts_per_lens"), "counts_per_lens")
    length = _require_mapping(datasets.get("canonical_length_bytes"), "canonical_length_bytes")
    if not isinstance(split_order, list) or any(not isinstance(name, str) for name in split_order):
        raise InputMaterializationError("MANIFEST_VALIDATION_FAILED", "invalid split order")
    expected_splits = tuple(split_order) + ("D_parity",)
    if len(set(expected_splits)) != len(expected_splits):
        raise InputMaterializationError("MANIFEST_VALIDATION_FAILED", "duplicate split names")
    expected_count = 0
    for name in split_order:
        value = counts.get(name)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise InputMaterializationError("MANIFEST_VALIDATION_FAILED", "invalid split counts")
        expected_count += value
    if set(manifest.split_ids) != {"general", "instruction"}:
        raise InputMaterializationError(
            "MANIFEST_VALIDATION_FAILED", "exactly two lens splits required"
        )
    allocated: list[str] = []
    for lens in ("general", "instruction"):
        splits = manifest.split_ids[lens]
        if tuple(splits) != expected_splits:
            raise InputMaterializationError(
                "MANIFEST_VALIDATION_FAILED", f"invalid {lens} split order"
            )
        for name in split_order:
            if len(splits[name]) != counts[name]:
                raise InputMaterializationError(
                    "MANIFEST_VALIDATION_FAILED", f"invalid {lens}:{name} count"
                )
        if len(splits["D_parity"]) != 1:
            raise InputMaterializationError(
                "MANIFEST_VALIDATION_FAILED", f"invalid {lens}:D_parity count"
            )
        allocated.extend(item_id for split in expected_splits for item_id in splits[split])
    if len(allocated) != 2 * (expected_count + 1) or len(allocated) != len(set(allocated)):
        raise InputMaterializationError("MANIFEST_VALIDATION_FAILED", "allocated IDs are not exact")
    items_by_id = {item.stable_id: item for item in manifest.items}
    if len(items_by_id) != len(manifest.items) or set(items_by_id) != set(allocated):
        raise InputMaterializationError(
            "MANIFEST_VALIDATION_FAILED", "manifest items are not exact union"
        )
    minimum, maximum = length.get("minimum"), length.get("maximum")
    if not isinstance(minimum, int) or not isinstance(maximum, int):
        raise InputMaterializationError("MANIFEST_VALIDATION_FAILED", "invalid canonical bounds")
    endpoint_ids = tuple(endpoint.endpoint_id for endpoint in manifest.endpoints)
    instruction_ids = {
        item_id for ids in manifest.split_ids["instruction"].values() for item_id in ids
    }
    for item in manifest.items:
        if not isinstance(item.stable_id, str) or not item.stable_id:
            raise InputMaterializationError("MANIFEST_VALIDATION_FAILED", "invalid stable ID")
        if not minimum <= len(item.canonical_utf8) <= maximum:
            raise InputMaterializationError(
                "MANIFEST_VALIDATION_FAILED", "canonical length differs"
            )
        try:
            item.canonical_utf8.decode("utf-8", errors="strict")
        except UnicodeDecodeError as error:
            raise InputMaterializationError(
                "MANIFEST_VALIDATION_FAILED", "canonical item is not UTF-8"
            ) from error
        previous_end = 0
        for start, end in item.assistant_intervals:
            if not 0 <= start < end <= len(item.canonical_utf8) or start < previous_end:
                raise InputMaterializationError(
                    "MANIFEST_VALIDATION_FAILED", "invalid assistant interval"
                )
            previous_end = end
        if (item.stable_id in instruction_ids) != bool(item.assistant_intervals):
            raise InputMaterializationError(
                "MANIFEST_VALIDATION_FAILED", "assistant intervals do not match lens"
            )
        if tuple(record[0] for record in item.valid_by_endpoint) != endpoint_ids or any(
            len(record) != 3 or record[1] is not True or record[2] is not None
            for record in item.valid_by_endpoint
        ):
            raise InputMaterializationError(
                "MANIFEST_VALIDATION_FAILED", "invalid endpoint validity evidence"
            )
        if tuple(record[0] for record in item.scored_intervals_by_endpoint) != endpoint_ids:
            raise InputMaterializationError(
                "MANIFEST_VALIDATION_FAILED", "invalid endpoint span evidence"
            )
        for _, intervals in item.scored_intervals_by_endpoint:
            previous_end = 0
            if not intervals:
                raise InputMaterializationError("MANIFEST_VALIDATION_FAILED", "empty scored spans")
            for interval in intervals:
                if (
                    len(interval) != 2
                    or not all(
                        isinstance(value, int) and not isinstance(value, bool) for value in interval
                    )
                    or not 0 <= interval[0] < interval[1] <= len(item.canonical_utf8)
                    or interval[0] < previous_end
                ):
                    raise InputMaterializationError(
                        "MANIFEST_VALIDATION_FAILED", "invalid scored span"
                    )
                previous_end = interval[1]


def validate_common_manifest(path: Path, config_path: Path) -> CommonLensManifest:
    """Load the manifest and validate its endpoints, splits and items against the config."""

    try:
        document = _require_mapping(json.loads(path.read_text(encoding="utf-8")), "manifest")
        config = _require_mapping(
            yaml.safe_load(config_path.read_text(encoding="utf-8")), "scientific config"
        )
    except (OSError, json.JSONDecodeError, yaml.YAMLError) as error:
        raise InputMaterializationError("MANIFEST_VALIDATION_FAILED", str(error)) from error
    manifest = _load_manifest(document)
    endpoint_identities = _registered_endpoint_identities(config)
    registered_pairs = {
        (str(record["repository"]), str(record["revision"])) for record in endpoint_identities
    }
    if any(endpoint not in registered_pairs for endpoint in _registered_endpoints(config)):
        raise InputMaterializationError(
            "PROVENANCE_CONFLICT", "active endpoint repository/revision differs"
        )
    if tuple((endpoint.repository, endpoint.revision) for endpoint in manifest.endpoints) != tuple(
        (str(record["repository"]), str(record["revision"])) for record in endpoint_identities
    ):
        raise InputMaterializationError(
            "PROVENANCE_CONFLICT", "endpoint repository/revision identity differs"
        )
    _validate_endpoint_records(manifest, endpoint_identities)
    _validate_splits_and_items(manifest, config)
    return manifest
