"""Materialize the all-eight-endpoint common lens manifest."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sqlite3
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
import zstandard as zstd
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError
from transformers import AutoConfig, AutoTokenizer

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from functional_correspondence.inputs import (  # noqa: E402
    CandidateItem,
    EndpointIdentity,
    InputMaterializationError,
    build_common_manifest_from_ranked,
    derive_seed,
    write_common_manifest,
)

TOKENIZER_ALLOWLIST = {
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "*.model",
}


def tokenizer_download_paths(paths: Iterable[str]) -> tuple[str, ...]:
    """Select only the registered tokenizer/config files from the Hub metadata."""

    return tuple(
        path
        for path in paths
        if path in TOKENIZER_ALLOWLIST - {"*.model"} or path.endswith(".model")
    )


def metadata_client() -> HfApi:
    """Construct the metadata-only Hub client supported by the locked package."""

    return HfApi()


def is_canonical_length_eligible(canonical_utf8: bytes, *, minimum: int, maximum: int) -> bool:
    """Apply the registered inclusive canonical-byte bounds before temporary persistence."""

    return minimum <= len(canonical_utf8) <= maximum


def _metadata_value(value: object, key: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(key)
    return getattr(value, key, None)


def _runtime_class(config: object) -> str:
    model_type = getattr(config, "model_type", None)
    if model_type == "olmo3":
        return "transformers.models.olmo3.modeling_olmo3.Olmo3ForCausalLM"
    if model_type == "llama":
        return "transformers.models.llama.modeling_llama.LlamaForCausalLM"
    raise InputMaterializationError(
        "TOKENIZER_IDENTITY_MISMATCH", f"unsupported runtime model_type: {model_type}"
    )


def _registered_endpoints(config: Mapping[str, Any]) -> tuple[tuple[str, str, str], ...]:
    """The eight endpoints whose tokenizers every lens item must pass, in the order of
    `datasets.endpoint_identities` (the order of the paper's manifest)."""

    datasets = config.get("datasets")
    identities = datasets.get("endpoint_identities") if isinstance(datasets, Mapping) else None
    if not isinstance(identities, list):
        raise InputMaterializationError(
            "MANIFEST_VALIDATION_FAILED", "datasets.endpoint_identities is required"
        )
    records: list[tuple[str, str, str]] = []
    for identity in identities:
        if not isinstance(identity, Mapping) or not isinstance(identity.get("endpoint_id"), str):
            raise InputMaterializationError(
                "MANIFEST_VALIDATION_FAILED", "invalid endpoint record"
            )
        repository, revision = identity.get("repository"), identity.get("revision")
        if (
            not isinstance(repository, str)
            or not isinstance(revision, str)
            or len(revision) != 40
        ):
            raise InputMaterializationError(
                "PROVENANCE_CONFLICT", "endpoint must use an immutable revision"
            )
        records.append((identity["endpoint_id"], repository, revision))
    if len(records) != 8:
        raise InputMaterializationError(
            "PROVENANCE_CONFLICT", "exactly eight registered endpoints are required"
        )
    return tuple(records)


def _resolve_endpoint(
    endpoint_id: str, repository: str, revision: str, hf_cache: Path
) -> EndpointIdentity:
    try:
        info = metadata_client().model_info(repository, revision=revision, files_metadata=True)
    except (HfHubHTTPError, OSError) as error:
        raise InputMaterializationError(
            "BLOCKED_ENDPOINT_ACCESS", f"{repository}@{revision}: {error}"
        ) from error
    if getattr(info, "sha", None) != revision:
        raise InputMaterializationError(
            "PROVENANCE_CONFLICT", f"mutable revision resolved for {repository}"
        )
    siblings = tuple(getattr(info, "siblings", ()) or ())
    metadata: dict[str, int] = {}
    for sibling in siblings:
        path = _metadata_value(sibling, "rfilename")
        size = _metadata_value(sibling, "size")
        if not isinstance(path, str) or not isinstance(size, int):
            raise InputMaterializationError("PROVENANCE_CONFLICT", "incomplete Hub file metadata")
        metadata[path] = size
    paths = tuple(sorted(tokenizer_download_paths(metadata), key=lambda path: path.encode("utf-8")))
    if "config.json" not in paths or not any(
        path.endswith(".model") or path == "tokenizer.json" for path in paths
    ):
        raise InputMaterializationError(
            "TOKENIZER_IDENTITY_MISMATCH", f"incomplete tokenizer files for {repository}"
        )
    local_root = hf_cache / repository.replace("/", "--") / revision
    local_root.mkdir(parents=True, exist_ok=True)
    for path in paths:
        try:
            resolved = Path(
                hf_hub_download(
                    repository,
                    path,
                    revision=revision,
                    local_dir=local_root,
                )
            )
        except (HfHubHTTPError, OSError) as error:
            raise InputMaterializationError(
                "BLOCKED_ENDPOINT_ACCESS", f"{repository}:{path}: {error}"
            ) from error
        if resolved.stat().st_size != metadata[path]:
            raise InputMaterializationError(
                "PROVENANCE_CONFLICT", f"size mismatch for {repository}:{path}"
            )
    try:
        model_config = AutoConfig.from_pretrained(local_root, local_files_only=True)
    except (OSError, ValueError) as error:
        raise InputMaterializationError(
            "TOKENIZER_IDENTITY_MISMATCH", f"config load failed for {repository}"
        ) from error
    runtime_class = _runtime_class(model_config)
    return EndpointIdentity(
        endpoint_id=endpoint_id,
        repository=repository,
        revision=revision,
        runtime_class=runtime_class,
    )


def _download_sources(
    population: Mapping[str, Any], source_root: Path
) -> tuple[tuple[str, Path], ...]:
    repository, revision = population.get("repository"), population.get("revision")
    selected = population.get("ordered_selected_files")
    if (
        not isinstance(repository, str)
        or not isinstance(revision, str)
        or not isinstance(selected, list)
    ):
        raise InputMaterializationError(
            "MANIFEST_VALIDATION_FAILED", "invalid source population record"
        )
    records = tuple(
        (entry.get("path"), entry.get("declared_size_bytes"))
        for entry in selected
        if isinstance(entry, Mapping)
    )
    if len(records) != len(selected) or any(
        not isinstance(path, str) or not isinstance(size, int) for path, size in records
    ):
        raise InputMaterializationError(
            "MANIFEST_VALIDATION_FAILED", "invalid selected source record"
        )
    local_root = source_root / repository.replace("/", "--") / revision
    paths: list[tuple[str, Path]] = []
    for path, declared_size in records:
        try:
            resolved = Path(
                hf_hub_download(
                    repository,
                    path,
                    repo_type="dataset",
                    revision=revision,
                    local_dir=local_root,
                )
            )
        except (HfHubHTTPError, OSError) as error:
            raise InputMaterializationError(
                "BLOCKED_ENDPOINT_ACCESS", f"{repository}:{path}: {error}"
            ) from error
        if resolved.stat().st_size != declared_size:
            raise InputMaterializationError(
                "PROVENANCE_CONFLICT", f"size mismatch for {repository}:{path}"
            )
        paths.append((path, resolved))
    return tuple(paths)


def _serialize_messages(messages: object) -> tuple[bytes, tuple[tuple[int, int], ...]] | None:
    if not isinstance(messages, list) or not messages:
        return None
    chunks: list[bytes] = []
    assistant_intervals: list[tuple[int, int]] = []
    offset = 0
    for message in messages:
        if not isinstance(message, Mapping):
            return None
        role, content = message.get("role"), message.get("content")
        if (
            not isinstance(role, str)
            or not isinstance(content, str)
            or role.lower() not in {"system", "user", "assistant"}
        ):
            return None
        header = f"[{role.lower()}]\n".encode()
        content_bytes = content.encode("utf-8", errors="strict")
        start, end = offset + len(header), offset + len(header) + len(content_bytes)
        chunks.extend((header, content_bytes, b"\n"))
        if role.lower() == "assistant" and end > start:
            assistant_intervals.append((start, end))
        offset = end + 1
    return (b"".join(chunks), tuple(assistant_intervals)) if assistant_intervals else None


def _candidate_database(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA temp_store=FILE")
    connection.execute("PRAGMA cache_size=-65536")
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    connection.execute(
        """
        CREATE TABLE candidates (
            lens TEXT NOT NULL,
            canonical_utf8 BLOB NOT NULL,
            stable_id BLOB NOT NULL,
            assistant_intervals TEXT NOT NULL,
            rank BLOB,
            PRIMARY KEY (lens, canonical_utf8)
        ) WITHOUT ROWID
        """
    )
    connection.execute("CREATE INDEX candidates_rank_order ON candidates(lens, rank, stable_id)")
    return connection


def _store_candidate(connection: sqlite3.Connection, candidate: CandidateItem) -> None:
    connection.execute(
        """
        INSERT INTO candidates(lens, canonical_utf8, stable_id, assistant_intervals)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(lens, canonical_utf8) DO UPDATE SET
            stable_id = excluded.stable_id,
            assistant_intervals = excluded.assistant_intervals
        WHERE excluded.stable_id < candidates.stable_id
        """,
        (
            candidate.lens,
            candidate.canonical_utf8,
            candidate.stable_id.encode("utf-8"),
            json.dumps(candidate.assistant_intervals, separators=(",", ":")),
        ),
    )


def _scan_general_into(
    connection: sqlite3.Connection,
    population: Mapping[str, Any],
    paths: Sequence[tuple[str, Path]],
    minimum: int,
    maximum: int,
) -> None:
    repository, revision = population["repository"], population["revision"]
    for relative_path, path in paths:
        with (
            path.open("rb") as compressed,
            zstd.ZstdDecompressor().stream_reader(compressed) as reader,
            io.TextIOWrapper(reader, encoding="utf-8", errors="strict") as stream,
        ):
            for line_number, line in enumerate(stream):
                value = json.loads(line)
                if isinstance(value, Mapping) and isinstance(value.get("text"), str):
                    canonical_utf8 = value["text"].encode("utf-8", errors="strict")
                    if not is_canonical_length_eligible(
                        canonical_utf8, minimum=minimum, maximum=maximum
                    ):
                        continue
                    _store_candidate(
                        connection,
                        CandidateItem(
                            lens="general",
                            stable_id=f"{repository}@{revision}:{relative_path}:{line_number}",
                            canonical_utf8=canonical_utf8,
                        ),
                    )
                if line_number % 10_000 == 0:
                    connection.commit()
    connection.commit()


def _scan_instruction_into(
    connection: sqlite3.Connection,
    population: Mapping[str, Any],
    paths: Sequence[tuple[str, Path]],
    minimum: int,
    maximum: int,
) -> None:
    repository, revision = population["repository"], population["revision"]
    for relative_path, path in paths:
        row_number = 0
        for batch in pq.ParquetFile(path).iter_batches(columns=("id", "messages"), batch_size=2048):
            for row in batch.to_pylist():
                serialized = _serialize_messages(row.get("messages"))
                if serialized is not None:
                    canonical_utf8, assistant_intervals = serialized
                    if not is_canonical_length_eligible(
                        canonical_utf8, minimum=minimum, maximum=maximum
                    ):
                        row_number += 1
                        continue
                    _store_candidate(
                        connection,
                        CandidateItem(
                            lens="instruction",
                            stable_id=f"{repository}@{revision}:{relative_path}:{row_number}",
                            canonical_utf8=canonical_utf8,
                            assistant_intervals=assistant_intervals,
                        ),
                    )
                row_number += 1
            connection.commit()


def _ranked_candidate_stream(
    connection: sqlite3.Connection, lens: str, campaign_seed: int, label: str
) -> Iterable[CandidateItem]:
    seed = derive_seed(campaign_seed, label).to_bytes(8, "big")
    cursor = connection.execute(
        "SELECT canonical_utf8, stable_id FROM candidates WHERE lens = ?", (lens,)
    )
    while rows := cursor.fetchmany(10_000):
        connection.executemany(
            "UPDATE candidates SET rank = ? WHERE lens = ? AND canonical_utf8 = ?",
            [
                (hashlib.sha256(seed + bytes(stable_id)).digest(), lens, canonical_utf8)
                for canonical_utf8, stable_id in rows
            ],
        )
        connection.commit()
    for stable_id, canonical_utf8, assistant_intervals in connection.execute(
        """
        SELECT stable_id, canonical_utf8, assistant_intervals
        FROM candidates WHERE lens = ?
        ORDER BY rank, stable_id
        """,
        (lens,),
    ):
        yield CandidateItem(
            lens=lens,
            stable_id=bytes(stable_id).decode("utf-8"),
            canonical_utf8=bytes(canonical_utf8),
            assistant_intervals=tuple(
                tuple(interval) for interval in json.loads(assistant_intervals)
            ),
        )


def materialize(config: Mapping[str, Any], source_root: Path, hf_cache: Path, output: Path) -> None:
    """Perform the bounded acquisition and write one validated executable-input manifest."""

    endpoints = tuple(
        _resolve_endpoint(*record, hf_cache) for record in _registered_endpoints(config)
    )
    try:
        tokenizers = {
            endpoint.endpoint_id: AutoTokenizer.from_pretrained(
                hf_cache / endpoint.repository.replace("/", "--") / endpoint.revision,
                local_files_only=True,
            )
            for endpoint in endpoints
        }
    except (OSError, TypeError, ValueError) as error:
        raise InputMaterializationError(
            "TOKENIZER_IDENTITY_MISMATCH", f"local tokenizer load failed: {error}"
        ) from error
    datasets = config.get("datasets")
    if not isinstance(datasets, Mapping) or not isinstance(
        datasets.get("source_populations"), Mapping
    ):
        raise InputMaterializationError(
            "MANIFEST_VALIDATION_FAILED", "source populations are required"
        )
    populations = datasets["source_populations"]
    general_population, instruction_population = (
        populations.get("general"),
        populations.get("instruction"),
    )
    if not isinstance(general_population, Mapping) or not isinstance(
        instruction_population, Mapping
    ):
        raise InputMaterializationError(
            "MANIFEST_VALIDATION_FAILED", "both source populations are required"
        )
    general_paths = _download_sources(general_population, source_root)
    instruction_paths = _download_sources(instruction_population, source_root)

    def tokenize(endpoint: EndpointIdentity, candidate: CandidateItem) -> Sequence[tuple[int, int]]:
        encoded = tokenizers[endpoint.endpoint_id](
            candidate.canonical_utf8.decode("utf-8"),
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        offsets = encoded.get("offset_mapping")
        if not isinstance(offsets, list):
            raise ValueError("unmappable")
        return tuple((int(start), int(end)) for start, end in offsets)

    ranking = datasets.get("ranking")
    campaign_seed = config.get("campaign_seed")
    if not isinstance(ranking, Mapping) or not isinstance(campaign_seed, int):
        raise InputMaterializationError("MANIFEST_VALIDATION_FAILED", "invalid ranking configuration")
    length = datasets.get("canonical_length_bytes")
    if not isinstance(length, Mapping):
        raise InputMaterializationError(
            "MANIFEST_VALIDATION_FAILED", "missing canonical byte bounds"
        )
    minimum, maximum = length.get("minimum"), length.get("maximum")
    if not isinstance(minimum, int) or not isinstance(maximum, int):
        raise InputMaterializationError(
            "MANIFEST_VALIDATION_FAILED", "invalid canonical byte bounds"
        )
    with tempfile.TemporaryDirectory(prefix="lens-inputs-", dir=source_root) as temporary:
        connection = _candidate_database(Path(temporary) / "candidates.sqlite3")
        try:
            try:
                _scan_general_into(connection, general_population, general_paths, minimum, maximum)
                _scan_instruction_into(
                    connection, instruction_population, instruction_paths, minimum, maximum
                )
            except (
                OSError,
                UnicodeError,
                json.JSONDecodeError,
                pa.ArrowException,
                zstd.ZstdError,
            ) as error:
                raise InputMaterializationError(
                    "INVALID_COMMON_ITEM", f"source parse failed: {error}"
                ) from error
            manifest = build_common_manifest_from_ranked(
                config,
                endpoints,
                {
                    "general": _ranked_candidate_stream(
                        connection,
                        "general",
                        campaign_seed,
                        ranking["general_seed_label"],
                    ),
                    "instruction": _ranked_candidate_stream(
                        connection,
                        "instruction",
                        campaign_seed,
                        ranking["instruction_seed_label"],
                    ),
                },
                tokenize,
            )
        finally:
            connection.close()
    write_common_manifest(output, manifest)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scientific-config", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--hf-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    try:
        try:
            config = yaml.safe_load(arguments.scientific_config.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as error:
            raise InputMaterializationError(
                "MANIFEST_VALIDATION_FAILED", f"scientific config parse failed: {error}"
            ) from error
        if not isinstance(config, Mapping):
            raise InputMaterializationError(
                "MANIFEST_VALIDATION_FAILED", "scientific config must be a mapping"
            )
        materialize(config, arguments.source_root, arguments.hf_cache, arguments.output)
        print(f"manifest={arguments.output}")
        return 0
    except InputMaterializationError as error:
        print(json.dumps({"status": error.status, "reason": error.reason}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
