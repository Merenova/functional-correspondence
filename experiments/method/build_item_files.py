#!/usr/bin/env python3
"""Rebuild the item files that are published as ID lists, and the section 5.1 panels and IFEval split.

The ID files (inputs/item_ids/<name>.json) hold the ordered stable IDs per lens and split and the
item order, but no text. Each item is read back from its dataset row (the stable ID is
<repository>@<revision>:<file>:<row>), serialized as in build_lens_items.py and checked with the same
all-eight-endpoint tokenizer/span preflight. Writes, under --output-dir:
  exact_removal_items.json, excluded_items.json   the full item files
  set_item_panels.json   per cell: source = first 128 D_E5 and target = first 64 D_exact items of the
                         exact-removal items, restoration = first 128 D_mass items of the lens manifest
                         that are in neither
and, with --ifeval-jsonl (google/IFEval ifeval_input_data.jsonl), under --ifeval-output-dir:
  ifeval_input_data.jsonl (a copy) and ifeval_split.json: rows sorted by key, numpy
  default_rng(20260925).permutation, the first 256 are the evaluation prompts.
Run from the repository root after build_lens_items.py (the lens manifest named in the config).
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml
import zstandard as zstd
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.method import build_lens_items as source  # noqa: E402
from functional_correspondence.inputs import (  # noqa: E402
    CandidateItem,
    _item_document,
    _preflight_candidate,
    validate_common_manifest,
)

ITEM_FILES = ("exact_removal_items", "excluded_items")
PANEL_CELLS = (("OLMo", "E4_OLMO_7B_BASE_TO_SFT"), ("Tulu", "E4_TULU_8B_BASE_TO_SFT"))
PANELS = {
    "construction": {
        "cross_lens_overlap": "PERMITTED",
        "insufficient_restoration_items": "FAIL_CLOSED",
        "restoration": "ordered_D_mass_filter_not_in_D_E5_or_D_exact_first_64_then_first_128",
        "source": "ordered_exact_e5_D_E5_first_128",
        "target": "ordered_exact_e5_D_exact_first_64",
    },
    "execution_authorized": False,
    "geometry_id": "l1-signsplit-tv-unified-dfunc/v1",
    "parents": {"exact_e5": {"path": "inputs/exact_removal_items.json"}},
    "schema": "l1-tv-e4r-deterministic-panels/v1",
    "state": "FROZEN_PRE_OUTCOME_PANEL_CONSTRUCTION_ONLY",
}
IFEVAL_SEED, IFEVAL_EVAL = 20260925, 256
IFEVAL_SOURCE = "google/IFEval ifeval_input_data.jsonl (HF resolve/main, downloaded 2026-09-25)"
IFEVAL_RULE = "rows sorted by key; numpy default_rng(20260925).permutation(n); first 256 -> eval, rest -> marker-fit"


def write_once(path: Path, text: str) -> None:
    if path.exists():
        raise SystemExit(f"write-once: {path} exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def shard_paths(population: dict, source_root: Path) -> dict[str, Path]:
    """Local dataset shards of a population (downloaded as build_lens_items.py does if one is missing)."""
    local = source_root / population["repository"].replace("/", "--") / population["revision"]
    files = {e["path"]: (local / e["path"], e["declared_size_bytes"]) for e in population["ordered_selected_files"]}
    if all(p.is_file() and p.stat().st_size == size for p, size in files.values()):
        return {rel: p for rel, (p, _) in files.items()}
    return dict(source._download_sources(population, source_root))


def read_rows(lens: str, population: dict, ids: list[str], source_root: Path) -> dict[str, CandidateItem]:
    """The candidate item of every stable ID, read from its dataset row."""
    prefix = f"{population['repository']}@{population['revision']}:"
    wanted: dict[str, dict[int, str]] = {}
    for stable_id in ids:
        if not stable_id.startswith(prefix):
            raise SystemExit(f"{stable_id}: not in the {lens} population")
        rel, row = stable_id[len(prefix):].rsplit(":", 1)
        wanted.setdefault(rel, {})[int(row)] = stable_id
    paths = shard_paths(population, source_root)
    out: dict[str, CandidateItem] = {}
    for rel, rows in wanted.items():
        if lens == "general":
            with paths[rel].open("rb") as fh, zstd.ZstdDecompressor().stream_reader(fh) as reader:
                for number, line in enumerate(io.TextIOWrapper(reader, encoding="utf-8", errors="strict")):
                    if number in rows:
                        text = json.loads(line)["text"].encode("utf-8", errors="strict")
                        out[rows[number]] = CandidateItem(lens=lens, stable_id=rows[number], canonical_utf8=text)
                    if number >= max(rows):
                        break
        else:
            messages = pq.read_table(paths[rel], columns=["messages"]).column("messages")
            for number, stable_id in rows.items():
                serialized = source._serialize_messages(messages[number].as_py())
                if serialized is None:
                    raise SystemExit(f"{stable_id}: messages do not serialize")
                canonical, intervals = serialized
                out[stable_id] = CandidateItem(lens=lens, stable_id=stable_id, canonical_utf8=canonical,
                                               assistant_intervals=intervals)
    return out


def build_items(config: dict, manifest, ids_doc: dict, source_root: Path, hf_cache: Path) -> dict:
    datasets = config["datasets"]
    minimum, maximum = datasets["canonical_length_bytes"]["minimum"], datasets["canonical_length_bytes"]["maximum"]
    tokenizers = {
        e.endpoint_id: AutoTokenizer.from_pretrained(
            hf_cache / e.repository.replace("/", "--") / e.revision, local_files_only=True)
        for e in manifest.endpoints
    }

    def tokenize(endpoint, candidate):
        encoded = tokenizers[endpoint.endpoint_id](
            candidate.canonical_utf8.decode("utf-8"), add_special_tokens=False, return_offsets_mapping=True)
        offsets = encoded.get("offset_mapping")
        if not isinstance(offsets, list):
            raise ValueError("unmappable")
        return tuple((int(start), int(end)) for start, end in offsets)

    items = []
    for lens, split in ids_doc["item_order"]:
        ids = ids_doc["split_ids"][lens][split]
        rows = read_rows(lens, datasets["source_populations"][lens], ids, source_root)
        for stable_id in ids:
            evidence = _preflight_candidate(rows[stable_id], manifest.endpoints, tokenize, minimum, maximum)
            if len(evidence.valid_by_endpoint) != len(manifest.endpoints) or not all(
                    valid for _, valid, _ in evidence.valid_by_endpoint):
                raise SystemExit(f"{stable_id}: not valid under all endpoints {evidence.valid_by_endpoint}")
            items.append(_item_document(evidence))
    return {**{k: v for k, v in ids_doc.items() if k != "item_order"}, "items": items}


def build_panels(manifest, exact: dict) -> dict:
    records = []
    for tag, edge_id in PANEL_CELLS:
        for lens in ("general", "instruction"):
            splits = exact["split_ids"][lens]
            used = set(splits["D_E5"]) | set(splits["D_exact"])
            restoration = [i for i in manifest.split_ids[lens]["D_mass"] if i not in used][:128]
            if len(restoration) < 128:
                raise SystemExit(f"{tag}/{lens}: fewer than 128 restoration items")
            for role, ids in (("source", splits["D_E5"][:128]), ("target", splits["D_exact"][:64]),
                              ("restoration", restoration)):
                records.append({"cell": f"{tag}/{lens}", "edge_id": edge_id, "item_ids": list(ids), "lens": lens,
                                "role": role})
    return {**PANELS, "records": records}


def build_ifeval_split(jsonl: Path) -> dict:
    keys = sorted(int(json.loads(line)["key"]) for line in jsonl.read_text().splitlines() if line.strip())
    order = np.random.default_rng(IFEVAL_SEED).permutation(len(keys))
    return {"source": IFEVAL_SOURCE, "n_total": len(keys), "rule": IFEVAL_RULE,
            "eval_keys": sorted(keys[i] for i in order[:IFEVAL_EVAL]),
            "fit_keys": sorted(keys[i] for i in order[IFEVAL_EVAL:])}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--hf-cache", type=Path, required=True)
    p.add_argument("--ids-dir", type=Path, default=Path("inputs/item_ids"))
    p.add_argument("--output-dir", type=Path, default=Path("inputs"))
    p.add_argument("--ifeval-jsonl", type=Path)
    p.add_argument("--ifeval-output-dir", type=Path, default=Path("results/sec6_rollback/long_generations/inputs"))
    a = p.parse_args()
    config = yaml.safe_load(a.config.read_text())
    manifest = validate_common_manifest(Path(config["datasets"]["final_common_manifest"]["path"]), a.config)
    docs = {}
    for name in ITEM_FILES:
        docs[name] = build_items(config, manifest, json.loads((a.ids_dir / f"{name}.json").read_text()),
                                 a.source_root, a.hf_cache)
        write_once(a.output_dir / f"{name}.json", json.dumps(docs[name], indent=1, sort_keys=True) + "\n")
    write_once(a.output_dir / "set_item_panels.json",
               json.dumps(build_panels(manifest, docs["exact_removal_items"]), indent=1, sort_keys=True) + "\n")
    if a.ifeval_jsonl is not None:
        write_once(a.ifeval_output_dir / "ifeval_split.json", json.dumps(build_ifeval_split(a.ifeval_jsonl), indent=1) + "\n")
        if (a.ifeval_output_dir / "ifeval_input_data.jsonl").exists():
            raise SystemExit(f"write-once: {a.ifeval_output_dir / 'ifeval_input_data.jsonl'} exists")
        shutil.copyfile(a.ifeval_jsonl, a.ifeval_output_dir / "ifeval_input_data.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
