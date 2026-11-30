#!/usr/bin/env python3
"""Rollback on new items (section 6.1): draw 128 new Instruction items.

Same source population (fixed Dolci-derived instruction audit population), same
canonical-length bounds, same duplicate handling, and the same all-eight-endpoint
tokenizer/span preflight as every prior item axis.  The only change is the draw:
the eligible candidates not used by any prior axis are ordered by stable ID bytes
and permuted with numpy default_rng(20260924); the first 128 globally valid
candidates in that order are taken.  Excluded: every instruction ID in the common
manifest (D_mass, D_role = D_func; D_exact; D_E5; D_parity), inputs/exact_removal_items.json
(held-out 128-item axes), inputs/excluded_items.json (an earlier target-set design),
inputs/set_item_panels.json (section 5.1 panels), plus any Dolci ID in the optional ID lists passed
via --extra-exclusions.  The paper's run passed two lists of dataset rows found in earlier inputs and
results; none of them is in the eligible pool (they come from other shards or exceed the length
bound), so the draw is the same without them (run/sec6_rollback.sh passes none).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from functional_correspondence.inputs import (  # noqa: E402
    CandidateItem,
    _preflight_candidate,
    validate_common_manifest,
)
from experiments.method import build_lens_items as source  # noqa: E402

SEED = 20260924
COUNT = 128


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "configs/experiment.yaml")
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--hf-cache", type=Path, required=True)
    p.add_argument("--extra-exclusions", type=Path, nargs="*", default=[])
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    config = yaml.safe_load(a.config.read_text())
    manifest = validate_common_manifest(Path(config["datasets"]["final_common_manifest"]["path"]), a.config)
    datasets = config["datasets"]
    population = datasets["source_populations"]["instruction"]
    minimum = int(datasets["canonical_length_bytes"]["minimum"])
    maximum = int(datasets["canonical_length_bytes"]["maximum"])

    excluded: dict[str, set[str]] = {}
    excluded["common_manifest_all_splits"] = {
        i for name, ids in manifest.split_ids["instruction"].items() for i in ids
    }
    e5 = json.loads((ROOT / "inputs/exact_removal_items.json").read_text())
    excluded["exact_e5_items"] = {i for ids in e5["split_ids"]["instruction"].values() for i in ids}
    e6t = json.loads((ROOT / "inputs/excluded_items.json").read_text())
    excluded["e6t_target_ri_items_v1"] = {i for ids in e6t["split_ids"]["instruction"].values() for i in ids}
    e4r = json.loads((ROOT / "inputs/set_item_panels.json").read_text())
    excluded["l1_tv_e4r_panels_v1"] = {
        i for rec in e4r["records"] for i in json.dumps(rec).split('"') if i.startswith(population["repository"])
    }
    for path in a.extra_exclusions:
        excluded[f"grep:{path.name}"] = {line.strip() for line in path.read_text().splitlines() if line.strip()}
    union = set().union(*excluded.values())

    paths = source._download_sources(population, a.source_root)
    tokenizers = {
        e.endpoint_id: AutoTokenizer.from_pretrained(
            a.hf_cache / e.repository.replace("/", "--") / e.revision, local_files_only=True
        )
        for e in manifest.endpoints
    }

    def tokenize(endpoint, candidate):
        enc = tokenizers[endpoint.endpoint_id](
            candidate.canonical_utf8.decode("utf-8"), add_special_tokens=False, return_offsets_mapping=True
        )
        return tuple((int(s), int(e)) for s, e in enc["offset_mapping"])

    with tempfile.TemporaryDirectory(prefix="x3-items-") as tmp:
        conn = source._candidate_database(Path(tmp) / "c.sqlite3")
        source._scan_instruction_into(conn, population, paths, minimum, maximum)
        rows = conn.execute(
            "SELECT stable_id, canonical_utf8, assistant_intervals FROM candidates WHERE lens='instruction'"
        ).fetchall()
        conn.close()
    pool_total = len(rows)
    rows = [r for r in rows if bytes(r[0]).decode() not in union]
    rows.sort(key=lambda r: bytes(r[0]))
    eligible_after_exclusion = len(rows)
    order = np.random.default_rng(SEED).permutation(len(rows))
    chosen, rejected = [], []
    for idx in order:
        sid, canon, ivals = rows[int(idx)]
        cand = CandidateItem(
            lens="instruction", stable_id=bytes(sid).decode(), canonical_utf8=bytes(canon),
            assistant_intervals=tuple(tuple(v) for v in json.loads(ivals)),
        )
        ev = _preflight_candidate(cand, manifest.endpoints, tokenize, minimum, maximum)
        if ev.valid_by_endpoint and all(v for _, v, _ in ev.valid_by_endpoint):
            chosen.append(ev)
            if len(chosen) == COUNT:
                break
        else:
            rejected.append(cand.stable_id)
    doc = {
        "schema": "x3-prospective-instruction-items/v1",
        "seed": SEED,
        "draw_rule": "eligible population minus exclusions, sorted by stable_id UTF-8 bytes, "
        "numpy default_rng(20260924).permutation; first 128 all-eight-endpoint-valid",
        "population": {k: population[k] for k in ("name", "repository", "revision")},
        "canonical_length_bytes": [minimum, maximum],
        "pool_candidates_total": pool_total,
        "pool_candidates_after_exclusion": eligible_after_exclusion,
        "excluded_counts": {k: len(v) for k, v in excluded.items()},
        "excluded_union_count": len(union),
        "preflight_rejected_before_fill": rejected,
        "exhausted": len(chosen) < COUNT,
        "endpoint_ids": [e.endpoint_id for e in manifest.endpoints],
        "item_ids": [c.stable_id for c in chosen],
        "items": [
            {
                "stable_id": c.stable_id,
                "canonical_utf8_hex": c.canonical_utf8.hex(),
                "assistant_intervals": [list(v) for v in c.assistant_intervals],
                "valid_by_endpoint": [list(v) for v in c.valid_by_endpoint],
                "scored_intervals_by_endpoint": [
                    [eid, [list(v) for v in iv]] for eid, iv in c.scored_intervals_by_endpoint
                ],
            }
            for c in chosen
        ],
    }
    assert not set(doc["item_ids"]) & union
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(doc, sort_keys=True, ensure_ascii=False) + "\n")
    print(json.dumps({k: doc[k] for k in ("pool_candidates_total", "pool_candidates_after_exclusion",
                                          "excluded_counts", "excluded_union_count", "exhausted")}))
    print(len(chosen), "chosen;", len(rejected), "rejected by preflight")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
