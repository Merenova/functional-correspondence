#!/usr/bin/env python3
"""Replication sets (section 5.1): draw new source/target/restoration panels per lens.

Same source populations, canonical-length
bounds, duplicate handling and all-eight-endpoint tokenizer/span preflight as every prior item
axis (identical to experiments/sec6_rollback/draw_new_instruction_items.py).  Draw, per lens: eligible candidates not
used by any prior axis, ordered by stable-ID UTF-8 bytes, permuted with numpy
default_rng(20260924); the first 320 globally valid candidates in that order are taken and
split in draw order into source (128), target/footprint (64), restoration (128).

Excluded per lens: every ID in the common manifest (D_mass + D_role = D_func (768), D_exact,
D_E5, D_parity), inputs/exact_removal_items.json (held-out 128-item axes, incl. the original section 5.1
source and target panels), inputs/excluded_items.json (an earlier target-set design),
inputs/set_item_panels.json (original section 5.1 panels incl. restoration), plus any ID in the
optional ID lists passed via --extra-exclusions.  The paper's run passed two lists of dataset rows found
in earlier inputs and results; none of them is in the eligible pool (they come from other shards or
exceed the length bound), so the draw is the same without them (run/sec5_prediction.sh passes none).
The item file of the rollback on new items (draw_new_instruction_items.py) is NOT an exclusion;
overlap with it is recorded.
If a lens pool is exhausted the maximal disjoint set is kept and recorded (exhausted=true).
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
SIZES = (("source", 128), ("target", 64), ("restoration", 128))
COUNT = sum(n for _, n in SIZES)
LENSES = ("general", "instruction")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=ROOT / "configs/experiment.yaml")
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--hf-cache", type=Path, required=True)
    p.add_argument("--extra-exclusions", type=Path, nargs="*", default=[])
    p.add_argument("--x3-items", type=Path, default=ROOT / "results/sec6_rollback/rollback_new_items/items/x3_items.json")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit(f"write-once: {a.output} exists")
    config = yaml.safe_load(a.config.read_text())
    manifest = validate_common_manifest(Path(config["datasets"]["final_common_manifest"]["path"]), a.config)
    datasets = config["datasets"]
    minimum = int(datasets["canonical_length_bytes"]["minimum"])
    maximum = int(datasets["canonical_length_bytes"]["maximum"])
    e5 = json.loads((ROOT / "inputs/exact_removal_items.json").read_text())
    e6t = json.loads((ROOT / "inputs/excluded_items.json").read_text())
    e4r = json.loads((ROOT / "inputs/set_item_panels.json").read_text())
    grep_ids = {path.name: {ln.strip() for ln in path.read_text().splitlines() if ln.strip()} for path in a.extra_exclusions}
    # Optional and only recorded (overlap_with_x3_items), never excluded: run/sec6_rollback.sh draw_new_instruction_items
    # writes it after this runner in run/all.sh order; without it the overlap is recorded as empty, the draw is the same.
    x3_ids = set(json.loads(a.x3_items.read_text())["item_ids"]) if a.x3_items.is_file() else set()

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

    lenses: dict[str, object] = {}
    all_items: list[dict] = []
    for lens in LENSES:
        population = datasets["source_populations"][lens]
        repo = population["repository"]
        excluded: dict[str, set[str]] = {
            "common_manifest_all_splits": {i for ids in manifest.split_ids[lens].values() for i in ids},
            "common_manifest_D_func": set(manifest.split_ids[lens]["D_mass"]) | set(manifest.split_ids[lens]["D_role"]),
            "exact_e5_items": {i for ids in e5["split_ids"][lens].values() for i in ids},
            "e6t_target_ri_items_v1": {i for ids in e6t["split_ids"][lens].values() for i in ids},
            "l1_tv_e4r_panels_v1": {i for rec in e4r["records"] if rec["lens"] == lens for i in rec["item_ids"]},
        }
        for name, ids in grep_ids.items():
            excluded[f"grep:{name}"] = {i for i in ids if i.startswith(repo)}
        union = set().union(*excluded.values())
        if len(excluded["common_manifest_D_func"]) != 768:
            raise SystemExit(f"{lens}: D_func is not 768")
        paths = source._download_sources(population, a.source_root)
        with tempfile.TemporaryDirectory(prefix="x2-items-") as tmp:
            conn = source._candidate_database(Path(tmp) / "c.sqlite3")
            if lens == "general":
                source._scan_general_into(conn, population, paths, minimum, maximum)
            else:
                source._scan_instruction_into(conn, population, paths, minimum, maximum)
            rows = conn.execute(
                "SELECT stable_id, canonical_utf8, assistant_intervals FROM candidates WHERE lens=?", (lens,)
            ).fetchall()
            conn.close()
        pool_total = len(rows)
        rows = [r for r in rows if bytes(r[0]).decode() not in union]
        rows.sort(key=lambda r: bytes(r[0]))
        eligible = len(rows)
        order = np.random.default_rng(SEED).permutation(len(rows))
        chosen, rejected = [], []
        for idx in order:
            sid, canon, ivals = rows[int(idx)]
            cand = CandidateItem(
                lens=lens, stable_id=bytes(sid).decode(), canonical_utf8=bytes(canon),
                assistant_intervals=tuple(tuple(v) for v in json.loads(ivals)),
            )
            ev = _preflight_candidate(cand, manifest.endpoints, tokenize, minimum, maximum)
            if ev.valid_by_endpoint and all(v for _, v, _ in ev.valid_by_endpoint):
                chosen.append(ev)
                if len(chosen) == COUNT:
                    break
            else:
                rejected.append(cand.stable_id)
        ids = [c.stable_id for c in chosen]
        assert not set(ids) & union and len(set(ids)) == len(ids)
        panels, start = {}, 0
        for role, n in SIZES:
            take = ids[start:start + n]
            panels[role] = {"item_ids": take, "requested": n, "drawn": len(take)}
            start += n
        lenses[lens] = {
            "population": {k: population[k] for k in ("name", "repository", "revision")},
            "pool_candidates_total": pool_total,
            "pool_candidates_after_exclusion": eligible,
            "excluded_counts": {k: len(v) for k, v in excluded.items()},
            "excluded_union_count": len(union),
            "preflight_rejected_before_fill": rejected,
            "valid_drawn": len(chosen),
            "exhausted": len(chosen) < COUNT,
            "overlap_with_x3_items": sorted(set(ids) & x3_ids),
            "panels": panels,
        }
        all_items.extend(
            {
                "stable_id": c.stable_id,
                "canonical_utf8_hex": c.canonical_utf8.hex(),
                "assistant_intervals": [list(v) for v in c.assistant_intervals],
                "valid_by_endpoint": [list(v) for v in c.valid_by_endpoint],
                "scored_intervals_by_endpoint": [[eid, [list(v) for v in iv]] for eid, iv in c.scored_intervals_by_endpoint],
            }
            for c in chosen
        )
        print(json.dumps({lens: {k: lenses[lens][k] for k in ("pool_candidates_total", "pool_candidates_after_exclusion",
                                                             "excluded_union_count", "valid_drawn", "exhausted")},
                          "rejected": len(rejected), "x3_overlap": len(lenses[lens]["overlap_with_x3_items"])}), flush=True)
    doc = {
        "schema": "x2-prospective-e4r-items/v1",
        "seed": SEED,
        "draw_rule": "per lens: eligible population minus exclusions, sorted by stable_id UTF-8 bytes, numpy "
        "default_rng(20260924).permutation; first 320 all-eight-endpoint-valid in that order; split in draw order "
        "into source 128, target 64, restoration 128",
        "canonical_length_bytes": [minimum, maximum],
        "endpoint_ids": [e.endpoint_id for e in manifest.endpoints],
        "lenses": lenses,
        "items": all_items,
        "exclusion_files": [str(pth) for pth in a.extra_exclusions],
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(doc, sort_keys=True, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
