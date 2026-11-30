#!/usr/bin/env python3
"""Benchmark-generation selection + inputs. Refuses to overwrite.

Rollback 1% selections for OLMo/Tulu instruction-activation cells: G=unmatched_A, M1=mass, R0=random_A
(rank_by_unmatched_mass.py), I=I (rank_by_mass_decomposition.py).  GSM8K 200-problem seeded test subset.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.sec6_rollback import load_rollback_selections as x7_common  # noqa: E402
from experiments.sec6_rollback.load_rollback_selections import ROOT, write_json  # noqa: E402

OUT = ROOT / "results/sec6_rollback/benchmark_generations"
TAGS = {"olmo": "OLMo_instruction_activation", "tulu": "Tulu_instruction_activation"}
ARMS = {"G@0.01": ("v3", "unmatched_A"), "M1@0.01": ("v3", "mass"), "R0@0.01": ("v3", "random_A"), "I@0.01": ("v4", "I")}
GSM = ("openai/gsm8k", "main/test-00000-of-00001.parquet", "740312add88f781978c0658806c59bc2815b9866")  # run/prepare.sh download_gsm8k


def e6_selection(src, tag):
    root = x7_common.V3 if src == "v3" else x7_common.V4
    doc = json.loads((root / "selection" / tag / "selection.json").read_text())
    return doc, np.load(ROOT / doc["artifacts"]["scores"]["path"]), np.load(ROOT / doc["artifacts"]["selections"]["path"])


def main():
    sp = OUT / "selection.json"
    if sp.exists():
        raise SystemExit("X26_SELECTION_EXISTS")
    arrays, conds, checks = {}, {}, {}
    for lin, tag in TAGS.items():
        src = {s: e6_selection(s, tag) for s in ("v3", "v4")}
        ids = [str(v) for v in src["v3"][1]["atom_ids"].tolist()]
        checks[f"{lin}_v3_v4_atom_axis_equal"] = ids == [str(v) for v in src["v4"][1]["atom_ids"].tolist()]
        for c, (s, arm) in ARMS.items():
            doc, sc, sel = src[s]
            idx = np.asarray(sel[f"0.01__{arm}__indices"], np.int64)
            arrays[f"{lin}__{c}"] = idx
            conds[f"{lin}__{c}"] = {"cell": tag, "source": s, "arm": arm, "k": int(idx.size)}
        if lin == "olmo":
            rec, x7 = x7_common.load_selection()
            for c in ("G@0.01", "M1@0.01", "R0@0.01"):
                checks[f"olmo_{c}_equals_x7"] = bool(np.array_equal(x7[c], arrays[f"olmo__{c}"]))
        sets = {c: set(arrays[f"{lin}__{c}"].tolist()) for c in ARMS}
        conds[f"{lin}__jaccard"] = {f"{a}|{b}": len(sets[a] & sets[b]) / len(sets[a] | sets[b])
                                    for a in ARMS for b in ARMS if a < b}
    if not all(checks.values()):
        raise SystemExit(f"X26_CHECKS_FAILED:{checks}")
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    t = pq.read_table(hf_hub_download(GSM[0], GSM[1], repo_type="dataset", revision=GSM[2], local_files_only=True)).to_pylist()
    pick = sorted(int(i) for i in np.random.default_rng(20260925).permutation(len(t))[:200])
    rows = [{"key": str(i), "index": i, "question": t[i]["question"], "gold": t[i]["answer"].rsplit("####", 1)[1].strip().replace(",", "")} for i in pick]
    (OUT / "inputs").mkdir(parents=True, exist_ok=True)
    gp = OUT / "inputs/gsm8k_200.jsonl"
    gp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    write_json(OUT / "inputs/gsm8k_200.json", {"source": "openai/gsm8k main test (HF snapshot 740312add88f781978c0658806c59bc2815b9866)",
                                               "n_total": len(t),
                                               "rule": "sorted(numpy default_rng(20260925).permutation(n)[:200])",
                                               "indices": pick})
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    (OUT / "selection.npz").write_bytes(buf.getvalue())
    write_json(sp, {"schema": "x26-selection/v1",
                    "conditions": conds, "checks": checks})
    print(json.dumps({"checks": checks, "k": {k: v["k"] for k, v in conds.items() if "k" in v}}, indent=1))


if __name__ == "__main__":
    main()
