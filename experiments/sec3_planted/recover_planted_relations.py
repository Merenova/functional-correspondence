#!/usr/bin/env python3
"""Recover the five planted relations (section 3.2) with the L1-TV coupling and the baselines."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from functional_correspondence.experiments.planted_relations import publish_e1, run_e1  # noqa: E402

SCHEMA = "e1-l1-tv-oracle-allocation/v1"
GEOMETRY_ID = "l1-signsplit-tv-unified-dfunc/v1"
KAPPA = 0.5

def _canonical(document: object) -> bytes:
    return (json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)


def _summary() -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    for result in run_e1(kappa=KAPPA):
        maximum_error = float(np.max(np.abs(result.partial_coupling - result.case.truth)))
        cases.append(
            {
                "balanced_coupling": result.balanced_coupling.tolist(),
                "cost": result.case.cost.tolist(),
                "maximum_partial_truth_error": maximum_error,
                "one_to_one_edges": [list(edge) for edge in result.one_to_one_edges],
                "pairwise_edges": [list(edge) for edge in result.pairwise_edges],
                "partial_coupling": result.partial_coupling.tolist(),
                "partial_recovers_truth": maximum_error <= 1e-8,
                "relation": result.case.relation,
                "source_mass": result.case.source_mass.tolist(),
                "source_unmatched": result.case.source_unmatched.tolist(),
                "target_mass": result.case.target_mass.tolist(),
                "target_unmatched": result.case.target_unmatched.tolist(),
                "truth": result.case.truth.tolist(),
            }
        )
    if [case["relation"] for case in cases] != [
        "identity",
        "split",
        "merge",
        "deletion",
        "addition",
    ]:
        raise RuntimeError("E1_L1_TV_CASE_UNIVERSE_MISMATCH")
    if not all(case["partial_recovers_truth"] for case in cases):
        raise RuntimeError("E1_L1_TV_ORACLE_ALLOCATION_FAILURE")
    return {
        "cases": cases,
        "cost_interpretation": {
            "0": "COMPLETE_SIGNED_CAUSAL_MASS_COMPATIBILITY",
            "1": "NO_COMPATIBLE_SIGNED_CAUSAL_MASS",
        },
        "geometry_id": GEOMETRY_ID,
        "kappa": KAPPA,
        "schema": SCHEMA,
        "status": "COMPLETE",
    }


def _validate_existing(output: Path, summary: dict[str, Any]) -> bool:
    summary_path = output / "summary.json"
    table_path = output / "cases.parquet"
    present = [path.exists() for path in (summary_path, table_path)]
    if not any(present):
        return False
    if not all(present):
        raise RuntimeError("E1_L1_TV_PARTIAL_OUTPUT")
    try:
        observed_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("E1_L1_TV_INVALID_OUTPUT") from exc
    if observed_summary != summary:
        raise RuntimeError("E1_L1_TV_CACHE_MISMATCH")
    return True


def run(output: Path) -> dict[str, Any]:
    output = output.resolve()
    summary = _summary()
    if _validate_existing(output, summary):
        return summary
    output.mkdir(parents=True, exist_ok=True)
    publish_e1(output / "cases.parquet", kappa=KAPPA)
    _atomic_bytes(output / "summary.json", _canonical(summary))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/sec3_planted/planted_relations")
    arguments = parser.parse_args()
    summary = run(arguments.output)
    print(
        json.dumps(
            {"output": str(arguments.output), "status": summary["status"]}, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
