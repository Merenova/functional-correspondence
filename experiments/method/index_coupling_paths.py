#!/usr/bin/env python3
"""Index the coupling used at each kappa of every setting: results/method/coupling_paths.json. CPU.

For each of the 4 activation settings (couplings_activation/<Lineage>_<lens>_activation/) and the
4 weight-group settings (couplings_weight/<EDGE>__<lens>/contiguous_k16/weight/) and each kappa of
the grid, the rung folder kappa-<k>/ holds either
- a certified coupling: state.json CERTIFIED_PINNED, pinned_coupling.npz and its certificate, or
- an uncertified kept coupling: kept_coupling.npz, the last repaired proposal of a rung that
  stopped within the solver policy without a certificate (functional_correspondence/geometry/
  l1_tv/kept_coupling.py), or
- nothing usable (the rung did not run, was skipped, or stopped before its first round).
The certified coupling is listed when present.  Each row records the coupling, its readout and the
transported mass T(kappa) = readout transported_mass.  Read by select_target_sets.py,
rank_by_raw_change.py (and through it rank_by_unmatched_mass.py, rank_by_mass_decomposition.py),
score_single_target_cka.py and the section 2-4 extracts of paper_reproduce/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from functional_correspondence.correspondence.pinned_coupling import certificate_path  # noqa: E402
from functional_correspondence.geometry.l1_tv.kept_coupling import KEPT_PAYLOAD  # noqa: E402

SCHEMA = "functional-correspondence/coupling-paths/v1"
KAPPAS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
EDGES = {"OLMo": "E4_OLMO_7B_BASE_TO_SFT", "Tulu": "E4_TULU_8B_BASE_TO_SFT"}
LENSES = ("general", "instruction")
ATOMIZATION = "contiguous_k16"


def settings() -> list[tuple[str, str, Path]]:
    """(level, cell, folder relative to the results root) of the 8 settings."""
    rows = []
    for lineage, edge in EDGES.items():
        for lens in LENSES:
            rows.append(("activation", f"{lineage}_{lens}_activation",
                         Path("results/method/couplings_activation") / f"{lineage}_{lens}_activation"))
            rows.append(("weight", f"{edge}__{lens}",
                         Path("results/method/couplings_weight") / f"{edge}__{lens}" / ATOMIZATION / "weight"))
    return rows


def rung_row(root: Path, level: str, cell: str, folder: Path, kappa: float) -> dict[str, object]:
    rung = folder / f"kappa-{kappa:.1f}"
    row: dict[str, object] = {"level": level, "cell": cell, "kappa": kappa, "rung": str(rung)}
    if level == "weight":
        row["atomization"] = ATOMIZATION
    state_path, readout = root / rung / "state.json", root / rung / "readout.json"
    state = json.loads(state_path.read_text())["state"] if state_path.is_file() else None
    pinned = root / rung / "pinned_coupling.npz"
    kept = root / rung / KEPT_PAYLOAD
    if state == "CERTIFIED_PINNED" and pinned.is_file() and certificate_path(pinned).is_file() and readout.is_file():
        certificate = json.loads(certificate_path(pinned).read_text())["certificate"]
        row.update(state="CERTIFIED", certified=True, coupling=str(rung / pinned.name),
                   certificate=str(rung / certificate_path(pinned).name),
                   global_LP_gap=certificate.get("global_LP_gap"),
                   scaled_global_LP_gap=certificate.get("scaled_global_LP_gap"))
    elif kept.is_file() and readout.is_file():
        record = json.loads(readout.read_text())
        row.update(state="KEPT_UNCERTIFIED", certified=False, coupling=str(rung / kept.name),
                   global_LP_gap=record.get("kept_round", {}).get("global_LP_gap"),
                   scaled_global_LP_gap=record.get("kept_round", {}).get("scaled_global_LP_gap"))
    else:
        row.update(state="MISSING", certified=False, coupling=None, readout=None, transported_mass_T=None,
                   runner_state=state)
        return row
    row["readout"] = str(rung / readout.name)
    row["transported_mass_T"] = float(json.loads(readout.read_text())["transported_mass"])
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--root", type=Path, default=ROOT, help="folder holding results/ (default: this repository)")
    parser.add_argument("--output", type=Path, default=Path("results/method/coupling_paths.json"),
                        help="relative to --root")
    args = parser.parse_args()
    root = args.root.resolve()
    rungs = [rung_row(root, level, cell, folder, kappa) for level, cell, folder in settings() for kappa in KAPPAS]
    counts = {state: sum(r["state"] == state for r in rungs) for state in ("CERTIFIED", "KEPT_UNCERTIFIED", "MISSING")}
    document = {"schema": SCHEMA, "kappa_grid": list(KAPPAS), "counts": counts, "rungs": rungs}
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    temporary.write_text(json.dumps(document, indent=1, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, output)
    print(json.dumps({"output": str(args.output), **counts}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
