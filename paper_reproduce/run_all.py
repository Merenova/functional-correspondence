"""Reproduce every main-text number and figure from data/ and print one line per claim.

Usage: python paper_reproduce/run_all.py [--no-figures]
Each section module defines `checks() -> list[Check]`; each figure module defines `render() -> Path`.
Exit status is nonzero if any claim fails.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

SECTIONS = ["sec1_intro", "sec2_3_planted", "sec4_finetuning", "sec5_prediction", "sec6_rollback", "sec6_crossarch"]


def main() -> int:
    rows, failed = [], 0
    for name in SECTIONS:
        if not (HERE / f"{name}.py").exists():
            print(f"(missing {name}.py)")
            failed += 1
            continue
        for c in importlib.import_module(name).checks():
            rows.append(c)
            failed += not c.ok
    for c in rows:
        print(c.row())
    if "--no-figures" not in sys.argv:
        for f in sorted((HERE / "figures").glob("fig*.py")) + sorted((HERE / "figures").glob("tab*.py")):
            mod = importlib.import_module(f"figures.{f.stem}")
            print(f"figure  {f.stem:<40} -> {mod.render().relative_to(HERE)}")
    print(f"{len(rows) - failed} of {len(rows)} claims reproduced")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
