#!/usr/bin/env python3
"""Band-set runner: measure_replication_sets.py executed unchanged on the band-set selection.

Only module constants are rebound: the default selection path and outcome root.  measure_replication_sets.py then
calls r1.execute_cells_r1 unchanged with its item lookup (the band sets reuse the replication item panels).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.sec5_prediction import measure_replication_sets as x2  # noqa: E402

x2.SELECTION = Path("results/sec5_prediction/band_sets/selected_packet_plan.json")
x2.OUTPUT_ROOT = Path("results/sec5_prediction/band_sets/outcomes")

if __name__ == "__main__":
    raise SystemExit(x2.main())
