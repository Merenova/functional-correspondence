#!/usr/bin/env python3
"""Image-model case plan (top-5 sources) at an explicit kappa.

The selection code reads the module-level ``_PRIMARY_KAPPA`` at call time; this
entry point sets it to the explicit ``--kappa`` for the duration of this process
only and verifies the plan records that kappa.  Everything else (top-5
positive-outflow sources, canonical ties, 95%-flow prefix, equal-cardinality
local min-TV, complete nine-rung path) is the module's own code path.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import functional_correspondence.experiments.image_case_plans as frozen  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--level", choices=("weight", "activation"), required=True)
    p.add_argument("--direction", choices=("base_to_derivative", "derivative_to_base"), required=True)
    p.add_argument("--transport-path", type=Path, required=True)
    p.add_argument("--kappa", type=float, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.kappa not in tuple(round(i / 10, 1) for i in range(1, 10)):
        raise SystemExit("KAPPA_NOT_ON_GRID")
    frozen._PRIMARY_KAPPA = a.kappa
    plan = frozen.create_d1a_l1_tv_downstream_plan(ROOT, level=a.level, direction=a.direction, transport_path=a.transport_path)
    if plan.selected_kappa != a.kappa:
        raise SystemExit("KAPPA_NOT_APPLIED")
    frozen.write_d1a_l1_tv_downstream_plan(plan, a.output)
    print(json.dumps({"level": plan.level, "direction": plan.direction, "kappa": plan.selected_kappa, "cases": len(plan.cases)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
