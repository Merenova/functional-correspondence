#!/usr/bin/env python3
"""Image-model case plan with an explicit top-K and an explicit kappa (used for the top-20 comparison).

A K-parameterized builder is derived at runtime from the module function's own source text by
replacing its single top-5 slice ``)[:5]`` with ``)[:K]``; everything else (ordering, ties by
atom-ID bytes, 95%-flow prefix, typed states) is the module's code.  With --k 5 this reproduces
the top-5 plans exactly.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import functional_correspondence.experiments.image_case_plans as frozen  # noqa: E402


def topk_builder(k: int):
    src = textwrap.dedent(inspect.getsource(frozen.build_d1a_l1_tv_downstream_cases))
    if src.count(")[:5]") != 1:
        raise SystemExit("FROZEN_TOP5_SLICE_NOT_UNIQUE")
    src = src.replace(")[:5]", f")[:{int(k)}]")
    namespace = dict(vars(frozen))
    exec(compile(src, f"<topk{k}:{frozen.__file__}>", "exec"), namespace)
    return namespace["build_d1a_l1_tv_downstream_cases"]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--level", choices=("weight", "activation"), required=True)
    p.add_argument("--direction", choices=("base_to_derivative", "derivative_to_base"), required=True)
    p.add_argument("--transport-path", type=Path, required=True)
    p.add_argument("--kappa", type=float, required=True)
    p.add_argument("--k", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    frozen._PRIMARY_KAPPA = a.kappa
    frozen.build_d1a_l1_tv_downstream_cases = topk_builder(a.k)
    plan = frozen.create_d1a_l1_tv_downstream_plan(ROOT, level=a.level, direction=a.direction, transport_path=a.transport_path)
    if plan.selected_kappa != a.kappa:
        raise SystemExit("KAPPA_NOT_APPLIED")
    frozen.write_d1a_l1_tv_downstream_plan(plan, a.output)
    print(json.dumps({"level": plan.level, "direction": plan.direction, "kappa": plan.selected_kappa, "k": a.k, "cases": len(plan.cases)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
