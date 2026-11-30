#!/usr/bin/env python3
"""Run one image-model L1-TV complete-universe certified transport path.

The numerical settings intentionally differ from the section 2 couplings: 1e-6 and a
300-second cuPDLPx attempt.  This command is transport only; support selection
and exact adjudication must consume the resulting pinned representatives.
"""

# ruff: noqa: E402  # The image-model gap policy must be set before the runner imports.

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# Must precede the runner's import of global_lp_gap.  An inherited setting of the
# section 2 couplings would otherwise silently change the image-model acceptance gate.
os.environ["E4_ACCEPT_SCALED_GAP"] = "1e-6"

from functional_correspondence.geometry.l1_tv.amount_role_cost import GEOMETRY_ID
from functional_correspondence.geometry.l1_tv.certified_runner import (
    L1TVCertifiedRunnerOptions,
    L1TVCertifiedTransportInput,
    run_certified_l1_tv_transport,
)
from functional_correspondence.geometry.l1_tv.separation import CompactL1TVFactors
from functional_correspondence.experiments.image_l1_tv_stopping import D1L1TVStoppingContract
from functional_correspondence.experiments.image_l1_tv_factors import load_d1a_l1_tv_factors
from functional_correspondence.experiments.image_l1_tv_execution import D1AL1TVExecutionPolicy


def _compact(factor) -> CompactL1TVFactors:
    """Preserve the image model's 100 signed-class coordinates as an expanded measure."""

    roles = np.asarray(factor.roles, dtype=np.float64)
    amounts = np.asarray(factor.amounts, dtype=np.float64)
    defined = np.asarray(factor.defined, dtype=np.bool_)
    if (
        roles.ndim != 2
        or roles.shape[1] != 100
        or amounts.shape != (roles.shape[0],)
        or defined.shape != amounts.shape
        or np.any(amounts < 0)
        or not np.all(np.isfinite(roles[defined]))
        or not np.all(np.isfinite(amounts))
        or not np.allclose(roles[defined].sum(axis=1), 1.0, rtol=0.0, atol=1e-12)
        or np.any(roles[defined] < 0)
    ):
        raise ValueError("INVALID_D1A_L1_TV_FACTOR_MEASURE")
    # ``nonnegative`` is the physical storage form: roles already contain the
    # logically sign-split [positive-class, negative-class] probability axis.
    # The shared measure deliberately marks zero amount roles undefined with
    # NaNs.  The scanner excludes them by ``defined``; replace only their
    # non-semantic storage with zeros before handing arrays to GPU code.
    compact_roles = np.where(defined[:, None], roles, 0.0)
    return CompactL1TVFactors._new(compact_roles, amounts * 50.0, defined.copy(), "nonnegative")


def _record_operator_interruption(output: Path, *, level: str, kappa: float) -> None:
    path = output / f"kappa-{kappa:.1f}" / "operator_interruption.json"
    path.write_text(
        json.dumps(
            {
                "schema": "d1-l1-tv-operator-interruption/v1",
                "state": "INCOMPLETE_RESUMABLE",
                "level": level,
                "kappa": kappa,
                "promotion": "FORBIDDEN_UNTIL_CERTIFIED_PATH_COMPLETION",
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def _write_path_once(path: Path, document: dict[str, object]) -> None:
    """A completed path is written once; a later invocation cannot truncate it."""

    encoded = json.dumps(document, sort_keys=True, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        # link(2) is atomic create-if-absent and therefore cannot replace a
        # prior path or expose a partially-written permanent file.
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except FileExistsError as error:
        if path.read_text(encoding="utf-8") != encoded:
            raise RuntimeError("D1A_L1_TV_PATH_CONFLICT") from error
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", choices=("weight", "activation"), required=True)
    parser.add_argument(
        "--direction",
        choices=("base_to_derivative", "derivative_to_base"),
        default="base_to_derivative",
        help="Endpoint direction; never inferred from an output path.",
    )
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kappa", action="append", type=float)
    parser.add_argument("--maximum-added-per-source", type=int, default=16)
    parser.add_argument("--source-block", type=int, default=128)
    parser.add_argument("--target-block", type=int, default=8192)
    parser.add_argument("--exact-batch", type=int, default=65536)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda _signum, _frame: (_ for _ in ()).throw(KeyboardInterrupt))
    policy = D1AL1TVExecutionPolicy()
    stopping = D1L1TVStoppingContract()
    selected = tuple(args.kappa) if args.kappa else policy.kappa_grid
    if (
        not selected
        or selected != policy.kappa_grid[: len(selected)]
    ):
        raise ValueError("D1A_L1_TV_KAPPA_PATH_MUST_BE_FROZEN_SORTED_PREFIX")
    factors = load_d1a_l1_tv_factors(ROOT)
    source_side, target_side = (
        ("base", "derivative")
        if args.direction == "base_to_derivative"
        else ("derivative", "base")
    )
    source = _compact(factors[(source_side, args.level)])
    target = _compact(factors[(target_side, args.level)])
    args.output.mkdir(parents=True, exist_ok=True)
    completed: list[float] = []
    for kappa in selected:
        directory = args.output / f"kappa-{kappa:.1f}"
        warm = None
        if completed:
            donor = max(completed)
            warm = args.output / f"kappa-{donor:.1f}" / "certified_working_set.npz"
            if not warm.is_file():
                raise RuntimeError("D1A_L1_TV_CERTIFIED_LOWER_KAPPA_WARM_STATE_UNAVAILABLE")
        options = L1TVCertifiedRunnerOptions(
            kappa=kappa,
            gpu=args.gpu,
            cupdlpx_call_seconds=stopping.cupdlpx_call_seconds,
            cupdlpx_working_tolerance=stopping.cupdlpx_working_tolerance,
            maximum_outer_rounds=stopping.maximum_outer_rounds,
            cell_wall_seconds=stopping.cell_wall_seconds,
            solver_policy="d1_cupdlpx_then_pot",
            pot_initial_iteration_budget=stopping.pot_initial_iteration_budget,
            maximum_added_per_source=args.maximum_added_per_source,
            source_block=args.source_block,
            target_block=args.target_block,
            exact_batch=args.exact_batch,
            global_gap_tolerance=stopping.global_gap_tolerance,
        )
        try:
            run_certified_l1_tv_transport(
                L1TVCertifiedTransportInput(
                    source,
                    target,
                    factors[(source_side, args.level)].amounts,
                    factors[(target_side, args.level)].amounts,
                ),
                options=options,
                output_dir=directory,
                warm_start=warm,
            )
        except KeyboardInterrupt:
            _record_operator_interruption(args.output, level=args.level, kappa=kappa)
            print("INCOMPLETE_RESUMABLE")
            return 2
        completed.append(float(f"{kappa:.1f}"))
        print(json.dumps({"kappa": kappa, "state": "CERTIFIED"}), flush=True)
    # A prefix is only an operational warm-cache.  Publishing it as a path
    # would make a later nine-rung completion ambiguous.  The durable path
    # object appears once, only after the complete grid is certified.
    if selected == policy.kappa_grid:
        _write_path_once(
            args.output / "path.json",
            {
                "schema": "d1a-l1-tv-certified-transport-path/v1",
                "geometry_id": GEOMETRY_ID,
                "claim_scope": "CONDITIONAL_ON_PINNED_CERTIFIED_SOLVER_REPRESENTATIVE",
                "level": args.level,
                "direction": args.direction,
                "kappas": list(selected),
            },
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
