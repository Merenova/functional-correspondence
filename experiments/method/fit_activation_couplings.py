#!/usr/bin/env python3
"""Fit the activation couplings with the optimized separator (kappa 0.6 and up in the paper).

The policy's ``geometry.package`` selects the role geometry (``l1_tv`` when absent, the paper's);
another geometry runs its own certified runner on the same kappa sequence.

A rung that stops within the policy's limits without a certificate is kept uncertified
(``geometry/l1_tv/kept_coupling.py``: its last repaired proposal, or nothing if it has none) and the
sequence goes on: the next rung warm-starts from the kept proposal as it would from a certified one
and is certified on its own.  Only a rung whose parent left no proposal at all is skipped.
"""

from __future__ import annotations

import argparse
import fcntl
import importlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["E4_ACCEPT_SCALED_GAP"] = "1e-5"

from functional_correspondence.geometry import load_geometry, policy_geometry
from functional_correspondence.geometry.l1_tv.amount_role_cost import E4_KAPPAS
from functional_correspondence.geometry.l1_tv.certified_runner import (
    L1TVCertifiedRunnerOptions, L1TVCertifiedTransportInput, nonnegative_factors_and_mass,
    signed_factors_and_mass,
)
from functional_correspondence.geometry.l1_tv.certified_runner_optimized import (
    V4_CONFIG, _FrozenRunnerV4Workspace, _atomic_json, _atomic_npz, _load_sidecar,
    run_certified_l1_tv_transport_v4,
)
from functional_correspondence.geometry.l1_tv.direct_grid_optimized import scan_direct_tv_grid_cuda
from functional_correspondence.geometry.l1_tv.execution import load_l1_tv_e4_execution_policy
from functional_correspondence.geometry.l1_tv.kept_coupling import is_uncertified_stop, keep_last_proposal, warm_start_donor

PARENT = {.1: None, .2: .1, .3: .1, .4: .2, .5: .3, .6: .4, .7: .5, .8: .6, .9: .7}


def _precompute_sidecar(
    output: Path, problem: L1TVCertifiedTransportInput, gpu: int, dtype: str,
    workspace: _FrozenRunnerV4Workspace,
) -> Path:
    manifest, arrays = output / "direct_grid_v2.json", output / "direct_grid_v2.npz"
    output.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(output / ".direct-grid-v4.lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        options = L1TVCertifiedRunnerOptions(kappa=.1, gpu=gpu, screen_dtype=dtype, **V4_CONFIG)  # noqa: F841
        if manifest.exists() or arrays.exists():
            if not (manifest.exists() and arrays.exists()): raise RuntimeError("L1_TV_V4_DIRECT_GRID_SIDECAR_INVALID")
            for kappa in E4_KAPPAS: _load_sidecar(manifest, problem, kappa)
            return manifest
        workspace.validate(
            problem.source, problem.target, device=f"cuda:{gpu}", screen_dtype=dtype, **V4_CONFIG
        )
        scan = scan_direct_tv_grid_cuda(problem.source, problem.target, source_mass=problem.source_mass, target_mass=problem.target_mass, device=f"cuda:{gpu}", screen_dtype=dtype, workspace=workspace, **V4_CONFIG)
        payload, points = {}, []
        for point in scan.points:
            key = f"{point.kappa:.1f}"; payload[f"source_has_{key}"] = point.source_has_partner; payload[f"target_has_{key}"] = point.target_has_partner
            points.append({"kappa": point.kappa, "source_no_partner_mass": point.source_no_partner_mass, "target_no_partner_mass": point.target_no_partner_mass, "eligible_pairs": point.eligible_pairs})
        _atomic_npz(arrays, payload)
        _atomic_json(manifest, {"schema": "l1-tv-e4-direct-grid-sidecar/v2", "status": scan.status, "producer": {"direct_grid": scan.metadata.producer_version, "optimized_separator": scan.metadata.exact_primitive_version}, "points": points})
        for kappa in E4_KAPPAS: _load_sidecar(manifest, problem, kappa)
        return manifest
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN); os.close(descriptor)


def _fit_other_geometry(geometry, args: argparse.Namespace) -> None:
    """The same kappa sequence and parents, fitted by another geometry's certified runner."""
    rungs, previous = [], None
    for value in args.kappas:
        kappa = float(value)
        if kappa not in E4_KAPPAS: raise RuntimeError("KAPPA_SEQUENCE_INVALID")
        parent_kappa = PARENT[kappa]
        if parent_kappa is not None and parent_kappa != previous and not (
            previous is None and parent_kappa == args.external_parent_kappa
        ):
            raise RuntimeError("KAPPA_SEQUENCE_TOPOLOGY_INVALID")
        rungs.append((kappa, parent_kappa)); previous = kappa
    runner = importlib.import_module(f"{geometry.__name__}.certified_runner")
    runner.run_certified_kappa_path(
        policy_path=args.policy, source=args.source, target=args.target, kind=args.kind, layout=args.layout,
        gpu=args.gpu, output=args.output, rungs=rungs, screen_dtype=args.screen_dtype, lane=args.sequence,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("policy", "source", "target", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--kind", choices=("signed", "nonnegative"), required=True)
    parser.add_argument("--layout", choices=("atom-by-item", "item-by-atom"), default="atom-by-item")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--sequence", required=True); parser.add_argument("--precompute-direct-grid", action="store_true")
    parser.add_argument("--kappas", type=float, nargs="+", required=True)
    parser.add_argument("--external-parent-kappa", type=float, default=None)
    parser.add_argument("--screen-dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--_v4-isolated-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    geometry = load_geometry(policy_geometry(args.policy))
    if geometry.__name__.rsplit(".", 1)[-1] != "l1_tv":
        _fit_other_geometry(geometry, args)
        return
    if not args._v4_isolated_worker:
        environment = dict(os.environ); environment["L1_TV_V4_ISOLATED_WORKER"] = "1"
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--_v4-isolated-worker"],
            check=True, env=environment,
        )
        return
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    lane_lock = os.open(args.output / f".v4-lane-{args.sequence}.lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(lane_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(lane_lock); raise RuntimeError("L1_TV_V4_DUPLICATE_SEQUENCE") from exc
    policy = load_l1_tv_e4_execution_policy(args.policy)
    source_values, target_values = np.load(args.source, mmap_mode="r", allow_pickle=False), np.load(args.target, mmap_mode="r", allow_pickle=False)
    if args.layout == "atom-by-item": source_values, target_values = source_values.T, target_values.T
    construct = signed_factors_and_mass if args.kind == "signed" else nonnegative_factors_and_mass
    source, source_mass = construct(source_values); target, target_mass = construct(target_values)
    problem = L1TVCertifiedTransportInput(source, target, source_mass, target_mass)
    workspace = _FrozenRunnerV4Workspace.create(
        source, target, device=f"cuda:{args.gpu}", screen_dtype=args.screen_dtype, **V4_CONFIG
    )
    sidecar = _precompute_sidecar(
        args.output, problem, args.gpu, args.screen_dtype, workspace
    ) if args.precompute_direct_grid else args.output / "direct_grid_v2.json"
    previous = None
    external_parent = args.external_parent_kappa
    for value in args.kappas:
        kappa = float(value)
        if kappa not in E4_KAPPAS: raise RuntimeError("L1_TV_V4_SEQUENCE_INVALID")
        parent_kappa = PARENT[kappa]
        if parent_kappa is not None and parent_kappa != previous and not (
            previous is None and parent_kappa == external_parent
        ):
            raise RuntimeError("L1_TV_V4_SEQUENCE_TOPOLOGY_INVALID")
        previous = kappa
        parent = None if parent_kappa is None else warm_start_donor(args.output / f"kappa-{parent_kappa:.1f}")
        if parent_kappa is not None and parent is None:
            print(json.dumps({"event": "rung_skipped_parent_without_proposal", "kappa": kappa, "parent_kappa": parent_kappa}), file=sys.stderr, flush=True)
            continue
        options = L1TVCertifiedRunnerOptions(kappa=kappa, gpu=args.gpu, cupdlpx_call_seconds=policy.cupdlpx_call_seconds, cupdlpx_working_tolerance=policy.cupdlpx_working_tolerance, maximum_outer_rounds=policy.maximum_outer_rounds, cell_wall_seconds=policy.cell_wall_seconds, screen_dtype=args.screen_dtype, **V4_CONFIG)
        if parent_kappa is not None:
            options = replace(options, warm_start_parent_kappa=parent_kappa)
        workspace.validate(
            source, target, device=f"cuda:{args.gpu}", screen_dtype=args.screen_dtype, **V4_CONFIG
        )
        rung = args.output / f"kappa-{kappa:.1f}"
        try:
            run_certified_l1_tv_transport_v4(problem, options=options, output_dir=rung, sidecar=sidecar, warm_start=parent, workspace=workspace)
        except RuntimeError as error:
            if not is_uncertified_stop(error): raise
            kept = keep_last_proposal(
                rung, kappa=kappa, shape=(len(source_mass), len(target_mass)), readout_schema="l1-tv-e4-transport-readout/v1",
                representative_independent=lambda: _load_sidecar(sidecar, problem, kappa),
            )
            print(json.dumps({"event": "rung_uncertified", "kappa": kappa, "kept_coupling": kept is not None}), file=sys.stderr, flush=True)
    fcntl.flock(lane_lock, fcntl.LOCK_UN); os.close(lane_lock)


if __name__ == "__main__": main()
