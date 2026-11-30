#!/usr/bin/env python3
# ruff: noqa: E402
"""Fit an L1-TV coupling path over the kappa grid with full-Cartesian certificates.

This command accepts item-by-atom or atom-by-item effect arrays.  Other
experiments reuse it as their entry point; the runner keeps the same L1
amount/role reduction and certificate machinery.  The policy's
``geometry.package`` selects the role geometry (``l1_tv`` when absent, the
paper's); another geometry fits the same rungs with its own certified runner.

A rung that stops within the policy's limits without a certificate is kept
uncertified (``geometry/l1_tv/kept_coupling.py``: its last repaired proposal,
or nothing if it has none) and the path goes on: a later rung warm-starts from
the kept proposal as it would from a certified one and is certified on its own.
Only a rung without any warm-start donor is skipped.
"""

from __future__ import annotations

import argparse
import fcntl
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# The acceptance gate of the section 2 couplings must be selected before
# global_lp_gap imports. Inheriting a shell's 1e-7/1e-6 setting would change it.
os.environ["E4_ACCEPT_SCALED_GAP"] = "1e-5"

from functional_correspondence.geometry import load_geometry, policy_geometry
from functional_correspondence.geometry.l1_tv.amount_role_cost import E4_KAPPAS, GEOMETRY_ID
from functional_correspondence.geometry.l1_tv.separation import CudaTVWorkspace
from functional_correspondence.geometry.l1_tv.certified_runner import (
    L1TVCertifiedRunnerOptions,
    L1TVCertifiedTransportInput,
    _direct_role_incompatibility,
    nonnegative_factors_and_mass,
    run_certified_l1_tv_transport,
    signed_factors_and_mass,
)
from functional_correspondence.geometry.l1_tv.execution import load_l1_tv_e4_execution_policy
from functional_correspondence.geometry.l1_tv.kept_coupling import is_uncertified_stop, keep_last_proposal, warm_start_donor


_E4_BRANCH_PARENT = {
    0.1: None,
    0.2: 0.1,
    0.3: 0.1,
    0.4: 0.2,
    0.5: 0.3,
    0.6: 0.4,
    0.7: 0.5,
    0.8: 0.6,
    0.9: 0.7,
}

_E4_WEIGHT_SLOT_CELLS = {
    "OLMo_general_weight": "E4_OLMO_7B_BASE_TO_SFT/general/weight",
    "OLMo_instruction_weight": "E4_OLMO_7B_BASE_TO_SFT/instruction/weight",
    "Tulu_general_weight": "E4_TULU_8B_BASE_TO_SFT/general/weight",
    "Tulu_instruction_weight": "E4_TULU_8B_BASE_TO_SFT/instruction/weight",
}
_E4_FUNCTIONAL_CELLS = {
    **_E4_WEIGHT_SLOT_CELLS,
    "OLMo_general_activation": "E4_OLMO_7B_BASE_TO_SFT/general/activation",
    "OLMo_instruction_activation": "E4_OLMO_7B_BASE_TO_SFT/instruction/activation",
    "Tulu_general_activation": "E4_TULU_8B_BASE_TO_SFT/general/activation",
    "Tulu_instruction_activation": "E4_TULU_8B_BASE_TO_SFT/instruction/activation",
}
_E4_ACTIVATION_PATH_CELLS = {
    "OLMo_general_activation": "E4_OLMO_7B_BASE_TO_SFT/general/activation",
    "OLMo_instruction_activation": "E4_OLMO_7B_BASE_TO_SFT/instruction/activation",
    "Tulu_general_activation": "E4_TULU_8B_BASE_TO_SFT/general/activation",
    "Tulu_instruction_activation": "E4_TULU_8B_BASE_TO_SFT/instruction/activation",
}
_WEIGHT_PERSISTENT_BRANCH_SEQUENCES = {
    "weight-even": ("weight", (0.4, 0.6, 0.8)),
    "weight-odd": ("weight", (0.5, 0.7, 0.9)),
}
_ACTIVATION_PERSISTENT_BRANCH_SEQUENCES = {
    "activation-even": ("activation", (0.2, 0.4, 0.6, 0.8)),
    "activation-odd": ("activation", (0.3, 0.5, 0.7, 0.9)),
}
_ACTIVATION_V3_PERSISTENT_BRANCH_SEQUENCES = {
    "activation-even-v3": ("activation", (0.6, 0.8)),
    "activation-odd-v3": ("activation", (0.7, 0.9)),
    "activation-odd-ti-v3": ("activation", (0.5, 0.7, 0.9)),
}
_WEIGHT_V3_PERSISTENT_BRANCH_SEQUENCES = {
    "weight-even-v3": ("weight", (0.4, 0.6, 0.8)),
    "weight-odd-v3": ("weight", (0.5, 0.7, 0.9)),
}
_WEIGHT_V3_SEQUENCE_TAGS = {
    name: frozenset(_E4_WEIGHT_SLOT_CELLS)
    for name in _WEIGHT_V3_PERSISTENT_BRANCH_SEQUENCES
}
_WEIGHT_V3_SEQUENCE_EXTERNAL_PARENTS = {
    "weight-even-v3": 0.2,
    "weight-odd-v3": 0.3,
}
_ACTIVATION_V3_SEQUENCE_TAGS = {
    "activation-even-v3": frozenset(_E4_ACTIVATION_PATH_CELLS),
    "activation-odd-v3": frozenset(_E4_ACTIVATION_PATH_CELLS) - {
        "Tulu_instruction_activation"
    },
    "activation-odd-ti-v3": frozenset({"Tulu_instruction_activation"}),
}
_ACTIVATION_V3_SEQUENCE_EXTERNAL_PARENTS = {
    "activation-even-v3": 0.4,
    "activation-odd-v3": 0.5,
    "activation-odd-ti-v3": 0.3,
}
_PERSISTENT_BRANCH_SEQUENCES = {
    **_WEIGHT_PERSISTENT_BRANCH_SEQUENCES,
    **_ACTIVATION_PERSISTENT_BRANCH_SEQUENCES,
    **_ACTIVATION_V3_PERSISTENT_BRANCH_SEQUENCES,
    **_WEIGHT_V3_PERSISTENT_BRANCH_SEQUENCES,
}


def _persistent_sequence(
    *,
    sequence: str,
    output: Path,
    cell_id: str,
    registered_sequences: dict[str, tuple[str, tuple[float, ...]]],
    sequence_tags: dict[str, frozenset[str]] | None = None,
) -> tuple[float, ...]:
    """Validate one registered kappa branch (even or odd chain) for this output folder."""
    level, expected = registered_sequences[sequence]
    tag = output.resolve().name
    if (
        tag not in _E4_FUNCTIONAL_CELLS
        or _E4_FUNCTIONAL_CELLS[tag] != cell_id
        or not tag.endswith(f"_{level}")
        or (sequence_tags is not None and tag not in sequence_tags[sequence])
    ):
        raise ValueError("L1_TV_BRANCH_SEQUENCE_CELL_OUTPUT_MISMATCH")
    return expected


def _validate_v3_target_slot_shapes(output: Path, requested: tuple[float, ...]) -> None:
    """Admit only runner-owned cache/resume shapes."""
    known_files = {
        "pinned_coupling.npz",
        "certified_working_set.npz", "solver_evidence.json", "readout.json", "state.json",
        "running_working_set.npz",
    }
    for kappa in requested:
        directory = output / f"kappa-{kappa:.1f}"
        if not directory.exists() or not any(directory.iterdir()):
            continue
        names = {entry.name for entry in directory.iterdir()}
        unknown = {
            name for name in names
            if name not in known_files and name != "cupdlpx" and not (
                name.startswith("round-") and name.endswith(".json")
            )
        }
        if unknown or (directory / "cupdlpx").exists() and not (directory / "cupdlpx").is_dir():
            raise ValueError("L1_TV_ACTIVATION_WORKSPACE_V3_TARGET_RUNG_INVALID")
        if "pinned_coupling.npz" in names:
            if not {"certified_working_set.npz", "solver_evidence.json", "state.json"} <= names:
                raise ValueError("L1_TV_ACTIVATION_WORKSPACE_V3_TARGET_RUNG_INVALID")
        elif not {"running_working_set.npz", "state.json"} <= names:
            raise ValueError("L1_TV_ACTIVATION_WORKSPACE_V3_TARGET_RUNG_INVALID")


def _acquire_v3_lane_lock(output: Path, sequence: str) -> int:
    """One OS-held claim on a kappa branch; flock releases automatically if its owner dies."""
    output.mkdir(parents=True, exist_ok=True)
    path = output / f".v3-lane-{sequence}.lock"
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        os.close(descriptor)
        raise RuntimeError("L1_TV_ACTIVATION_WORKSPACE_V3_DUPLICATE_LANE") from error
    payload = json.dumps(
        {"schema": "l1-tv-e4-v3-lane-lock/v1", "pid": os.getpid(), "sequence": sequence},
        sort_keys=True,
    ).encode("utf-8")
    os.ftruncate(descriptor, 0)
    os.write(descriptor, payload)
    os.fsync(descriptor)
    return descriptor


def _release_v3_lane_lock(descriptor: int) -> None:
    fcntl.flock(descriptor, fcntl.LOCK_UN)
    os.close(descriptor)


def _fit_other_geometry(geometry, args: argparse.Namespace) -> None:
    """The requested rungs (from the cold 0.1), each warm-started from the previous one, fitted
    by another geometry's certified runner with the separator settings of its policy."""
    if args.persistent_branch_sequence is not None:
        raise ValueError("PERSISTENT_BRANCH_SEQUENCES_ARE_L1_TV_ONLY")
    requested = tuple(float(value) for value in args.kappa) if args.kappa else E4_KAPPAS
    if any(value not in E4_KAPPAS for value in requested) or tuple(sorted(requested)) != requested or requested[0] != 0.1:
        raise ValueError("KAPPA_PATH_REQUIRES_COLD_KAPPA_0_1")
    rungs = [(kappa, None if index == 0 else requested[index - 1]) for index, kappa in enumerate(requested)]
    runner = importlib.import_module(f"{geometry.__name__}.certified_runner")
    runner.run_certified_kappa_path(
        policy_path=args.policy, source=args.source, target=args.target, kind=args.kind, layout=args.layout,
        gpu=args.gpu, output=args.output, rungs=rungs, screen_dtype=args.screen_dtype, lane="low-kappa",
        cell_id=args.cell_id,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--kind", choices=("signed", "nonnegative"), required=True)
    parser.add_argument(
        "--layout",
        choices=("atom-by-item", "item-by-atom"),
        default="atom-by-item",
    )
    parser.add_argument("--cell-id", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maximum-added-per-source", type=int, default=16)
    parser.add_argument("--source-block", type=int, default=128)
    parser.add_argument("--target-block", type=int, default=8192)
    parser.add_argument("--exact-batch", type=int, default=65536)
    parser.add_argument("--screen-dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument(
        "--kappa",
        type=float,
        action="append",
        help="one E4 rung; repeat to run a prefix",
    )
    parser.add_argument(
        "--persistent-branch-sequence",
        choices=tuple(_PERSISTENT_BRANCH_SEQUENCES),
        help="one registered branch lane; creates one CUDA TV workspace for all its rungs",
    )
    args = parser.parse_args()
    geometry = load_geometry(policy_geometry(args.policy))
    if geometry.__name__.rsplit(".", 1)[-1] != "l1_tv":
        _fit_other_geometry(geometry, args)
        return

    policy = load_l1_tv_e4_execution_policy(args.policy)
    branch_kind = "none"
    if args.persistent_branch_sequence is not None:
        if args.kappa:
            raise ValueError("L1_TV_PERSISTENT_BRANCH_SEQUENCE_ARGUMENT_CONFLICT")
        if args.persistent_branch_sequence in _WEIGHT_PERSISTENT_BRANCH_SEQUENCES:
            registered_sequences = _WEIGHT_PERSISTENT_BRANCH_SEQUENCES
            sequence_tags = None
            external_parents = {"weight-even": 0.2, "weight-odd": 0.3}
            branch_kind = "weight-v2"
        elif args.persistent_branch_sequence in _ACTIVATION_PERSISTENT_BRANCH_SEQUENCES:
            registered_sequences = _ACTIVATION_PERSISTENT_BRANCH_SEQUENCES
            sequence_tags = None
            external_parents = {"activation-even": 0.1, "activation-odd": 0.1}
            branch_kind = "activation-workspace-v1"
        elif args.persistent_branch_sequence in _ACTIVATION_V3_PERSISTENT_BRANCH_SEQUENCES:
            registered_sequences = _ACTIVATION_V3_PERSISTENT_BRANCH_SEQUENCES
            sequence_tags = _ACTIVATION_V3_SEQUENCE_TAGS
            external_parents = _ACTIVATION_V3_SEQUENCE_EXTERNAL_PARENTS
            branch_kind = "activation-workspace-v3"
        else:
            registered_sequences = _WEIGHT_V3_PERSISTENT_BRANCH_SEQUENCES
            sequence_tags = _WEIGHT_V3_SEQUENCE_TAGS
            external_parents = _WEIGHT_V3_SEQUENCE_EXTERNAL_PARENTS
            branch_kind = "weight-workspace-v3"
        requested = _persistent_sequence(
            sequence=args.persistent_branch_sequence,
            output=args.output,
            cell_id=args.cell_id,
            registered_sequences=registered_sequences,
            sequence_tags=sequence_tags,
        )
        branch_mode = "persistent"
    else:
        requested = tuple(args.kappa) if args.kappa else policy.kappa_grid
        branch_mode = "none"
    if not requested or any(value not in policy.kappa_grid for value in requested):
        raise ValueError("L1_TV_KAPPA_PATH_MUST_BE_A_SORTED_FROZEN_GRID_SUBSEQUENCE")
    v3_lane_lock: int | None = None
    if branch_kind in {"activation-workspace-v3", "weight-workspace-v3"}:
        v3_lane_lock = _acquire_v3_lane_lock(args.output, args.persistent_branch_sequence)
        _validate_v3_target_slot_shapes(args.output, requested)
    if branch_mode == "persistent":
        # The exact rung order is not numerical-prefix order.  It is the
        # branch ancestry: .1→even and .1→odd, never cross-branch donation.
        external_parent = external_parents[args.persistent_branch_sequence]
        if any(
            _E4_BRANCH_PARENT[kappa] not in {None, external_parent, *requested}
            for kappa in requested
        ):
            raise ValueError("L1_TV_PERSISTENT_BRANCH_PARENT_UNAVAILABLE")
    elif tuple(sorted(requested)) != requested or requested[0] != 0.1:
        raise ValueError("L1_TV_PATH_REQUIRES_COLD_KAPPA_0_1")
    source_values = np.load(args.source, mmap_mode="r", allow_pickle=False)
    target_values = np.load(args.target, mmap_mode="r", allow_pickle=False)
    if args.layout == "atom-by-item":
        source_values, target_values = source_values.T, target_values.T
    constructor = signed_factors_and_mass if args.kind == "signed" else nonnegative_factors_and_mass
    source, source_mass = constructor(source_values)
    target, target_mass = constructor(target_values)
    args.output.mkdir(parents=True, exist_ok=True)
    workspace = CudaTVWorkspace.create(
        source,
        target,
        device=f"cuda:{args.gpu}",
        screen_dtype=args.screen_dtype,
        source_block=args.source_block,
        target_block=args.target_block,
    )
    completed: list[str] = []  # rungs that left a warm-start donor (certified or kept)
    uncertified: list[float] = []
    skipped: list[float] = []
    prior_dir: Path | None = None
    for kappa in requested:
        if branch_mode == "persistent":
            parent = _E4_BRANCH_PARENT[float(kappa)]
            warm = None if parent is None else warm_start_donor(args.output / f"kappa-{parent:.1f}")
            if parent is not None and warm is None:
                skipped.append(kappa)
                print(json.dumps({"event": "rung_skipped_parent_without_proposal", "kappa": kappa}), file=sys.stderr, flush=True)
                continue
        elif prior_dir is None:
            if uncertified or skipped:
                skipped.append(kappa)
                print(json.dumps({"event": "rung_skipped_no_donor", "kappa": kappa}), file=sys.stderr, flush=True)
                continue
            warm = None
        else:
            # ``policy.warm_donor`` performs the <=0.3 nearest-lower rule.
            # A previous rung must have retained its durable full working
            # graph: certified_working_set.npz, or kept_working_set.npz of a
            # rung kept without a certificate.
            donor = policy.warm_donor(kappa, tuple(float(value) for value in completed))
            if donor is None and (uncertified or skipped):
                skipped.append(kappa)
                print(json.dumps({"event": "rung_skipped_no_donor", "kappa": kappa}), file=sys.stderr, flush=True)
                continue
            if donor is None:
                raise RuntimeError("L1_TV_WARM_DONOR_UNAVAILABLE")
            warm = warm_start_donor(args.output / f"kappa-{donor:.1f}")
            if warm is None:
                raise RuntimeError("L1_TV_WARM_WORKING_STATE_UNAVAILABLE")
        options = L1TVCertifiedRunnerOptions(
            kappa=kappa,
            gpu=args.gpu,
            cupdlpx_call_seconds=policy.cupdlpx_call_seconds,
            cupdlpx_working_tolerance=policy.cupdlpx_working_tolerance,
            maximum_outer_rounds=policy.maximum_outer_rounds,
            cell_wall_seconds=policy.cell_wall_seconds,
            maximum_added_per_source=args.maximum_added_per_source,
            source_block=args.source_block,
            target_block=args.target_block,
            exact_batch=args.exact_batch,
            screen_dtype=args.screen_dtype,
            warm_start_parent_kappa=(
                _E4_BRANCH_PARENT[float(kappa)]
                if branch_mode == "persistent"
                else (None if warm is None else donor)
            ),
        )
        problem = L1TVCertifiedTransportInput(source, target, source_mass, target_mass)
        rung = args.output / f"kappa-{kappa:.1f}"
        try:
            run_certified_l1_tv_transport(
                problem,
                options=options,
                output_dir=rung,
                warm_start=warm,
                workspace=workspace,
            )
        except RuntimeError as error:
            if not is_uncertified_stop(error):
                raise
            uncertified.append(kappa)
            kept = keep_last_proposal(
                rung,
                kappa=kappa,
                shape=(len(source_mass), len(target_mass)),
                readout_schema="l1-tv-e4-transport-readout/v1",
                representative_independent=lambda: _direct_role_incompatibility(problem, options, workspace),
            )
            print(
                json.dumps({"event": "rung_uncertified", "kappa": kappa, "kept_coupling": kept is not None}),
                file=sys.stderr,
                flush=True,
            )
            if kept is not None:
                completed.append(f"{kappa:.1f}")
                prior_dir = args.output / f"kappa-{kappa:.1f}"
            continue
        completed.append(f"{kappa:.1f}")
        prior_dir = args.output / f"kappa-{kappa:.1f}"
        print(json.dumps({"kappa": kappa}), flush=True)
    if branch_mode == "persistent":
        if v3_lane_lock is not None:
            _release_v3_lane_lock(v3_lane_lock)
        return
    (args.output / "path.json").write_text(
        json.dumps(
            {
                "schema": "l1-tv-certified-transport-path/v1",
                "geometry_id": GEOMETRY_ID,
                "claim_scope": "CONDITIONAL_ON_PINNED_CERTIFIED_PRIMAL",
                "cell_id": args.cell_id,
                "kappas": list(requested),
                **({"uncertified_kappas": uncertified} if uncertified else {}),
                **({"skipped_kappas": skipped} if skipped else {}),
                "engineering_working_set": {
                    "maximum_added_per_source": args.maximum_added_per_source,
                    "source_block": args.source_block,
                    "target_block": args.target_block,
                    "exact_batch": args.exact_batch,
                    "screen_dtype": args.screen_dtype,
                },
            },
            sort_keys=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if v3_lane_lock is not None:
        _release_v3_lane_lock(v3_lane_lock)


if __name__ == "__main__":
    main()
