#!/usr/bin/env python3
"""Fit the certified couplings between 16-slice weight groups (section 2 weight couplings).

Follows the *process structure* of ``experiments/method/fit_activation_couplings.py``
(the isolated-worker re-exec, the non-blocking per-chain flock, the
``PARENT``-topology kappa chain with warm-start parent wiring, and fail-closed
argument validation) onto the coarse16 layers:
``functional_correspondence/geometry/l1_tv/coarse16_execution.py`` and
``functional_correspondence/geometry/l1_tv/coarse16_*.py``.  This
script never imports the three fine-unit modules
(``certified_runner.py``, ``separation.py``, ``pinned_coupling.py``)
directly: the coarse16 modules reuse ``separation.py`` and
``pinned_coupling.py`` unmodified (duck-typed) and never reference
``certified_runner.py`` -- see those modules' own docstrings.

No direct-grid sidecar.  fit_activation_couplings.py calls
``_precompute_sidecar`` -> ``scan_direct_tv_grid_cuda`` under a *blocking*
per-cell lock because the fine "direct role incompatibility" (N0/N1)
diagnostic is a 9-kappa grid scan expensive enough to amortize once, up
front, across the whole kappa chain -- and on the fine geometry that grid
scan never finished in 17h.  ``run_coarse16_certified_l1_tv_transport``
(``functional_correspondence/geometry/l1_tv/coarse16_certified_runner.py``)
has **no** ``sidecar`` parameter.  Instead, the coarse runner's own
``_direct_role_incompatibility`` computes that exact diagnostic inline, once per rung, with a single-kappa
``scan_complete_tv_cuda`` call -- affordable precisely because the coarse
Cartesian universe is ~256x smaller than the fine one.  This CLI therefore
never builds, loads, or references any direct-grid sidecar file, coarse or
fine, and never takes a ``--precompute-direct-grid`` flag: there is nothing
to precompute and nothing to lock beyond the per-chain exclusivity below.

A rung that stops within the policy's limits without a certificate is kept
uncertified (``functional_correspondence/geometry/l1_tv/kept_coupling.py``: its
last repaired proposal, or nothing if it has none) and the chain goes on: the
next rung warm-starts from the kept proposal as it would from a certified one
and is certified on its own.  Only a rung whose parent left no proposal at all
is skipped.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Final

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ["E4_ACCEPT_SCALED_GAP"] = "1e-5"

from functional_correspondence.geometry import policy_geometry  # noqa: E402
from functional_correspondence.geometry.l1_tv.amount_role_cost import E4_KAPPAS  # noqa: E402
from functional_correspondence.geometry.l1_tv.coarse16_certified_runner import (  # noqa: E402
    Coarse16CertifiedRunnerOptions,
    Coarse16CertifiedTransportInput,
    _direct_role_incompatibility,
    coarse16_nonnegative_factors_and_mass,
    coarse16_signed_factors_and_mass,
    run_coarse16_certified_l1_tv_transport,
)
from functional_correspondence.geometry.l1_tv.separation import (  # noqa: E402
    CudaTVWorkspace,
)
from functional_correspondence.correspondence.pinned_coupling import (  # noqa: E402
    certificate_path,
)
from functional_correspondence.geometry.l1_tv.kept_coupling import (  # noqa: E402
    is_uncertified_stop,
    keep_last_proposal,
    warm_start_donor,
)
from functional_correspondence.geometry.l1_tv.coarse16_execution import (  # noqa: E402
    PRIMARY_ARM_ID,
    SENSITIVITY_ONLY_ARM_ID,
    assert_endpoints_share_cell_identity,
    load_l1_tv_e4_coarse16_endpoint_geometry,
    load_l1_tv_e4_coarse16_execution_policy,
)

PARENT = {0.1: None, 0.2: 0.1, 0.3: 0.1, 0.4: 0.2, 0.5: 0.3, 0.6: 0.4, 0.7: 0.5, 0.8: 0.6, 0.9: 0.7}

# Per-architecture count of fine weight slices (every native matrix is
# divisible by 16). A pairing not listed here fails closed rather than guessing.
_FINE_ATOM_COUNT = {
    "E4_OLMO_7B_BASE_TO_SFT": 1_581_056,
    "E4_TULU_8B_BASE_TO_SFT": 1_703_936,
}

# Which endpoint role a partition arm's grouping was derived from, per the
# policy file's `coarse_atomization.arms`
# (experiments/method/build_weight_groups.py mints the reference endpoint id
# as f"{pairing_id}__{lens}:{reference_role}"). contiguous_k16 uses no per-
# endpoint data at all.
_ARM_REFERENCE_ROLE: dict[str, str | None] = {
    PRIMARY_ARM_ID: None,
    SENSITIVITY_ONLY_ARM_ID: "base",
}


def _expected_reference_endpoint_id(
    *, pairing_id: str, lens: str, partition_arm_id: str
) -> str | None:
    try:
        role = _ARM_REFERENCE_ROLE[partition_arm_id]
    except KeyError as error:
        raise RuntimeError("L1_TV_COARSE16_UNKNOWN_PARTITION_ARM_ID") from error
    return None if role is None else f"{pairing_id}__{lens}:{role}"


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument(
        "--scientific-config", type=Path, default=ROOT / "configs/experiment.yaml"
    )
    parser.add_argument("--pairing-id", required=True)
    parser.add_argument("--lens", choices=("general", "instruction"), required=True)
    parser.add_argument(
        "--partition-arm", choices=(PRIMARY_ARM_ID, SENSITIVITY_ONLY_ARM_ID), required=True
    )
    parser.add_argument("--base-repository", required=True)
    parser.add_argument("--base-revision", required=True)
    parser.add_argument("--sft-repository", required=True)
    parser.add_argument("--sft-revision", required=True)
    parser.add_argument("--partition", type=Path, required=True)
    parser.add_argument("--base-bank", type=Path, required=True)
    parser.add_argument("--sft-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kind", choices=("signed", "nonnegative"), required=True)
    parser.add_argument(
        "--layout", choices=("atom-by-item", "item-by-atom"), default="atom-by-item"
    )
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument(
        "--kappas",
        type=float,
        nargs="+",
        required=True,
        help="Ordered chain to run in this process invocation, e.g. --kappas 0.1 0.2 0.3.",
    )
    parser.add_argument(
        "--external-parent-kappa",
        type=float,
        default=None,
        help="A lower kappa certified by a PRIOR process invocation that this chain's "
        "first rung should warm-start from (mirrors the fine V4 sequence's "
        "external_parent_kappa). Omit for a cold .1 root.",
    )
    parser.add_argument("--screen-dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument(
        "--sequence",
        choices=("even", "odd", "root"),
        default=None,
        help="Lane identity for the per-cell lock, mirroring the fine V4 --sequence. "
        "Defaults to the branch implied by --kappas. A cell's even and odd chains take "
        "different locks and may run concurrently; a duplicate of the same chain is refused.",
    )
    parser.add_argument("--_coarse16-isolated-worker", action="store_true", help=argparse.SUPPRESS)
    return parser


def _validate_arguments(args: argparse.Namespace) -> None:
    if args.pairing_id not in _FINE_ATOM_COUNT:
        raise RuntimeError("L1_TV_COARSE16_UNKNOWN_PAIRING_FINE_ATOM_COUNT")
    if args.gpu < 0:
        raise RuntimeError("L1_TV_COARSE16_INVALID_GPU")
    if not args.kappas:
        raise RuntimeError("L1_TV_COARSE16_EMPTY_KAPPA_CHAIN")
    if len(set(args.kappas)) != len(args.kappas) or list(args.kappas) != sorted(args.kappas):
        raise RuntimeError("L1_TV_COARSE16_KAPPA_CHAIN_MUST_BE_STRICTLY_ASCENDING")
    for kappa in args.kappas:
        if kappa not in E4_KAPPAS:
            raise RuntimeError("L1_TV_COARSE16_KAPPA_OUTSIDE_FROZEN_GRID")
    if args.external_parent_kappa is not None and args.external_parent_kappa not in E4_KAPPAS:
        raise RuntimeError("L1_TV_COARSE16_EXTERNAL_PARENT_KAPPA_OUTSIDE_FROZEN_GRID")
    if args.external_parent_kappa is not None and args.external_parent_kappa >= args.kappas[0]:
        raise RuntimeError("L1_TV_COARSE16_EXTERNAL_PARENT_KAPPA_NOT_LOWER_THAN_CHAIN_HEAD")
    required_files = (
        args.policy,
        args.scientific_config,
        args.partition,
        args.base_bank,
        args.sft_bank,
    )
    for path in required_files:
        if not path.is_file():
            raise RuntimeError(f"L1_TV_COARSE16_REQUIRED_FILE_MISSING: {path}")


_ODD_BRANCH_KAPPAS: Final = frozenset({0.3, 0.5, 0.7, 0.9})
_EVEN_BRANCH_KAPPAS: Final = frozenset({0.2, 0.4, 0.6, 0.8})


def _lane_sequence(args: argparse.Namespace) -> str:
    """Return the kappa chain (sequence) used to key this cell's lock.

    The PARENT topology is a tree rooted at kappa 0.1 with two branches
    that never touch: even ``.2 -> .4 -> .6 -> .8`` and odd ``.3 -> .5 -> .7 -> .9``.
    Two chains on the same cell therefore write disjoint ``kappa-*`` directories,
    which is why fit_activation_couplings.py keys its lock by sequence and runs both at once.
    An explicit ``--sequence`` wins; otherwise the branch is read off ``--kappas``.
    A chain naming kappas from both branches is rejected rather than guessed at,
    because such a sequence is not a path in the parent tree and would fail the
    topology check later anyway -- failing here names the real problem.
    """

    if args.sequence is not None:
        return str(args.sequence)
    requested = {round(float(kappa), 10) for kappa in args.kappas}
    odd = bool(requested & _ODD_BRANCH_KAPPAS)
    even = bool(requested & _EVEN_BRANCH_KAPPAS)
    if odd and even:
        raise RuntimeError("L1_TV_COARSE16_SEQUENCE_SPANS_BOTH_PARENT_BRANCHES")
    if odd:
        return "odd"
    if even:
        return "even"
    return "root"


def main() -> None:
    parser = _build_argument_parser()
    args = parser.parse_args()
    if policy_geometry(args.policy) != "l1_tv":
        parser.error("weight-group couplings support the L1-TV geometry only (geometry.package of --policy)")

    if not args._coarse16_isolated_worker:
        # Re-exec as an isolated worker process, as in
        # experiments/method/fit_activation_couplings.py: a fresh interpreter per
        # invocation, never a long-lived driver process holding CUDA state
        # across unrelated kappa chains.
        environment = dict(os.environ)
        environment["L1_TV_COARSE16_ISOLATED_WORKER"] = "1"
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                *sys.argv[1:],
                "--_coarse16-isolated-worker",
            ],
            check=True,
            env=environment,
        )
        return

    _validate_arguments(args)
    args.output = args.output.resolve()

    policy = load_l1_tv_e4_coarse16_execution_policy(args.policy)

    fine_atom_count = _FINE_ATOM_COUNT[args.pairing_id]
    expected_reference_endpoint_id = _expected_reference_endpoint_id(
        pairing_id=args.pairing_id, lens=args.lens, partition_arm_id=args.partition_arm
    )

    base_geometry = load_l1_tv_e4_coarse16_endpoint_geometry(
        pairing_id=args.pairing_id,
        lens=args.lens,
        endpoint_role="base",
        partition_arm_id=args.partition_arm,
        repository=args.base_repository,
        revision=args.base_revision,
        scientific_config_path=args.scientific_config,
        partition_path=args.partition,
        expected_fine_atom_count=fine_atom_count,
        expected_reference_endpoint_id=expected_reference_endpoint_id,
        coarse_bank_path=args.base_bank,
    )
    sft_geometry = load_l1_tv_e4_coarse16_endpoint_geometry(
        pairing_id=args.pairing_id,
        lens=args.lens,
        endpoint_role="sft",
        partition_arm_id=args.partition_arm,
        repository=args.sft_repository,
        revision=args.sft_revision,
        scientific_config_path=args.scientific_config,
        partition_path=args.partition,
        expected_fine_atom_count=fine_atom_count,
        expected_reference_endpoint_id=expected_reference_endpoint_id,
        coarse_bank_path=args.sft_bank,
    )
    assert_endpoints_share_cell_identity(base_geometry, sft_geometry)
    print(
        json.dumps(
            {
                "event": "coarse16_geometry_loaded",
                "pairing_id": args.pairing_id,
                "lens": args.lens,
                "partition_arm": args.partition_arm,
                "kappas": args.kappas,
                "external_parent_kappa": args.external_parent_kappa,
            }
        ),
        flush=True,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    # The lock is keyed by SEQUENCE, as in fit_activation_couplings.py's
    # ``.v4-lane-{sequence}.lock``: the PARENT topology splits at kappa 0.1 into
    # an even chain (.2 .4 .6 .8) and an odd chain (.3 .5 .7 .9) that write
    # disjoint kappa-* directories and share no state, so both can run at once.
    # The sequence defaults to the branch implied by the requested kappas, so an
    # even and an odd chain on the same cell take different locks, while a true
    # duplicate of the same chain is still refused.
    lane_lock = os.open(
        args.output / f".coarse16-lane-{_lane_sequence(args)}.lock",
        os.O_RDWR | os.O_CREAT,
        0o644,
    )
    try:
        try:
            fcntl.flock(lane_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("L1_TV_COARSE16_DUPLICATE_LANE") from exc

        base_values = np.load(args.base_bank, mmap_mode="r", allow_pickle=False)
        sft_values = np.load(args.sft_bank, mmap_mode="r", allow_pickle=False)
        if args.layout == "atom-by-item":
            base_values, sft_values = base_values.T, sft_values.T

        construct = (
            coarse16_signed_factors_and_mass
            if args.kind == "signed"
            else (coarse16_nonnegative_factors_and_mass)
        )
        source, source_mass = construct(base_values)
        target, target_mass = construct(sft_values)

        problem = Coarse16CertifiedTransportInput(source, target, source_mass, target_mass)

        base_options = Coarse16CertifiedRunnerOptions(
            kappa=args.kappas[0],
            gpu=args.gpu,
            cupdlpx_call_seconds=policy.cupdlpx_call_seconds,
            cupdlpx_working_tolerance=policy.cupdlpx_working_tolerance,
            maximum_outer_rounds=policy.maximum_outer_rounds,
            cell_wall_seconds=policy.cell_wall_seconds,
            screen_dtype=args.screen_dtype,
        )

        if args.screen_dtype == "float32":
            import torch

            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False

        workspace = CudaTVWorkspace.create(
            source,
            target,
            device=f"cuda:{args.gpu}",
            screen_dtype=args.screen_dtype,
            source_block=base_options.source_block,
            target_block=base_options.target_block,
        )

        previous: float | None = None
        external_parent = args.external_parent_kappa
        for kappa in args.kappas:
            parent_kappa = PARENT[kappa]
            if (
                parent_kappa is not None
                and parent_kappa != previous
                and not (previous is None and parent_kappa == external_parent)
            ):
                raise RuntimeError("L1_TV_COARSE16_SEQUENCE_TOPOLOGY_INVALID")
            parent = None if parent_kappa is None else warm_start_donor(args.output / f"kappa-{parent_kappa:.1f}")
            if parent_kappa is not None and parent is None:
                previous = kappa
                print(
                    json.dumps(
                        {"event": "coarse16_rung_skipped_parent_without_proposal", "kappa": kappa}
                    ),
                    file=sys.stderr,
                    flush=True,
                )
                continue
            options = replace(base_options, kappa=kappa)
            if parent_kappa is not None:
                options = replace(options, warm_start_parent_kappa=parent_kappa)
            workspace.validate(
                source,
                target,
                device=f"cuda:{args.gpu}",
                screen_dtype=args.screen_dtype,
                source_block=options.source_block,
                target_block=options.target_block,
            )
            rung_dir = args.output / f"kappa-{kappa:.1f}"
            started = time.monotonic()
            try:
                run_coarse16_certified_l1_tv_transport(
                    problem,
                    options=options,
                    output_dir=rung_dir,
                    warm_start=parent,
                    workspace=workspace,
                )
            except RuntimeError as error:
                if not is_uncertified_stop(error):
                    raise
                previous = kappa
                kept = keep_last_proposal(
                    rung_dir,
                    kappa=kappa,
                    shape=(len(source_mass), len(target_mass)),
                    readout_schema="l1-tv-coarse16-e4-transport-readout/v1",
                    representative_independent=lambda: _direct_role_incompatibility(problem, options, workspace),
                )
                print(
                    json.dumps(
                        {"event": "coarse16_rung_uncertified", "kappa": kappa, "kept_coupling": kept is not None}
                    ),
                    file=sys.stderr,
                    flush=True,
                )
                continue
            elapsed = time.monotonic() - started
            readout = json.loads((rung_dir / "readout.json").read_text(encoding="utf-8"))
            # The certificate accepted for this rung is recorded next to the
            # pinned coupling (a cache hit never writes a fresh round-NN.json
            # at all), so read it back from there rather than assuming a round
            # index.
            certificate = json.loads(
                certificate_path(rung_dir / "pinned_coupling.npz").read_text(encoding="utf-8")
            ).get("certificate", {})
            direct = readout.get("representative_independent", {})
            print(
                json.dumps(
                    {
                        "event": "coarse16_rung_certified",
                        "kappa": kappa,
                        "elapsed_seconds": elapsed,
                        "transported_mass": readout.get("transported_mass"),
                        "eligible_pairs": direct.get("eligible_pairs"),
                        "source_no_partner_mass": direct.get("source_no_partner_mass"),
                        "target_no_partner_mass": direct.get("target_no_partner_mass"),
                        "LB": certificate.get("LB"),
                        "UB": certificate.get("UB"),
                        "global_LP_gap": certificate.get("global_LP_gap"),
                        "warm_start_parent_kappa": parent_kappa,
                    }
                ),
                flush=True,
            )
            previous = kappa
    finally:
        fcntl.flock(lane_lock, fcntl.LOCK_UN)
        os.close(lane_lock)


if __name__ == "__main__":
    main()
