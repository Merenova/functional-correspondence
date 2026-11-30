#!/usr/bin/env python3
"""Build the 16-slice weight groups and their summed effect banks for one endpoint pairing.

This is data engineering over already-materialized fine banks: it
loads only a real endpoint's architecture (``torch.device("meta")``, no
weight download, no storage allocated for any parameter) to recover the true
native block layout for whichever endpoint it is pointed at, then streams the
existing fine bank through the unchanged aggregation pre-pass in
``geometry/l1_tv/coarse16_partition.py``. Nothing here hardcodes an atom count,
block size, or architecture: OLMo (1,581,056 atoms, blocks in {4096, 11008})
and Tulu/Llama-3.1-8B (1,703,936 atoms, blocks in {1024, 4096, 14336}) are the
same code path, and a model whose native matrices are not all divisible by 16
fails closed in ``native_blocks_from_slices`` rather than silently reshaping.

It is not the coarse L1-TV run itself; it only prepares the partition and the
coarse banks that run consumes.

The grouping code is in ``functional_correspondence/atoms/coarse16.py`` and
``functional_correspondence/geometry/l1_tv/coarse16_partition.py``.

Run with ``--help`` for every argument. No interactive prompts; every failure is a typed, prefixed message
on stderr and a nonzero exit code; progress lines go to stderr (safe to
``tail -f`` a redirected log); re-running with outputs already present
reuses them rather than overwriting.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402

from functional_correspondence.atoms.coarse16 import (  # noqa: E402
    GROUP_SIZE,
    native_blocks_from_slices,
)
from functional_correspondence.atoms.native import enumerate_native_weight_slices  # noqa: E402
from functional_correspondence.geometry.l1_tv import coarse16_partition as coarse16  # noqa: E402


_ARCHITECTURE_FIELDS = (
    "model_type",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
)

_PARTITION_FILENAME = {
    "contiguous": "contiguous_k16.npz",
    "balanced_tv_kmedoids": "balanced_tv_kmedoids_defined_only_v1_k16.npz",
}


class PrepassError(RuntimeError):
    """A typed, unattended-safe failure: always caught, logged, exit(1)."""


def _log(message: str) -> None:
    print(
        f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {message}",
        file=sys.stderr,
        flush=True,
    )


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--pairing-id", required=True, help="e.g. E4_OLMO_7B_BASE_TO_SFT__general")
    parser.add_argument("--repository", required=True, help="HF repo id defining the architecture")
    parser.add_argument("--revision", required=True)
    parser.add_argument(
        "--sft-repository",
        default=None,
        help="optional: if given (with --sft-revision), its architecture is "
        "cross-checked against --repository/--revision before anything runs",
    )
    parser.add_argument("--sft-revision", default=None)
    parser.add_argument("--base-bank", type=Path, required=True)
    parser.add_argument("--sft-bank", type=Path, required=True)
    parser.add_argument(
        "--reference",
        choices=("base", "sft"),
        default="base",
        help="which endpoint's bank a similarity-based partition is derived from "
        "(ignored for --partition-kind contiguous)",
    )
    parser.add_argument("--partition-kind", choices=tuple(_PARTITION_FILENAME), required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="auto: cuda:<gpu-index> if available, else the canonical numpy "
        "path. cpu: force the canonical numpy path. cuda: force the torch "
        "path on --gpu-index, failing closed if CUDA is unavailable.",
    )
    parser.add_argument(
        "--gpu-index",
        type=int,
        default=0,
        help="bounds this process to exactly one GPU (e.g. fan out one "
        "process per index across 8 idle GPUs); unused for --device cpu",
    )
    parser.add_argument("--group-size", type=int, default=GROUP_SIZE)
    return parser.parse_args(argv)


def _resolve_device_backend(device_arg: str, gpu_index: int) -> str | None:
    """Return the ``device`` argument for the coarse16 derivation functions.

    ``None`` selects the canonical numpy formula; any other value is a torch
    device string. This never silently substitutes CPU for an explicitly
    requested GPU.
    """

    if device_arg == "cpu":
        return None
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise PrepassError("L1_TV_COARSE16_CUDA_REQUESTED_BUT_UNAVAILABLE")
        if gpu_index < 0 or gpu_index >= torch.cuda.device_count():
            raise PrepassError(
                f"L1_TV_COARSE16_GPU_INDEX_OUT_OF_RANGE: {gpu_index} "
                f"(device_count={torch.cuda.device_count()})"
            )
        return f"cuda:{gpu_index}"
    # auto
    if torch.cuda.is_available() and 0 <= gpu_index < torch.cuda.device_count():
        return f"cuda:{gpu_index}"
    return None


def _load_architecture_blocks(repository: str, revision: str, group_size: int):
    config = AutoConfig.from_pretrained(repository, revision=revision)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    slices = enumerate_native_weight_slices(model)
    blocks = native_blocks_from_slices(slices, group_size=group_size)
    return config, blocks


def _cross_check_architecture(base_config, sft_repository: str, sft_revision: str) -> None:
    sft_config = AutoConfig.from_pretrained(sft_repository, revision=sft_revision)
    mismatched = [
        field
        for field in _ARCHITECTURE_FIELDS
        if getattr(base_config, field, None) != getattr(sft_config, field, None)
    ]
    if mismatched:
        raise PrepassError(f"L1_TV_COARSE16_BASE_SFT_ARCHITECTURE_MISMATCH: fields={mismatched}")


def _build_bank(
    bank_path: Path, partition, output_path: Path, *, group_batch: int = 4096
) -> None:
    if output_path.is_file():
        _log(f"EXISTING: {output_path}")
        return
    _log(f"AGGREGATING: {bank_path} -> {output_path}")
    coarse16.aggregate_fine_bank_to_coarse(
        bank_path, partition, output_path, group_batch=group_batch
    )
    _log(f"DONE: {output_path}")


def run(args: argparse.Namespace) -> dict[str, object]:
    if args.base_bank.resolve() == args.sft_bank.resolve():
        raise PrepassError("L1_TV_COARSE16_BASE_AND_SFT_BANK_PATHS_MUST_DIFFER")
    for path in (args.base_bank, args.sft_bank):
        if not path.is_file():
            raise PrepassError(f"L1_TV_COARSE16_REQUIRED_BANK_MISSING: {path}")

    device_backend = _resolve_device_backend(args.device, args.gpu_index)
    _log(f"resolved device backend: {device_backend or 'numpy:cpu (canonical)'}")

    _log(f"loading architecture: {args.repository}@{args.revision} (meta device, no weights)")
    base_config, blocks = _load_architecture_blocks(args.repository, args.revision, args.group_size)
    fine_atom_count = sum(block.size for block in blocks)
    _log(
        f"native blocks: {len(blocks)}, fine atoms: {fine_atom_count}, "
        f"all divisible by {args.group_size}"
    )

    if args.sft_repository:
        if not args.sft_revision:
            raise PrepassError("L1_TV_COARSE16_SFT_REVISION_REQUIRED_WITH_SFT_REPOSITORY")
        _log(f"cross-checking architecture against {args.sft_repository}@{args.sft_revision}")
        _cross_check_architecture(base_config, args.sft_repository, args.sft_revision)

    partitions_dir = args.output_root / "partitions" / args.pairing_id
    partition_path = partitions_dir / _PARTITION_FILENAME[args.partition_kind]
    reference_bank = args.base_bank if args.reference == "base" else args.sft_bank
    reference_endpoint_id = f"{args.pairing_id}:{args.reference}"

    if args.partition_kind == "contiguous":
        derived = coarse16.derive_contiguous_partition(blocks, group_size=args.group_size)
    else:
        _log(
            f"deriving balanced_tv_kmedoids_defined_only_v1 from {reference_endpoint_id} "
            f"on {device_backend or 'numpy:cpu'}"
        )
        derived = coarse16.derive_balanced_tv_kmedoids_partition(
            blocks,
            reference_bank,
            reference_endpoint_id=reference_endpoint_id,
            group_size=args.group_size,
            device=device_backend,
        )
    partition = coarse16.publish_partition(partition_path, derived)
    _log(
        f"partition ready: kind={partition.kind} rule_id={args.partition_kind} "
        f"path={partition_path} "
        f"device_backend={partition.device_backend}"
    )

    bank_dir = args.output_root / "effect_banks" / args.pairing_id
    filename = f"weight_effects_atom_by_item_coarse16_{args.partition_kind}_f32.npy"
    bank_paths = {}
    for endpoint_label, bank_path in (("base", args.base_bank), ("sft", args.sft_bank)):
        output_path = bank_dir / endpoint_label / filename
        _build_bank(bank_path, partition, output_path)
        bank_paths[endpoint_label] = str(output_path)

    return {
        "pairing_id": args.pairing_id,
        "partition_kind": args.partition_kind,
        "reference_endpoint_id": reference_endpoint_id,
        "device_backend": partition.device_backend,
        "partition_path": str(partition_path),
        "fine_atom_count": fine_atom_count,
        "group_count": partition.group_count,
        "bank_paths": bank_paths,
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    try:
        summary = run(args)
    except PrepassError as error:
        _log(f"L1_TV_COARSE16_PREPASS_FAILED: {error}")
        return 1
    except Exception as error:  # unattended-safe: still typed, still exit(1)
        _log(f"L1_TV_COARSE16_PREPASS_UNEXPECTED_FAILURE: {type(error).__name__}: {error}")
        return 1
    print(json.dumps(summary, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    import os

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    sys.exit(main())
