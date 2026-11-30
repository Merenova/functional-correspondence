#!/usr/bin/env python3
"""Compute one endpoint/lens's first-order effects on the D_mass items and assemble the D_func effect bank."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from functional_correspondence.l1_tv_bank_assembly import (  # noqa: E402
    assemble_unified_primitive_bank,
    materialize_missing_mass_primitives,
)
from functional_correspondence.model_effect_runtime import (  # noqa: E402
    load_frozen_hf_endpoint,
    validate_common_manifest_from_config,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--endpoint-id", required=True)
    parser.add_argument("--lens", choices=("general", "instruction"), required=True)
    parser.add_argument("--historical-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    manifest = validate_common_manifest_from_config(args.config)
    safe_endpoint = args.endpoint_id.replace(":", "__")
    stem = f"{safe_endpoint}__{args.lens}"
    mass_dir = args.output_root / "effect_banks_mass_items" / stem
    unified_dir = args.output_root / "effect_banks" / stem
    prefix = f"{safe_endpoint}__{args.lens}"
    historical_bank = args.historical_root / f"{prefix}.npz"
    historical_weight = args.historical_root / f"{prefix}.weight_item_values_f32.npy"
    historical_activation = args.historical_root / f"{prefix}.activation_item_values_f32.npy"
    historical_representation = (
        args.historical_root / f"{prefix}.activation_representation_item_values_f32.npy"
    )
    for path in (
        args.config,
        historical_bank,
        historical_weight,
        historical_activation,
        historical_representation,
    ):
        if not path.is_file():
            raise RuntimeError(f"L1_TV_REQUIRED_INPUT_UNAVAILABLE: {path}")

    loaded = load_frozen_hf_endpoint(args.config, args.endpoint_id, device=torch.device(args.device))
    try:
        materialize_missing_mass_primitives(
            loaded,
            manifest,
            lens=args.lens,
            output_dir=mass_dir,
        )
    finally:
        del loaded
        torch.cuda.empty_cache()
    metadata = assemble_unified_primitive_bank(
        mass_dir=mass_dir,
        historical_bank_path=historical_bank,
        historical_weight_path=historical_weight,
        historical_activation_path=historical_activation,
        historical_representation_path=historical_representation,
        output_dir=unified_dir,
    )
    print(f"L1_TV_UNIFIED_BANK_READY: {metadata}")


if __name__ == "__main__":
    # Offline execution is required after the exact revisions are staged.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    main()
