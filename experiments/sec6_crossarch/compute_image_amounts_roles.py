#!/usr/bin/env python3
"""Reduce the image-model effect bank to per-unit amounts and signed roles (unified L1)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from functional_correspondence.experiments.image_l1_tv_factors import (  # noqa: E402
    D1AL1TVUnavailable,
    write_d1a_l1_tv_factor_artifact,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        written = write_d1a_l1_tv_factor_artifact(ROOT, args.output)
    except D1AL1TVUnavailable as error:
        print(error.state)
        return 2
    print(written)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
