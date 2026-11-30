#!/usr/bin/env python3
"""Run the signed-target test (section 3.3) under the unified L1/TV geometry."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from functional_correspondence.experiments import signed_targets  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/sec3_planted/signed_targets")
    args = parser.parse_args()
    signed_targets.run(args.output)
    print(json.dumps(dict(status="COMPLETE", output=str(args.output)), sort_keys=True))


if __name__ == "__main__":
    main()
