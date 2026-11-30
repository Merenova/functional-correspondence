#!/usr/bin/env bash
# The whole pipeline from public data to the paper's numbers and figures.
# Usage: run/all.sh [runner ...]   (no runner: all, starting from preprocessing)
# Runner names: prepare method sec5_prediction sec6_rollback sec3_planted sec4_finetuning sec6_crossarch reproduce_paper
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

RUNNERS=(prepare method sec5_prediction sec6_rollback sec3_planted sec4_finetuning sec6_crossarch reproduce_paper)
[ $# -gt 0 ] || set -- "${RUNNERS[@]}"
for runner in "$@"; do
  case " ${RUNNERS[*]} " in *" $runner "*) ;; *) echo "unknown runner: $runner (runners: ${RUNNERS[*]})" >&2; exit 2 ;; esac
  echo "=== run/$runner.sh"
  "run/$runner.sh"
done
