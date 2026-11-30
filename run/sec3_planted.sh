#!/usr/bin/env bash
# Section 3: planted relations, signed targets, nearest compatible targets in the trained models.
# Usage: run/sec3_planted.sh [stage ...]   (no stage: all stages in order)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON=${PYTHON:-python}
DEVICE=${DEVICE:-cuda:0}
export MC_MODEL_DTYPE=float32

# 3.2 five planted relations vs one-to-one, balanced and pairwise (table), CPU
recover_planted_relations() {
  "$PYTHON" experiments/sec3_planted/recover_planted_relations.py --output results/sec3_planted/planted_relations
}

# 3.3 signed constructions in two-block transformers, CPU
recover_signed_targets() {
  "$PYTHON" experiments/sec3_planted/recover_signed_targets.py --output results/sec3_planted/signed_targets
}

# 3.2 "46%" / "10,585": uncapped nearest-target scan of each activation setting at its kappa*
# reads results/sec5_prediction/target_sets/selection/ (run/sec5_prediction.sh select_target_sets) and the effect banks
#   and axes of run/method.sh (compute_effect_banks, effect_bank_axes)
scan_nearest_targets_activation() {
  local cell
  for cell in OLMo_general_activation OLMo_instruction_activation Tulu_general_activation Tulu_instruction_activation; do
    "$PYTHON" experiments/sec3_planted/scan_nearest_targets_activation.py --cell $cell --device "$DEVICE"
  done
}

# 3.2 the same scan for each weight setting at its kappa*
scan_nearest_targets_weight() {
  local cell
  for cell in OLMo_general_weight OLMo_instruction_weight Tulu_general_weight Tulu_instruction_weight; do
    "$PYTHON" experiments/sec3_planted/scan_nearest_targets_weight.py --cell $cell --device "$DEVICE"
  done
}

STAGES=(recover_planted_relations recover_signed_targets scan_nearest_targets_activation scan_nearest_targets_weight)
[ $# -gt 0 ] || set -- "${STAGES[@]}"
for stage in "$@"; do
  case " ${STAGES[*]} " in *" $stage "*) ;; *) echo "unknown stage: $stage (stages: ${STAGES[*]})" >&2; exit 2 ;; esac
  echo "== $stage"
  "$stage"
done
