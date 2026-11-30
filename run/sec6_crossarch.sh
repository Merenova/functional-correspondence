#!/usr/bin/env bash
# Section 6.2: ImageNet ViT pair (DeiT III / Swin): effect bank, couplings, coupling vs CKA vs random targets, joint capacity.
# Usage: run/sec6_crossarch.sh [stage ...]   (no stage: all stages in order)
# Image runs use the first visible GPU (select it with CUDA_VISIBLE_DEVICES); the coupling stage needs cuPDLPx.
# Stages outside the default list (run them by name): run_cka_comparison_initial_execute.
# Needs the ImageNet images from run/prepare.sh.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON=${PYTHON:-python}
GPU=${GPU:-0}                                    # --gpu index of the coupling runs
export MC_MODEL_DTYPE=float32
export D1A_IMAGENET_ROOT=${D1A_IMAGENET_ROOT:-artifacts/sec6_crossarch/imagenet}
C=results/sec6_crossarch

# D1a item manifest and effect bank (artifacts/sec6_crossarch/{item_manifest.parquet,effects.npz}); reads configs/production.yaml
# The job then audits the bank (results/sec6_crossarch/effect_bank_audit/, read by no later stage); once both bank
# files exist, a failure of that audit does not stop this runner.
# inferred: the paper's bank came from this job branch run on a remote host and was then copied in by a script not in the release
effect_bank_d1a() {
  "$PYTHON" experiments/method/run_effect_bank_jobs.py run d1a && return
  [ -f artifacts/sec6_crossarch/effects.npz ] && [ -f artifacts/sec6_crossarch/item_manifest.parquet ] || return 1
  echo "effect_bank_d1a: effect bank written; the audit after it failed (section 6.2 does not use it)" >&2
}

# per-unit amounts and signed roles of both ViTs
compute_image_amounts_roles() {
  "$PYTHON" experiments/sec6_crossarch/compute_image_amounts_roles.py --output $C/amounts_roles
}

# nine-rung couplings between the two ViTs, both levels and both directions
fit_image_couplings() {
  local level
  for level in weight activation; do
    "$PYTHON" experiments/sec6_crossarch/fit_image_couplings.py --level $level --gpu "$GPU" --output $C/couplings/$level
  done
  for level in weight activation; do
    "$PYTHON" experiments/sec6_crossarch/fit_image_couplings.py --level $level --direction derivative_to_base --gpu "$GPU" \
      --output $C/couplings/${level}_derivative_to_base
  done
}

# case plans with the top-5 sources at kappa 0.3 (inputs of the top-5 CKA comparison that compare_target_sets reuses)
plan_image_cases_top5() {
  local level dir path
  for level in weight activation; do for dir in base_to_derivative derivative_to_base; do
    path=$C/couplings/$level; [ $dir = base_to_derivative ] || path=${path}_derivative_to_base
    "$PYTHON" experiments/sec6_crossarch/plan_image_cases_top5.py --level $level --direction $dir --transport-path $path \
      --kappa 0.3 --output $C/cka_comparison_top5/plans/${level}_$dir.plan.json
  done; done
}

# case plans with the top-5 sources at kappa 0.2 (inputs of the initial CKA comparison)
plan_image_cases_initial() {
  local level dir path
  for level in weight activation; do for dir in base_to_derivative derivative_to_base; do
    path=$C/couplings/$level; [ $dir = base_to_derivative ] || path=${path}_derivative_to_base
    "$PYTHON" experiments/sec6_crossarch/plan_image_cases_top5.py --level $level --direction $dir --transport-path $path \
      --kappa 0.2 --output $C/cka_comparison_initial/plans/${level}_$dir.plan.json
  done; done
}

# case plans with 20 sources per direction at kappa 0.3 (the 40 cases of Figure 7)
plan_image_cases() {
  local dir path
  for dir in base_to_derivative derivative_to_base; do
    path=$C/couplings/activation; [ $dir = base_to_derivative ] || path=${path}_derivative_to_base
    "$PYTHON" experiments/sec6_crossarch/plan_image_cases.py --level activation --direction $dir --transport-path $path \
      --kappa 0.3 --k 20 --output $C/target_set_comparison/plans/activation_$dir.plan.json
  done
}

# initial CKA comparison on the kappa-0.2 cases: selection and CKA bank (reused by the two stages below)
# reads results/sec6_crossarch/cka_comparison_initial/plans/ (plan_image_cases_initial)
run_cka_comparison_initial() { "$PYTHON" experiments/sec6_crossarch/run_cka_comparison_initial.py --select; }

# initial CKA comparison: dose fit and held-out effects; no later stage or paper number reads them, so this stage
# runs only when named
# needs (not produced by this code): results/sec6_crossarch/earlier_runs/initial_functional_effects.json (supports and
#   fitted coefficients of the coupling arm in an earlier run of the kappa-0.2 cases)
run_cka_comparison_initial_execute() {
  local mode
  for mode in fit execute; do
    "$PYTHON" experiments/sec6_crossarch/run_cka_comparison_initial.py --$mode
  done
}

# top-5 CKA comparison at kappa 0.3: selection, doses, exact D_test effects (reused by compare_target_sets)
# the weight-group source dose 2^-8 is a constant of run_cka_comparison_top5.py (from an earlier preparation run)
run_cka_comparison_top5() {
  local mode
  for mode in select seal execute; do
    PYTORCH_ALLOC_CONF=expandable_segments:True "$PYTHON" experiments/sec6_crossarch/run_cka_comparison_top5.py --$mode
  done
}

# coupling vs CKA vs random target sets, 40 cases (Figure 7, section 6.2 numbers)
compare_target_sets() {
  local mode
  for mode in select seal execute; do
    PYTORCH_ALLOC_CONF=expandable_segments:True "$PYTHON" experiments/sec6_crossarch/compare_target_sets.py --$mode
  done
}

# coupling-free nearest-signed-role arm on the 40 cases (qualitative main-text claim)
compare_nearest_role_targets() {
  local mode
  for mode in seal execute reduce; do
    "$PYTHON" experiments/sec6_crossarch/compare_nearest_role_targets.py --$mode
  done
}

# joint capacity, fit side: source pool, greedy allocation, competing packets
build_joint_packets() { "$PYTHON" experiments/sec6_crossarch/build_joint_packets.py; }

# joint capacity, fit side: CKA top-N targets per packet source (both directions)
score_joint_cka() { "$PYTHON" experiments/sec6_crossarch/score_joint_cka.py; }

# joint capacity: per-packet source and target-arm selections, written before any held-out run
select_joint_targets() { "$PYTHON" experiments/sec6_crossarch/select_joint_targets.py; }

# joint capacity: exact D_test effects of every selected job (qualitative main-text claim)
run_joint_removal() { "$PYTHON" experiments/sec6_crossarch/run_joint_removal.py; }

STAGES=(effect_bank_d1a compute_image_amounts_roles fit_image_couplings plan_image_cases_top5
        plan_image_cases_initial plan_image_cases run_cka_comparison_initial run_cka_comparison_top5 compare_target_sets
        compare_nearest_role_targets build_joint_packets score_joint_cka select_joint_targets run_joint_removal)
EXTRA_STAGES=(run_cka_comparison_initial_execute)
[ $# -gt 0 ] || set -- "${STAGES[@]}"
for stage in "$@"; do
  case " ${STAGES[*]} ${EXTRA_STAGES[*]} " in *" $stage "*) ;; *) echo "unknown stage: $stage (stages: ${STAGES[*]} ${EXTRA_STAGES[*]})" >&2; exit 2 ;; esac
  echo "== $stage"
  "$stage"
done
