#!/usr/bin/env bash
# Section 4: checkpoint trajectory (Figure 4), planted relations at scale, half-item refit of the weight couplings,
# same-location roles (Figure 3) with their checks (Appendix E.1), and the reversed-role head of Figure 1b.
# Usage: run/sec4_finetuning.sh [stage ...]   (no stage: all stages in order)
# Figure 2 and 4.1 use the section-2 couplings (run/method.sh). The LP stages need cuPDLPx in $PYTHON's environment
# and use the first visible GPU (select it with CUDA_VISIBLE_DEVICES), as do the exact-removal stages.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON=${PYTHON:-python}
GPU=${GPU:-0}
DEVICE=${DEVICE:-cuda:$GPU}
export MC_MODEL_DTYPE=float32
B=results/sec4_finetuning/checkpoint_trajectory/banks
P=results/sec4_finetuning/checkpoint_trajectory/parity_banks
EP=E4_OLMO_7B_BASE_TO_SFT
# OLMo 3 7B Think SFT checkpoints: label and revision
CKPTS=("Base a81bae42db3975be1671e27b9c9a56da1a9f980f" "1k 9a45447cd55efd41e6eada0da28407277e818c63"
       "5k 18ed40d9aab02a0a1076de0c0585df8e0c47eb59" "10k ad92506c5c9b6dede8c2b922b5d85a848e0b4dc1"
       "21k c6b2fd8c25d5c8d84bfd09d6d3b01497fcb48649" "32k 218fce2cc31c38a4816923142a4e6f593ce33312"
       "Final 6ff857587e040d6d523a3d5f3a56e918f5401d66")
EDGES="E4_OLMO_7B_BASE_TO_SFT E4_TULU_8B_BASE_TO_SFT"  # Base -> SFT edges of the same-location stages
PAIRS=(Base:1k Base:Final Base:5k 1k:5k Base:21k 5k:21k 21k:Final Base:10k 5k:10k 10k:21k Base:32k 21k:32k 32k:Final)

# 4.2 first-order effects of the 768 Instruction items at each checkpoint (item shards as run; 1k-21k ran on CPU)
# inferred: Final as two halves 0/2 1/2 (the paper's Final bank was assembled from shards 1/4 3/4 and a parity rerun)
compute_checkpoint_effects() {
  local ck name rev items endpoint device spec
  for ck in "${CKPTS[@]}"; do
    set -- $ck; name=$1 rev=$2
    case $name in
      Base) endpoint=$EP:base items="0/2 1/2" device=$DEVICE ;;
      Final) endpoint=$EP:sft items="0/2 1/2" device=$DEVICE ;;
      32k) endpoint=$EP:sft items="0:768" device=$DEVICE ;;
      *) endpoint=$EP:sft items="0/4 1/4 2/4 3/4" device=cpu ;;
    esac
    for spec in $items; do
      "$PYTHON" experiments/sec4_finetuning/compute_checkpoint_effects.py --name $name --revision $rev \
        --endpoint $endpoint --items $spec --out $B --device $device
    done
  done
}

# 4.2 stack the per-item vectors of each checkpoint into act_f32.npy
assemble_checkpoint_bank() {
  local ck
  for ck in "${CKPTS[@]}"; do
    set -- $ck
    "$PYTHON" experiments/sec4_finetuning/assemble_checkpoint_bank.py $B $1
  done
}

# 4.2 parity items of the final checkpoint, in float32 and as a bfloat16 dtype probe
compute_parity_items() {
  "$PYTHON" experiments/sec4_finetuning/compute_checkpoint_effects.py --name gpu_fp32_final \
    --revision 6ff857587e040d6d523a3d5f3a56e918f5401d66 \
    --items 0,32,64,96,128,160,192,224,256,320,384,448,512,576,640,704 --out $P --device "$DEVICE"
  MC_MODEL_DTYPE=bfloat16 X27_DTYPE_PROBE=1 "$PYTHON" experiments/sec4_finetuning/compute_checkpoint_effects.py \
    --name gpu_bf16_final --revision 6ff857587e040d6d523a3d5f3a56e918f5401d66 --items 0,32,64,256 --out $P --device "$DEVICE"
}

# 4.2 parity gate: recomputed final-checkpoint items vs the canonical SFT Instruction bank (prints JSON)
# reads results/method/effect_bank_axes/E4_OLMO_7B_BASE_TO_SFT__sft__instruction.npz (run/method.sh effect_bank_axes)
check_checkpoint_parity() {
  "$PYTHON" experiments/sec4_finetuning/check_checkpoint_parity.py gpu_fp32_final $P
  "$PYTHON" experiments/sec4_finetuning/check_checkpoint_parity.py gpu_bf16_final $P
}

# 4.2 edges with K < 0.6, endpoint masses and same- vs different-location role distances per checkpoint pair (Figure 4b)
build_trajectory_edges() {
  local pair
  for pair in "${PAIRS[@]}" Base_canon:Final_canon; do
    "$PYTHON" experiments/sec4_finetuning/build_trajectory_edges.py --pairs $pair --device "$DEVICE"
  done
}

# 4.2 kappa 0.6 coupling per checkpoint pair (Figure 4); the final call without arguments solves Base_canon__Final_canon
fit_trajectory_couplings() {
  local pair
  for pair in "${PAIRS[@]}"; do
    "$PYTHON" experiments/sec4_finetuning/fit_trajectory_couplings.py "${pair%:*}__${pair#*:}"
  done
  "$PYTHON" experiments/sec4_finetuning/fit_trajectory_couplings.py
}

# 4.3 plant stay / split / disappear / appear into the OLMo Instruction activation roles with matched noise
# reads results/sec6_rollback/rankings/selection/ (run/sec6_rollback.sh rank_by_unmatched_mass) and
#   results/sec5_prediction/target_sets/selection/ (run/sec5_prediction.sh select_target_sets), and the effect banks
#   and axes of run/method.sh (compute_effect_banks, effect_bank_axes)
plant_relations_at_scale() {
  "$PYTHON" experiments/sec4_finetuning/plant_relations_at_scale.py A_gauss B_gauss B_bootgauss
}

# 4.3 planted LPs at kappa 0.60 / 0.65 / 0.70 (wrong-target share of matched mass), with the amount variants
fit_planted_couplings() {
  "$PYTHON" experiments/sec4_finetuning/fit_planted_couplings.py A_gauss
  "$PYTHON" experiments/sec4_finetuning/make_planted_amount_variants.py
  "$PYTHON" experiments/sec4_finetuning/fit_planted_couplings.py A_gauss_amtclean A_gauss_amtreal
  "$PYTHON" experiments/sec4_finetuning/fit_planted_couplings.py B_gauss B_bootgauss
}

# 4.3 half-item check: weight couplings refit on each seeded half of the 768 items, kappa 0.1 0.2 0.4 0.6
refit_weight_couplings_half_items() {
  local cell half
  for cell in tulu olmo; do for half in A B; do
    "$PYTHON" experiments/sec4_finetuning/refit_weight_couplings_half_items.py --cell $cell --half $half --gpu "$GPU" \
      --output results/sec4_finetuning/half_item_couplings/${cell}_$half
  done; done
}

# 4.2 same-location roles (Figure 3): 2,000 mass-proportional and 2,000 uniform Base activation units per setting, role
#   distance on the held-out item half to the same-location, activation-profile-nearest, role-nearest and a random SFT
#   unit (CPU, about 5 min per setting); then the float32-screen search against a float64 brute force on one setting
# reads results/method/effect_banks/*/activation_{effects,representation}_atom_by_item_f32.npy (run/method.sh
#   compute_effect_banks) and the item halves of refit_weight_couplings_half_items
measure_same_location_roles() {
  local pair lens
  for pair in $EDGES; do for lens in general instruction; do
    "$PYTHON" experiments/sec4_finetuning/measure_same_location_roles.py act $pair $lens
  done; done
  "$PYTHON" experiments/sec4_finetuning/measure_same_location_roles.py validate E4_TULU_8B_BASE_TO_SFT general
}

# 4.2 weight-cosine nearest SFT unit of each sampled Base unit, same layer and any layer (CPU; reads the four
#   endpoint checkpoints from the Hugging Face cache, HF_HUB_CACHE)
find_weight_nearest_units() {
  local pair lens
  for pair in $EDGES; do
    "$PYTHON" experiments/sec4_finetuning/find_weight_nearest_units.py search $pair
    "$PYTHON" experiments/sec4_finetuning/find_weight_nearest_units.py validate $pair
    for lens in general instruction; do
      "$PYTHON" experiments/sec4_finetuning/find_weight_nearest_units.py eval $pair $lens
    done
  done
}

# 4.2 CKA-nearest SFT unit of the 16 activation sources per setting of the single-target comparison (CPU)
# reads results/sec5_prediction/single_target_cka/<Cell>/{streaming_scores.npz,selection.json} (run/sec5_prediction.sh score_single_target_cka)
find_cka_nearest_units() {
  local pair lens
  for pair in $EDGES; do for lens in general instruction; do
    "$PYTHON" experiments/sec4_finetuning/find_cka_nearest_units.py $pair $lens
  done; done
}

# Appendix E.1 exact check of the first-order role distances: 48 sampled units per setting, stratified by unit type and
#   first-order distance, on 64 held-out items (plan and scores on CPU; exact removal on the GPU, one endpoint at a time)
plan_exact_role_check() { "$PYTHON" experiments/sec4_finetuning/plan_exact_role_check.py; }
run_exact_role_check() {
  local ek
  for ek in tulu_base tulu_sft olmo_base olmo_sft; do
    "$PYTHON" experiments/sec4_finetuning/run_exact_role_check.py run $ek
  done
}
score_exact_role_check() { "$PYTHON" experiments/sec4_finetuning/score_exact_role_check.py; }

# Figure 1b: pool of same-location units with near-identical activation profiles and reversed first-order roles (CPU),
#   the plan for 16 of them, exact removal on 64 random Instruction items (GPU), weight cosines (CPU, checkpoints from
#   the Hugging Face cache) and scores (CPU); Figure 1b draws Tulu head 13/2
select_reversed_role_units() { "$PYTHON" experiments/sec4_finetuning/select_reversed_role_units.py; }
plan_reversed_role_units() { "$PYTHON" experiments/sec4_finetuning/measure_reversed_role_units.py plan; }
measure_reversed_role_units() {
  local ek
  for ek in tulu_base tulu_sft olmo_base olmo_sft; do
    "$PYTHON" experiments/sec4_finetuning/measure_reversed_role_units.py run $ek
  done
}
measure_unit_weight_cosines() { "$PYTHON" experiments/sec4_finetuning/measure_unit_weight_cosines.py; }
score_reversed_role_units() { "$PYTHON" experiments/sec4_finetuning/score_reversed_role_units.py; }

STAGES=(compute_checkpoint_effects assemble_checkpoint_bank compute_parity_items check_checkpoint_parity
        build_trajectory_edges fit_trajectory_couplings plant_relations_at_scale fit_planted_couplings
        refit_weight_couplings_half_items measure_same_location_roles find_weight_nearest_units find_cka_nearest_units
        plan_exact_role_check run_exact_role_check score_exact_role_check select_reversed_role_units
        plan_reversed_role_units measure_reversed_role_units measure_unit_weight_cosines score_reversed_role_units)
[ $# -gt 0 ] || set -- "${STAGES[@]}"
for stage in "$@"; do
  case " ${STAGES[*]} " in *" $stage "*) ;; *) echo "unknown stage: $stage (stages: ${STAGES[*]})" >&2; exit 2 ;; esac
  echo "== $stage"
  "$stage"
done
