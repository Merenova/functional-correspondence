#!/usr/bin/env bash
# Section 5: set distributions (5.1, replication, bands) and target-set removals (5.2).
# Usage: run/sec5_prediction.sh [stage ...]   (no stage: all stages in order)
# Reads the section-2 outputs (run/method.sh) under results/method/.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON=${PYTHON:-python}
DEVICE=${DEVICE:-cuda:0}
SOURCE_ROOT=${SOURCE_ROOT:-data/lens_sources}   # dataset shards of the lens items (build_lens_items.py --source-root)
HF_CACHE=${HF_CACHE:-data/hf_metadata_cache}  # endpoint tokenizer files as <org>--<repo>/<revision>/ (--hf-cache)
export MC_MODEL_DTYPE=float32
R=results/sec5_prediction
CELLS=(OLMo/general OLMo/instruction Tulu/general Tulu/instruction)

# 5.1 rung of each setting (both levels certified, matched mass nearest one half) and its set plan, CPU
# reads results/method/coupling_paths.json (run/method.sh index_coupling_paths) and inputs/set_item_panels.json
plan_top_flow_inputs() { "$PYTHON" experiments/sec5_prediction/plan_top_flow_inputs.py; }

# 5.1 top-flow sets: 8 weight-group sets per setting from the top 1% of row flow
# reads results/sec5_prediction/top_flow_sets_inputs/ (plan_top_flow_inputs)
select_top_flow_sets() {
  "$PYTHON" experiments/sec5_prediction/select_top_flow_sets.py \
    --output-root $R/top_flow_sets --output $R/top_flow_sets/selected_packet_plan.json
}

# 5.1 predicted vs observed set distributions (Figure 5); two shards of 4 sets per setting
# reads inputs/exact_removal_items.json (run/prepare.sh build_item_files)
measure_set_distributions() {
  local cell packets
  for cell in "${CELLS[@]}"; do
    for packets in 0,1,2,3 4,5,6,7; do
      PYTORCH_ALLOC_CONF=expandable_segments:True "$PYTHON" experiments/sec5_prediction/measure_set_distributions.py \
        --selection $R/top_flow_sets/selected_packet_plan.json --output-root $R/top_flow_sets/outcomes \
        --cell "$cell" --packets "$packets" --activation-capture-layer-chunk 4 --device "$DEVICE" --execute
    done
  done
}

# 5.1 replication: new source/target/restoration item panels
# reads inputs/{exact_removal_items,excluded_items,set_item_panels}.json (run/prepare.sh build_item_files)
# optional, overlap record only: results/sec6_rollback/rollback_new_items/items/x3_items.json (run/sec6_rollback.sh draw_new_instruction_items)
# The paper's run also excluded two lists of dataset rows found in earlier inputs and results (--extra-exclusions); none of
#   their rows is in the eligible pool (other shards, or longer than the length bound), so the draw is the same without them.
draw_replication_items() {
  HF_HUB_OFFLINE=1 "$PYTHON" experiments/sec5_prediction/draw_replication_items.py \
    --source-root "$SOURCE_ROOT" --hf-cache "$HF_CACHE" \
    --output $R/replication_sets/items/x2_items.json
}

# 5.1 replication sets: 1-2% row-flow band, 8 per setting
select_replication_sets() { "$PYTHON" experiments/sec5_prediction/select_replication_sets.py; }

# 5.1 replication on new items: per set, source profile (S job) then the set removal (P job)
measure_replication_sets() {
  local cell k
  for k in 0 1 2 3 4 5 6 7; do for cell in "${CELLS[@]}"; do
    PYTORCH_ALLOC_CONF=expandable_segments:True "$PYTHON" experiments/sec5_prediction/measure_replication_sets.py \
      --cell "$cell" --packets "$k" --device "$DEVICE" --execute --source-only
  done; done
  for k in 0 1 2 3 4 5 6 7; do for cell in "${CELLS[@]}"; do
    PYTORCH_ALLOC_CONF=expandable_segments:True "$PYTHON" experiments/sec5_prediction/measure_replication_sets.py \
      --cell "$cell" --packets "$k" --device "$DEVICE" --execute
  done; done
}

# 5.1 lower-flow bands: mid band and random band, 4+4 per setting
select_band_sets() { "$PYTHON" experiments/sec5_prediction/select_band_sets.py; }

# 5.1 lower-flow band outcomes (same S/P jobs as the replication runner)
measure_band_sets() {
  local cell k
  for k in 0 1 2 3 4 5 6 7; do
    for cell in OLMo/instruction Tulu/instruction OLMo/general Tulu/general; do
      PYTORCH_ALLOC_CONF=expandable_segments:True "$PYTHON" experiments/sec5_prediction/measure_band_sets.py \
        --cell "$cell" --packets "$k" --device "$DEVICE" --execute --source-only
    done
  done
  for k in 0 1 2 3 4 5 6 7; do
    for cell in OLMo/instruction Tulu/instruction OLMo/general Tulu/general; do
      PYTORCH_ALLOC_CONF=expandable_segments:True "$PYTHON" experiments/sec5_prediction/measure_band_sets.py \
        --cell "$cell" --packets "$k" --device "$DEVICE" --execute
    done
  done
}

# 5.2 kappa*, sources and coupling / CKA / random / same-location target sets, one call per setting
# reads results/method/coupling_paths.json (run/method.sh index_coupling_paths; all 9 rungs need a coupling, certified or kept)
# reads results/method/effect_bank_axes/ and inputs/exact_removal_items.json (run/method.sh effect_bank_axes, run/prepare.sh build_item_files)
select_target_sets() {
  local cell edge lens level
  for cell in E4_OLMO_7B_BASE_TO_SFT:general:weight E4_OLMO_7B_BASE_TO_SFT:instruction:weight \
              E4_TULU_8B_BASE_TO_SFT:general:weight E4_TULU_8B_BASE_TO_SFT:instruction:weight \
              E4_OLMO_7B_BASE_TO_SFT:general:activation E4_TULU_8B_BASE_TO_SFT:general:activation \
              E4_OLMO_7B_BASE_TO_SFT:instruction:activation E4_TULU_8B_BASE_TO_SFT:instruction:activation; do
    IFS=: read -r edge lens level <<<"$cell"
    "$PYTHON" experiments/sec5_prediction/select_target_sets.py --profile r12 \
      cell --edge-id "$edge" --lens "$lens" --level "$level" --device "$DEVICE"
  done
}

# 5.2 check the 8 settings and write target_sets/selection.json (reads selection_work/ written by select_target_sets)
seal_target_sets() { "$PYTHON" experiments/sec5_prediction/select_target_sets.py --profile r12 seal; }

# Appendix F.2 single-target comparison: 16 activation sources per setting (2 per depth half x mass quartile) and the
#   CKA of each with every SFT unit, read by run/sec4_finetuning.sh find_cka_nearest_units (Appendix E.1)
# bfloat16 on purpose: the paper's scores were computed with the runtime default (bfloat16), batches of 32 items
# reads results/method/coupling_paths.json (run/method.sh index_coupling_paths) and the effect banks
score_single_target_cka() {
  local edge lens
  for edge in E4_OLMO_7B_BASE_TO_SFT E4_TULU_8B_BASE_TO_SFT; do for lens in general instruction; do
    MC_MODEL_DTYPE=bfloat16 "$PYTHON" experiments/sec5_prediction/score_single_target_cka.py \
      --edge-id $edge --lens $lens --device "$DEVICE"
  done; done
}

# 5.2 exact removal of each source and target set on 128 held-out items (Figure 5, section 5.2 numbers)
# reads inputs/exact_removal_items.json (run/prepare.sh build_item_files)
# optional (reuses 20 identical effect vectors): results/sec5_prediction/target_sets_first_design/outcomes/
measure_target_set_removals() {
  local cell
  for cell in OLMo_general_weight OLMo_general_activation OLMo_instruction_activation OLMo_instruction_weight \
              Tulu_general_weight Tulu_general_activation Tulu_instruction_weight Tulu_instruction_activation; do
    MC_E5W_ITEM_BATCH_SIZE=32 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      "$PYTHON" experiments/sec5_prediction/measure_target_set_removals.py --profile r12 --cell-label "$cell" --device "$DEVICE"
  done
}

STAGES=(plan_top_flow_inputs select_top_flow_sets measure_set_distributions draw_replication_items select_replication_sets
        measure_replication_sets select_band_sets measure_band_sets select_target_sets seal_target_sets
        score_single_target_cka measure_target_set_removals)
[ $# -gt 0 ] || set -- "${STAGES[@]}"
for stage in "$@"; do
  case " ${STAGES[*]} " in *" $stage "*) ;; *) echo "unknown stage: $stage (stages: ${STAGES[*]})" >&2; exit 2 ;; esac
  echo "== $stage"
  "$stage"
done
