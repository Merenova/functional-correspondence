#!/usr/bin/env bash
# Section 6.1: rollback of fine-tuning effects (raw change, rankings, readout recovery, think tag, generations).
# Usage: run/sec6_rollback.sh [stage ...]   (no stage: all stages in order)
# Reads the section-2 outputs (run/method.sh) under results/method/.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON=${PYTHON:-python}
DEVICE=${DEVICE:-cuda:0}
GPUS=${GPUS:-0}                                  # generation workers, one per GPU (the paper used 0 1 2 3)
SOURCE_ROOT=${SOURCE_ROOT:-data/lens_sources}   # dataset shards of the lens items (build_lens_items.py --source-root)
HF_CACHE=${HF_CACHE:-data/hf_metadata_cache}  # endpoint tokenizer files as <org>--<repo>/<revision>/ (--hf-cache)
STOP_UTC=${STOP_UTC:-}                           # generate_benchmark_responses stops claiming jobs at this UTC time, HH:MM (default: none)
export MC_MODEL_DTYPE=float32
export CUBLAS_WORKSPACE_CONFIG=:4096:8
R=results/sec6_rollback
CELLS=(OLMo_instruction_weight OLMo_instruction_activation Tulu_instruction_weight Tulu_instruction_activation)

# wait for every background worker; fail if any failed
wait_workers() {
  local pid status=0
  for pid in "$@"; do wait "$pid" || status=1; done
  return $status
}

# weight cells pass the raw-change prepass of their edge
# inferred: the research runner read this path from selection.json parents.weight_group_stats.path, not from argv
wgs() {
  case $1 in
    OLMo_*_weight) echo --weight-group-stats $R/raw_change/prepass/E4_OLMO_7B_BASE_TO_SFT/weight_group_stats.npz ;;
    Tulu_*_weight) echo --weight-group-stats $R/raw_change/prepass/E4_TULU_8B_BASE_TO_SFT/weight_group_stats.npz ;;
  esac
}

# raw change D and target mass M1 per weight group and activation unit (also the section-4 tied-block keys)
measure_raw_change() {
  local edge
  for edge in E4_OLMO_7B_BASE_TO_SFT E4_TULU_8B_BASE_TO_SFT; do
    "$PYTHON" experiments/sec6_rollback/measure_raw_change.py --edge $edge --device "$DEVICE" --batch-size 4 \
      --out-root $R/raw_change --require-dtype float32 --swap-group 48 --gpu-mem-gb 60
  done
}

# ranking by raw change D (all four cells)
# reads the couplings of the 9 rungs: certified, or as listed in results/method/coupling_paths.json (run/method.sh)
rank_by_raw_change() {
  "$PYTHON" experiments/sec6_rollback/rank_by_raw_change.py --out-root $R/raw_change --require-dtype float32
}

# kappa*, ranking by unmatched mass G, Rin, M1, M1 x D and the decile-matched random sets
# reads the couplings of the 9 rungs: certified, or as listed in results/method/coupling_paths.json (run/method.sh)
rank_by_unmatched_mass() { "$PYTHON" experiments/sec6_rollback/rank_by_unmatched_mass.py; }

# mass decomposition M1 = I + Rin + G and M0 = I + Rout + L; rankings I, D_raw, C, L
# reads the couplings as rank_by_unmatched_mass and the Base Instruction effect banks (source mass M0)
rank_by_mass_decomposition() { "$PYTHON" experiments/sec6_rollback/rank_by_mass_decomposition.py; }

# readout recovery per arm and budget (Figure 6a, Tulu "M1 gives the higher gamma")
# reads inputs/exact_removal_items.json (run/prepare.sh build_item_files)
measure_readout_recovery() {
  local budgets cell
  for budgets in "0.05" "0.01 0.10"; do
    for cell in "${CELLS[@]}"; do
      # shellcheck disable=SC2046,SC2086
      "$PYTHON" experiments/sec6_rollback/measure_readout_recovery.py --cell $cell --device "$DEVICE" --batch-size 8 \
        --gpu-mem-gb 60 --out-root $R/rankings --outcomes-subdir outcomes --budgets $budgets \
        --arms unmatched_B remapped_B random_B native mass unmatched_A remapped_A random_A \
        --require-dtype float32 $(wgs $cell)
    done
  done
}

# readout recovery of the decomposed rankings (parity reference for the think-tag rollback)
# reads inputs/exact_removal_items.json (run/prepare.sh build_item_files)
measure_readout_recovery_decomposed() {
  local budgets cell
  for budgets in "0.01 0.05" "0.10"; do
    for cell in "${CELLS[@]}"; do
      # shellcheck disable=SC2046,SC2086
      "$PYTHON" experiments/sec6_rollback/measure_readout_recovery.py --cell $cell --device "$DEVICE" --batch-size 8 \
        --gpu-mem-gb 60 --out-root $R/rankings_decomposed --outcomes-subdir outcomes --budgets $budgets \
        --arms C L D_raw I C_B L_B --require-dtype float32 $(wgs $cell)
    done
  done
}

# 128 new Instruction items disjoint from every earlier item set
# reads inputs/{exact_removal_items,excluded_items,set_item_panels}.json (run/prepare.sh build_item_files)
# The paper's run also excluded two lists of dataset rows found in earlier inputs and results (--extra-exclusions); none of
#   their rows is in the eligible pool (other shards, or longer than the length bound), so the draw is the same without them.
draw_new_instruction_items() {
  HF_HUB_OFFLINE=1 "$PYTHON" experiments/sec6_rollback/draw_new_instruction_items.py \
    --source-root "$SOURCE_ROOT" --hf-cache "$HF_CACHE" \
    --output $R/rollback_new_items/items/x3_items.json
}

# recovery on the 128 new items for G, M1, D_raw, random_A, I at 1%
measure_recovery_on_new_items() {
  "$PYTHON" experiments/sec6_rollback/measure_recovery_on_new_items.py --items $R/rollback_new_items/items/x3_items.json \
    --out-dir $R/rollback_new_items/outcomes/OLMo_instruction_activation --device "$DEVICE" --batch-size 8 --gpu-mem-gb 60
}

# <think> tag rollback: top-k prefixes of G/M1/D at 5 budgets and 5 random draws
select_tag_rollback_units() { "$PYTHON" experiments/sec6_rollback/select_tag_rollback_units.py; }

# <think> tag rollback outcomes (Figure 6b); --host is a record label only and is left at its default
measure_think_tag_rollback() {
  # claim files only mark jobs in progress (a finished condition is its outcome file): drop those of crashed runs
  rm -rf $R/think_tag_rollback/outcomes/claims
  "$PYTHON" experiments/sec6_rollback/measure_think_tag_rollback.py --device "$DEVICE" --gpu-mem-gb 90
}

# 1,024-token greedy generations on Dolci and IFEval (Table 1)
# reads results/sec6_rollback/long_generations/inputs/{ifeval_input_data.jsonl,ifeval_split.json} (run/prepare.sh build_item_files)
generate_long_responses() {
  local g
  local -a pids=()
  # claim files only mark jobs in progress (a finished chunk is its .jsonl file): drop those of crashed runs
  rm -rf $R/long_generations/claims
  for g in $GPUS; do
    CUDA_VISIBLE_DEVICES=$g "$PYTHON" experiments/sec6_rollback/generate_long_responses.py --device cuda:0 \
      --worker w$g --gpu-mem-gb 94 &
    pids+=($!)
  done
  wait_workers "${pids[@]}"
}

# 1% G / M1 / R0 / I units for OLMo and Tulu; GSM8K 200-problem subset
# reads the GSM8K test split from the Hugging Face cache (run/prepare.sh download_gsm8k)
select_benchmark_units() { "$PYTHON" experiments/sec6_rollback/select_benchmark_units.py; }

# IFEval and GSM8K generations under restoration and weight reversion (section 6.1 benchmarks)
# reads results/sec6_rollback/long_generations/inputs/{ifeval_input_data.jsonl,ifeval_split.json} (run/prepare.sh build_item_files)
generate_benchmark_responses() {
  local g lineage
  local -a pids
  # claim files only mark jobs in progress (a finished chunk is its .jsonl file, the Tulu parity gate its
  # logs/parity_tulu.json): drop those of crashed runs
  if [ -d $R/benchmark_generations/claims ]; then
    find $R/benchmark_generations/claims -type f ! -name parity_tulu -delete
    [ -f $R/benchmark_generations/logs/parity_tulu.json ] || rm -f $R/benchmark_generations/claims/parity_tulu
  fi
  for lineage in tulu olmo; do
    pids=()
    for g in $GPUS; do
      CUDA_VISIBLE_DEVICES=$g HF_HUB_OFFLINE=1 "$PYTHON" experiments/sec6_rollback/generate_benchmark_responses.py \
        --lineage $lineage --device cuda:0 --worker g$g --gpu-mem-gb 94 --stop-utc "$STOP_UTC" &
      pids+=($!)
    done
    wait_workers "${pids[@]}"
  done
}

STAGES=(measure_raw_change rank_by_raw_change rank_by_unmatched_mass rank_by_mass_decomposition measure_readout_recovery
        measure_readout_recovery_decomposed draw_new_instruction_items measure_recovery_on_new_items
        select_tag_rollback_units measure_think_tag_rollback generate_long_responses select_benchmark_units
        generate_benchmark_responses)
[ $# -gt 0 ] || set -- "${STAGES[@]}"
for stage in "$@"; do
  case " ${STAGES[*]} " in *" $stage "*) ;; *) echo "unknown stage: $stage (stages: ${STAGES[*]})" >&2; exit 2 ;; esac
  echo "== $stage"
  "$stage"
done
