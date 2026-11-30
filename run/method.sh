#!/usr/bin/env bash
# Section 2: effect banks, weight groups, activation and weight-group couplings.
# Usage: run/method.sh [stage ...]   (no stage: all stages in order)
# The coupling stages need cuPDLPx in $PYTHON's environment (LP worker experiments/method/solve_lp_cupdlpx.py).
# Needs the item files from run/prepare.sh.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON=${PYTHON:-python}
GPU=${GPU:-0}                                    # --gpu index of the coupling runs
DEVICE=${DEVICE:-cuda:$GPU}
# BANK_DEVICES: GPUs of the role-item effect jobs, e.g. "cuda:0, cuda:1" (default: every visible GPU; paper: cuda:0-3).
#   There is one job per endpoint, each on one GPU; the number of GPUs changes only how many jobs run at once.
PROFILES=.cache/e4/profiles                      # 512 role-item profiles; the job runner writes them here (fixed)
GEOMETRY=${GEOMETRY:-l1_tv}                      # role geometry of the activation couplings: l1_tv (paper) or l2_cosine
case $GEOMETRY in
  l1_tv) ACT_POLICY=configs/coupling_activation.yaml ACT_OUT=results/method/couplings_activation ;;
  l2_cosine) ACT_POLICY=configs/coupling_activation_l2_cosine.yaml ACT_OUT=results/l2_cosine/method/couplings_activation ;;
  *) echo "unknown GEOMETRY: $GEOMETRY (l1_tv or l2_cosine)" >&2; exit 2 ;;
esac
export MC_MODEL_DTYPE=float32
EB=results/method/effect_banks
WG=results/method/weight_groups
PAIRS=(E4_OLMO_7B_BASE_TO_SFT E4_TULU_8B_BASE_TO_SFT)
OLMO_BASE="allenai/Olmo-3-1025-7B a81bae42db3975be1671e27b9c9a56da1a9f980f"
OLMO_SFT="allenai/Olmo-3-7B-Think-SFT 6ff857587e040d6d523a3d5f3a56e918f5401d66"
TULU_BASE="meta-llama/Llama-3.1-8B d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"
TULU_SFT="allenai/Llama-3.1-Tulu-3-8B-SFT f2a0b46b0cfda21003c6141b1ff837b7e165524d"
tag() { case $1 in E4_OLMO_7B_BASE_TO_SFT) echo OLMo ;; E4_TULU_8B_BASE_TO_SFT) echo Tulu ;; esac; }

# signed removal effects of the 512 role items per endpoint and lens (jobs main.bank.*), into .cache/e4/profiles/
# inferred: item_batch_size 4 is the overload file of the paper's launch day; the batch size of the final bank jobs is not recorded
effect_bank_profiles() {
  local cfg n
  if [ -z "${BANK_DEVICES:-}" ]; then
    if [ -n "${CUDA_VISIBLE_DEVICES+set}" ]; then n=$(tr ',' '\n' <<<"$CUDA_VISIBLE_DEVICES" | grep -c . || true)
    else n=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true); fi
    [ "${n:-0}" -gt 0 ] || n=1
    BANK_DEVICES=$(seq -s ', ' -f 'cuda:%g' 0 $((n - 1)))
  fi
  cfg=$(mktemp)
  printf 'devices: [%s]\nmax_gpu_jobs_per_device: 1\ncpu_workers: 8\nitem_batch_size: 4\nprewarm_endpoints: true\nmodel_dtype: float32\n' \
    "$BANK_DEVICES" >"$cfg"
  "$PYTHON" experiments/method/run_effect_bank_jobs.py run main --overload-config "$cfg"
  rm -f "$cfg"
}

# the role-item profile caches of the bank endpoints, kept as results/method/effect_bank_axes/ (same npz format;
# read by sec3 scan_nearest_targets_activation, sec4 check_checkpoint_parity / plant_relations_at_scale, sec5 select_target_sets)
effect_bank_axes() {
  local pair side lens
  mkdir -p results/method/effect_bank_axes
  for pair in "${PAIRS[@]}"; do for side in base sft; do for lens in general instruction; do
    cp "$PROFILES/${pair}__${side}__$lens.npz" results/method/effect_bank_axes/
  done; done; done
}

# effect banks: first-order effects of the 256 D_mass items, joined with the 512 role items (768 per endpoint and lens)
# bfloat16 on purpose: the paper's D_mass columns are bitwise equal to a bfloat16 rerun and not to float32
#   (see sec4_finetuning.sh check_checkpoint_parity); this run left MC_MODEL_DTYPE unset (default bfloat16)
compute_effect_banks() {
  local pair side lens
  for pair in "${PAIRS[@]}"; do for side in base sft; do for lens in general instruction; do
    MC_MODEL_DTYPE=bfloat16 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PYTHON" experiments/method/compute_effect_banks.py \
      --config configs/experiment.yaml --endpoint-id "$pair:$side" --lens $lens \
      --historical-root "$PROFILES" --output-root results/method --device "$DEVICE"
  done; done; done
}

# 16-slice contiguous weight groups and their summed effects
# inferred: Tulu architecture given as the SFT repository at the recorded revision f2a0b46b (the run used a local config folder)
build_weight_groups() {
  local pair lens repo
  for pair in "${PAIRS[@]}"; do for lens in general instruction; do
    if [ "$pair" = E4_OLMO_7B_BASE_TO_SFT ]; then repo=$OLMO_BASE; else repo=$TULU_SFT; fi
    set -- $repo
    "$PYTHON" experiments/method/build_weight_groups.py --pairing-id "${pair}__$lens" --repository "$1" --revision "$2" \
      --base-bank $EB/${pair}__base__$lens/weight_effects_atom_by_item_f32.npy \
      --sft-bank $EB/${pair}__sft__$lens/weight_effects_atom_by_item_f32.npy \
      --reference base --partition-kind contiguous --output-root $WG --device cpu
  done; done
}

# The fit stages keep going past a rung that does not certify within the solver policy (maximum_outer_rounds,
#   cell_wall_seconds of the policy file): the rung keeps its last round's repaired proposal as kept_coupling.npz
#   (uncertified), and the next rung warm-starts from it (kept_working_set.npz) and is certified on its own.

# partial coupling between activation units, kappa 0.1 to 0.5 (reference separator)
# note: in Tulu instruction the paper kept 0.1-0.4 from this call and refit 0.5 from 0.3 with
#   --persistent-branch-sequence activation-odd-ti-v3 (stopped after 0.5); this call fits 0.5 from 0.3 directly
fit_activation_couplings_low_kappa() {
  local pair lens
  for pair in "${PAIRS[@]}"; do for lens in general instruction; do
    "$PYTHON" experiments/method/fit_activation_couplings_low_kappa.py --policy "$ACT_POLICY" \
      --source $EB/${pair}__base__$lens/activation_effects_atom_by_item_f32.npy \
      --target $EB/${pair}__sft__$lens/activation_effects_atom_by_item_f32.npy \
      --kind signed --layout atom-by-item --cell-id "$pair/$lens/activation" --gpu "$GPU" \
      --output "$ACT_OUT/$(tag $pair)_${lens}_activation" \
      --maximum-added-per-source 16 --source-block 128 --target-block 8192 --exact-batch 65536 --screen-dtype float32 \
      --kappa 0.1 --kappa 0.2 --kappa 0.3 --kappa 0.4 --kappa 0.5
  done; done
}

# partial coupling between activation units, kappa 0.6 and up (optimized separator; Figure 2, sections 5-6)
# inferred: --kappas / --external-parent-kappa from the recorded lane plan of the optimized separator;
#   the recorded argv took them from a policy flag the release no longer has
fit_activation_couplings() {
  local pair lens cell lane
  for pair in "${PAIRS[@]}"; do for lens in general instruction; do
    cell=$(tag $pair)_${lens}_activation
    for lane in "even 0.4 0.6 0.8" "odd 0.5 0.7 0.9"; do
      set -- $lane
      "$PYTHON" experiments/method/fit_activation_couplings.py --policy "$ACT_POLICY" \
        --source $EB/${pair}__base__$lens/activation_effects_atom_by_item_f32.npy \
        --target $EB/${pair}__sft__$lens/activation_effects_atom_by_item_f32.npy \
        --output "$ACT_OUT/$cell" --kind signed --layout atom-by-item --gpu "$GPU" \
        --sequence ${cell}_$1 --precompute-direct-grid --screen-dtype float32 \
        --kappas $3 $4 --external-parent-kappa $2
    done
  done; done
}

# partial coupling between 16-slice weight groups, kappa chain in even / odd lanes
fit_weight_couplings() {
  local pair lens base sft chain
  local -a chains
  [ "$GEOMETRY" = l1_tv ] || { echo "fit_weight_couplings: L1-TV only (GEOMETRY=$GEOMETRY)" >&2; exit 2; }
  for pair in "${PAIRS[@]}"; do for lens in general instruction; do
    if [ "$pair" = E4_OLMO_7B_BASE_TO_SFT ]; then base=$OLMO_BASE sft=$OLMO_SFT; else base=$TULU_BASE sft=$TULU_SFT; fi
    if [ "$pair/$lens" = E4_OLMO_7B_BASE_TO_SFT/general ]; then
      # OLMo general ran as a pilot sequence of chains (recorded per chain)
      chains=("0.1" "0.2 --external-parent-kappa 0.1" "0.3 0.5 0.7 --external-parent-kappa 0.1"
              "0.4 0.6 0.8 --external-parent-kappa 0.2" "0.9 --external-parent-kappa 0.7")
    else
      chains=("0.1 0.2 0.4 0.6 0.8" "0.3 0.5 0.7 0.9 --external-parent-kappa 0.1")
    fi
    for chain in "${chains[@]}"; do
      # shellcheck disable=SC2086
      "$PYTHON" experiments/method/fit_weight_couplings.py --policy configs/coupling_weight.yaml \
        --pairing-id $pair --lens $lens --partition-arm contiguous_k16 \
        --base-repository ${base% *} --base-revision ${base#* } --sft-repository ${sft% *} --sft-revision ${sft#* } \
        --partition $WG/partitions/${pair}__$lens/contiguous_k16.npz \
        --base-bank $WG/effect_banks/${pair}__$lens/base/weight_effects_atom_by_item_coarse16_contiguous_f32.npy \
        --sft-bank $WG/effect_banks/${pair}__$lens/sft/weight_effects_atom_by_item_coarse16_contiguous_f32.npy \
        --output results/method/couplings_weight/${pair}__$lens/contiguous_k16/weight --kind signed --gpu "$GPU" \
        --kappas $chain
    done
  done; done
}

# index of the coupling used at each kappa of the 8 settings: results/method/coupling_paths.json (CPU)
# lists the certified coupling of a rung, or, where a rung stopped within the solver policy without a certificate,
#   its kept coupling (the last repaired proposal); read by sections 3 to 6 and paper_reproduce/
index_coupling_paths() {
  [ "$GEOMETRY" = l1_tv ] || { echo "index_coupling_paths: L1-TV only (GEOMETRY=$GEOMETRY)" >&2; exit 2; }
  "$PYTHON" experiments/method/index_coupling_paths.py
}

STAGES=(effect_bank_profiles effect_bank_axes compute_effect_banks build_weight_groups
        fit_activation_couplings_low_kappa fit_activation_couplings fit_weight_couplings index_coupling_paths)
[ $# -gt 0 ] || set -- "${STAGES[@]}"
for stage in "$@"; do
  case " ${STAGES[*]} " in *" $stage "*) ;; *) echo "unknown stage: $stage (stages: ${STAGES[*]})" >&2; exit 2 ;; esac
  echo "== $stage"
  "$stage"
done
