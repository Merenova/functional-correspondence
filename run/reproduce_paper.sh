#!/usr/bin/env bash
# Recompute every main-text number, figure and table from the experiment outputs (CPU, a few minutes).
# Usage: run/reproduce_paper.sh [stage ...]   (no stage: all stages in order)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON=${PYTHON:-python}
# Root that holds results/, artifacts/ and inputs/ (default: this repository).
export WHEREFN_RESULTS=${WHEREFN_RESULTS:-$PWD}

# Figure 1b (writes paper_reproduce/data/sec1_intro/); the abstract and introduction are checked against it and the
# section 4 and 6.1 data
extract_sec1_intro() { "$PYTHON" paper_reproduce/extract/sec1_intro.py; }
# Section 2-3 numbers (writes paper_reproduce/data/sec2_3_planted/)
# reads results/method/coupling_paths.json (run/method.sh index_coupling_paths) and the readouts it lists
# reads results/method/effect_bank_axes/E4_TULU_8B_BASE_TO_SFT__{base,sft}__general.npz (run/method.sh effect_bank_axes)
extract_sec2_3_planted() { "$PYTHON" paper_reproduce/extract/sec2_3_planted.py; }
# Section 4 numbers, Figures 2, 3 and 4, Appendix E.1 checks (about 3 min, 3.4 GB peak memory)
# reads results/method/coupling_paths.json (run/method.sh index_coupling_paths) and the couplings it lists
extract_sec4_finetuning() { "$PYTHON" paper_reproduce/extract/sec4_finetuning.py; }
# Section 5 numbers, Figure 5
extract_sec5_prediction() { "$PYTHON" paper_reproduce/extract/sec5_prediction.py; }
# Section 6.1 numbers, Figure 6, Table 1
# needs (not produced by this code): results/sec6_rollback/benchmark_generations/per_prompt.json
# reads results/sec6_rollback/long_generations/inputs/ifeval_input_data.jsonl (run/prepare.sh build_item_files)
extract_sec6_rollback() { "$PYTHON" paper_reproduce/extract/sec6_rollback.py; }
# Section 6.2 numbers, Figure 7
extract_sec6_crossarch() { "$PYTHON" paper_reproduce/extract/sec6_crossarch.py; }
# All 162 claims, figures in paper_reproduce/figures/out/
run_all() { "$PYTHON" paper_reproduce/run_all.py; }

STAGES=(extract_sec1_intro extract_sec2_3_planted extract_sec4_finetuning extract_sec5_prediction extract_sec6_rollback
        extract_sec6_crossarch run_all)
[ $# -gt 0 ] || set -- "${STAGES[@]}"
for stage in "$@"; do
  case " ${STAGES[*]} " in *" $stage "*) ;; *) echo "unknown stage: $stage (stages: ${STAGES[*]})" >&2; exit 2 ;; esac
  echo "== $stage"
  "$stage"
done
