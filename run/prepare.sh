#!/usr/bin/env bash
# Preprocessing: public data -> the item files and inputs every later runner reads.
# Usage: run/prepare.sh [stage ...]   (no stage: all stages in order)
# Downloads from the Hugging Face hub (pinned revisions in configs/experiment.yaml, configs/production.yaml); the gated
# repositories need a Hugging Face token with their terms accepted (README, Setup). The later runners do not download.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON=${PYTHON:-python}
SOURCE_ROOT=${SOURCE_ROOT:-data/lens_sources}   # dataset shards of the lens items, as <org>--<repo>/<revision>/
HF_CACHE=${HF_CACHE:-data/hf_metadata_cache}  # endpoint tokenizer files as <org>--<repo>/<revision>/
IFEVAL_JSONL=${IFEVAL_JSONL:-data/ifeval_input_data.jsonl}  # google/IFEval ifeval_input_data.jsonl
export D1A_IMAGENET_ROOT=${D1A_IMAGENET_ROOT:-artifacts/sec6_crossarch/imagenet}

# behavioral lens items D_mass, D_role, D_exact; downloads the dataset shards and tokenizer files it needs
build_lens_items() {
  "$PYTHON" experiments/method/build_lens_items.py --scientific-config configs/experiment.yaml \
    --source-root "$SOURCE_ROOT" --hf-cache "$HF_CACHE" --output inputs/lens_items.json
}

# google/IFEval prompts (ifeval_input_data.jsonl); revision not recorded: the paper used the file of the main branch
# as downloaded on 2026-09-25 (README, Inputs)
download_ifeval() {
  mkdir -p "$(dirname "$IFEVAL_JSONL")"
  "$PYTHON" -c 'import shutil, sys; from huggingface_hub import hf_hub_download
shutil.copyfile(hf_hub_download("google/IFEval", "ifeval_input_data.jsonl", repo_type="dataset"), sys.argv[1])' "$IFEVAL_JSONL"
}

# full item files from their ID lists in inputs/item_ids/ (inputs/exact_removal_items.json, inputs/excluded_items.json),
# the section 5.1 panels (inputs/set_item_panels.json) and the IFEval split (results/sec6_rollback/long_generations/inputs/)
build_item_files() {
  "$PYTHON" experiments/method/build_item_files.py --config configs/experiment.yaml \
    --source-root "$SOURCE_ROOT" --hf-cache "$HF_CACHE" --ifeval-jsonl "$IFEVAL_JSONL"
}

# GSM8K test split at the pinned revision, into the default Hugging Face cache (read by select_benchmark_units)
download_gsm8k() {
  "$PYTHON" -c 'from huggingface_hub import hf_hub_download
hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset",
                revision="740312add88f781978c0658806c59bc2815b9866")'
}

# ImageNet validation images of the 50 classes used in section 6.2 (pinned shards)
download_imagenet_images() {
  "$PYTHON" experiments/sec6_crossarch/download_imagenet_images.py "$D1A_IMAGENET_ROOT"
}

# model weights at their pinned revisions, into the Hugging Face cache (HF_HOME / HF_HUB_CACHE), for the model-loading
# stages, which run offline: the four endpoints of configs/experiment.yaml models.edges, the five intermediate
# allenai/Olmo-3-7B-Think-SFT checkpoints of section 4 (revisions as in run/sec4_finetuning.sh CKPTS) and the two
# image models of section 6.2; original/ (the Meta-format copy of the Llama weights) is not read and not downloaded
download_models() {
  "$PYTHON" -c 'import sys, yaml
from huggingface_hub import snapshot_download
sys.path.insert(0, ".")
from functional_correspondence.experiments.image_datasets import D1A_ENDPOINTS
edges = yaml.safe_load(open("configs/experiment.yaml"))["models"]["edges"]
pinned = [(edge[side]["repository"], edge[side]["revision"]) for edge in edges.values() for side in ("base", "sft")]
pinned += [("allenai/Olmo-3-7B-Think-SFT", revision) for revision in sys.argv[1:]]
pinned += [(endpoint.repository, endpoint.revision) for endpoint in D1A_ENDPOINTS.values()]
for repository, revision in pinned:
    print(repository, revision, flush=True)
    snapshot_download(repository, revision=revision, ignore_patterns=["original/*"])' \
    9a45447cd55efd41e6eada0da28407277e818c63 18ed40d9aab02a0a1076de0c0585df8e0c47eb59 \
    ad92506c5c9b6dede8c2b922b5d85a848e0b4dc1 c6b2fd8c25d5c8d84bfd09d6d3b01497fcb48649 \
    218fce2cc31c38a4816923142a4e6f593ce33312
}

STAGES=(build_lens_items download_ifeval build_item_files download_gsm8k download_imagenet_images download_models)
[ $# -gt 0 ] || set -- "${STAGES[@]}"
for stage in "$@"; do
  case " ${STAGES[*]} " in *" $stage "*) ;; *) echo "unknown stage: $stage (stages: ${STAGES[*]})" >&2; exit 2 ;; esac
  echo "== $stage"
  "$stage"
done
