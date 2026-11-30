# Where Function Goes: Functional Correspondence from Intervention Effects

Components of two models can do the same job in different places, and components that look alike can
do different jobs. This repository contains the code of the paper: it compares components by what
removing them does to behavior, and matches components of two models when those effects agree.

![Figure 1](assets/figure1.png)

**(a)** Variations of a chain computing 12x. Removing the ×3 stage leaves 4x whether it comes first or
second, so the two stages do the same job at different depths; a stage can also split, merge, disappear
or appear. **(b)** Attention head 13/2 of Llama-3.1-8B before and after SFT into Tülu-3-8B-SFT: its weights are
nearly identical (cosine 0.9998) and its activation profile highly similar (cosine 0.992), yet its signed
roles under exact removal have opposite signs on 45 of 64 instruction items.

## Method

- **Lens.** A set of inputs and a scalar readout of behavior on each (here, length-normalized
  log-probability on pretraining text or on assistant responses).
- **Signed removal effects.** For every component, the change in the readout when it is removed,
  item by item. First-order (gradient) approximations make this feasible for every component of a 7B–8B
  model; interventions are then tested with exact removals.
- **Role and mass.** A component's role is the normalized pattern and direction of its effects across
  items; its mass is its share of the model's total absolute effect.
- **Partial coupling.** Mass is allocated between components of the two models whose roles agree within
  a tolerance (total-variation distance below κ), with each component's mass as its capacity.
  Contributions can stay in place, relocate, split, merge, or remain unmatched.

## Findings

- **Fine-tuning keeps locations, not roles.** In OLMo-3-7B → OLMo-3-7B-Think-SFT and Llama-3.1-8B →
  Tülu-3-8B-SFT, most matched mass stays at the same location, but roles drift: across OLMo's SFT
  checkpoints the share of mass matched at a fixed tolerance falls from 0.91 to 0.39 while under 1% is
  relocated. In the final model, weight and representation similarity still point to the same location.
- **The matches predict interventions they were not fitted to.** They identify where weight removals act
  and select target sets whose joint removal better reproduces a source's effect than targets chosen by
  representation similarity.
- **They guide interventions.** Restoring the 1% of Tülu's units with the most unmatched mass reverses
  its instruction following while generation stays coherent; across vision transformers with different
  architectures, signed roles rank intervention targets better than CKA.

## Code

Code for the main text (Figure 1 and sections 2 to 6) of "Where Function Goes", including the validation
analyses of Appendix E.1 that the main text cites (run as stages of `run/sec4_finetuning.sh`). It has two parts:

- `experiments/` holds the experiment scripts, with one folder per paper section, and `run/` holds
  one shell script per section that runs them in order with the paper's arguments.
  `functional_correspondence/` and `pipeline/` hold the library code they share.
- `paper_reproduce/` computes every number, figure and table of the main text from the experiment
  outputs in `results/`.

Only code, configuration files and the item ID lists (`inputs/item_ids/`) are included; no
experiment outputs and no dataset text.

### Layout

```
experiments/
  method/            effect banks, weight groups, couplings (section 2)
  sec3_planted/      planted relations and signed targets (section 3)
  sec4_finetuning/   checkpoint trajectory, same-location roles, planted-at-scale and half-item checks
                     (section 4, Appendix E.1), the head of Figure 1b
  sec5_prediction/   set distributions and target sets (section 5)
  sec6_rollback/     rollback of fine-tuning effects (section 6.1)
  sec6_crossarch/    image models, cross-architecture targets (section 6.2)
functional_correspondence/      models, lenses, effects, couplings (library)
  correspondence/               shared coupling code (partial transport, LP gap, pinned couplings)
  geometry/l1_tv/               L1 amount, sign-split role, TV cost and the certified coupling solver
  geometry/l2_cosine/           alternative geometry: squared sign-split role, cosine cost (not used in the paper)
pipeline/                       sparse partial-transport solver (library)
run/                            one runner per section
configs/                        experiment configuration (experiment.yaml) and coupling policies
inputs/                         item ID lists (item_ids/); item files and other inputs at run time
paper_reproduce/                numbers, figures and tables of the main text
assets/                         Figure 1 of this README
```

Each script writes to `results/<section>/<experiment>/`; `<section>` is the script's folder under `experiments/`.

### Setup

Python 3.12 and CUDA GPUs: the model stages load 7-8B models in float32 on one GPU, and the generation stages
need about 96 GB of GPU memory.

```
pip install -r requirements.txt
# GPU LP solver cuPDLPx, from source (CUDA 12.4+, CMake 3.21+)
git clone https://github.com/MIT-Lu-Lab/cuPDLPx.git && cd cuPDLPx
git checkout 66e0a0e3367a656f740c573c6d81222268223eb7 && pip install . && cd ..
huggingface-cli login   # gated: meta-llama/Llama-3.1-8B, meta-llama/Llama-3.1-70B (tokenizer), ILSVRC/imagenet-1k
```

### Running

From the repository root:

```
run/all.sh               # the whole pipeline, in this order:
run/prepare.sh           #   downloads (pinned revisions), lens items, item files, model weights
run/method.sh            #   effect banks, weight groups, couplings
run/sec5_prediction.sh
run/sec6_rollback.sh
run/sec3_planted.sh
run/sec4_finetuning.sh
run/sec6_crossarch.sh
run/reproduce_paper.sh   # numbers, figures and tables from results/ (CPU)
```

Each runner runs its stages in order with the paper's arguments; pass stage names to run only those
(`run/sec5_prediction.sh select_target_sets`). Settings such as `PYTHON`, `GPU` and `DEVICE` are environment
variables listed at the top of each runner. Outputs go to `results/<section>/<experiment>/`.

`run/reproduce_paper.sh` checks the 162 numerical claims of the main text, printing for each the paper location,
the printed value and the recomputed one, and writes the figures to `paper_reproduce/figures/out/`.
Set `WHEREFN_RESULTS` to read results from another folder.

### Notes

- No experiment outputs or dataset text are included. The IFEval per-prompt scores of section 6.1 are not
  produced by this code.
- Coupling rungs at kappa above about 0.6 may stop at the solver's round limit without a certificate. The last
  proposal is then kept and marked uncertified (`results/method/coupling_paths.json`); every reporting tolerance
  used in the main text is certified.
- `functional_correspondence/geometry/l2_cosine/` is an alternative role geometry that the paper does not use
  (`GEOMETRY=l2_cosine run/method.sh`).

## License

Apache License 2.0 (`LICENSE`).
