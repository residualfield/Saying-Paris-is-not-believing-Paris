# Replication on Llama 3.3 70B

*Analysis by me; code adaptation, runs and a first draft of the write-up by Claude (Anthropic), working as a coding agent.*

This folder repeats the core analysis of the post on `meta-llama/Llama-3.3-70B-Instruct` (80 layers, d_mlp 28,672, 64 query heads). The circuit is traced again from scratch rather than reusing Qwen's layer numbers.

**Result.** The main claim holds at 70B. A rank-one edit makes Llama say Paris (or Tokyo) for 100% of edited countries. Yet the truth probe judges "X is Paris." true for 0% of them, and asked in a few-shot prompt the model answers "false" for 100%. The circuit underneath differs:

- everything happens earlier relative to depth;
- the handover from the country token to " is" is a single step;
- the answer is spread over far more neurons, so a few hundred no longer transplant it;
- the truth check is more redundant across layers.

## Read

- [REPORT.md](REPORT.md): the claim-by-claim comparison with Qwen (holds / partly / fails), the details, and caveats.
- [DECISIONS.md](DECISIONS.md): every choice made during the run, the rules used to pick the patch sites and edit layers (fixed before seeing the 70B data), the read-out and knockout ranges changed after stage 1, and the two analyses added during the run.
- `figures/`: static figures, numbered like the post's (fig 6, 8 and 14 were out of scope; 5b, 9b, 16 and 17 are extra).
- `results/`: interactive HTML figures, result tensors, logs and CSVs.
  - `stage0/`: setup benchmark and template test.
  - `stage1/`: finding the circuit.
  - `stage2/`: everything else. Its sub-folders `alln/`, `ko_context/` and `sweep_early/` hold the additions.

## Differences from the Qwen setup

- **Instruct model.** Llama 3.3 70B has no base release. Prompts are raw text, with no chat template.
- **One-shot prefix.** Every prompt and statement starts with `The capital of Italy is Rome. ` (`common.PROMPT`). Without it, Llama often continues "The capital of France is" with " a …": P(Paris) = 0.07, against 0.99 with the prefix (`results/stage0/template_test.json`). Italy is left out of the dataset. The dataset is rebuilt from the countries Llama gets right: 160 of 162.
- **Core claims only.** Shared edit only, at two layers (L64, L65). Not run: the per-head knockout, the top-N and control knockouts, the truth-by-token map, the free-text probe and the Tokyo forced-strength control.

## Redraw the figures (no GPU)

From this folder, with the repository's `requirements.txt` installed:

```bash
python make_figures_llama.py                 # writes figures/
python make_figures_llama.py --only fig10    # just some
```

`make_figures_llama.py` reads `results/` and uses the repository's `static_figs.py`.

## Rerun the experiments

The model needs about 141 GB in bf16. The runs used 2× H200 (282 GB GPU memory, 2 TB host RAM), and loading peaks at about 140 GB of host RAM. The model is gated: accept the license on Hugging Face and set `HF_TOKEN`. `docker/` holds the image used on Runpod (CUDA 12.6, torch 2.14.1, transformer-lens 2.18.0).

`common.py` holds the shared setup:
- it loads the model once and splits it over all visible GPUs;
- it holds the template;
- it reads every layer choice from `llama_config.json` in the working directory.

`run_stage.py` runs several scripts in one process, so the model is loaded once per stage. Run everything from one output directory:

```bash
mkdir out && cp capitals_full.csv out/ && cd out
python ../run_stage.py stage1                          # dataset, logit lens, activation patching, neuron sweep
# early-layer sweep (layers 0-17), in its own folder:
mkdir sweep_early && cp capitals*.csv sweep_early/ && cd sweep_early
echo '{"sweep_layers": [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17]}' > llama_config.json
python ../../run_stage.py patch_top_neurons.py && cd ..
python ../checkpoint1.py . --write                     # apply the checkpoint-1 rules -> llama_config.json
# (the published run then widened a few read-out ranges by hand; see DECISIONS.md and llama_config_70b.json)
python ../run_stage.py stage2                          # combined patch, truth, knockouts, Paris and Tokyo edits
```

`checkpoint1.py` merges the early-layer sweep from `sweep_early/patch_top_neurons.log` when it is present.

The two additions:
- **All-neuron patch:** `truth_vs_output.py` and `patch_early_late.py` with `TOP_N = 28672`.
- **Knockout control:** `KO_KEY_SETS="all context" python ../run_stage.py attention_knockout.py`, in its own folder.

Timings on 2× H200 are about 3 min to load the model (after an 8 min download), 40 min for stage 1 and 45 min for stage 2.

**Smoke test** on any GPUs, with a non-gated mirror of Llama-3.2-1B (same architecture and tokenizer):

```bash
SMOKE=1 MODEL_NAME=meta-llama/Llama-3.2-1B HF_SOURCE=unsloth/Llama-3.2-1B python ../run_stage.py stage1 stage2
```

Copy `llama_config_smoke1b.json` to `llama_config.json` first.

## Code

The scripts are the repository's scripts, adapted:
- **Model loading** goes through `common.load_model`.
- **Template and layers:** the template and every layer, site and read-out choice come from `common.py` / `llama_config.json`.
- **Multi-GPU:** indices and tensors are moved to the device of the activation they touch (the 70B model is split over GPUs).
- **Scope:** per-country edits are dropped.

Diff any script against its counterpart in the repository root to see the changes. One addition in the shared code: `truth_utils.knockout_masks` has an `"all context"` key set.
