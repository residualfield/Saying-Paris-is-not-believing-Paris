# How to reproduce the plots

This repository contains the code and data for *Saying Paris is not believing Paris: transplanting a capital in Qwen2.5-3B* ([saying_paris_is_not_believing_paris.md](saying_paris_is_not_believing_paris.md)).

There are two ways to get the 15 figures of the post:

- **A. Redraw them from the saved results.** No GPU and no model needed; takes about a minute.
- **B. Recompute them from scratch.** Runs Qwen2.5-3B, so it needs a GPU.

## Setup

Python 3.14 was used; recent 3.11+ versions should also work.

```bash
python -m venv .venv
source .venv/bin/activate
# Install torch for your hardware first (CUDA, ROCm or CPU), see https://pytorch.org/get-started/
pip install -r requirements.txt
```

The static PNGs are written by kaleido (version 1 or later), which drives a Chrome or Chromium browser. If none is installed, run `kaleido_get_chrome` once (or `plotly_get_chrome`). `static_figs.py` also works with plotly 5 and `kaleido==0.2.1`, which bundles its own Chromium; the PNGs then differ from the published ones only in font rendering.

The original runs used an AMD RX 9070 XT (16 GB) with ROCm, torch 2.14.1, transformer_lens 2.18.0 and transformers 4.57.6. The model is loaded in bfloat16 (about 6 GB). A CUDA GPU with 16 GB should work the same way.

## A. Redraw the figures from the saved results (no GPU)

`results/` holds the interactive HTML figure written by each experiment script. `make_figures.py` reads the figure data back out of these files and exports the static panels used in the post:

```bash
python make_figures.py --html-dir results --out-dir figures
python make_figures.py --html-dir results --out-dir figures --only fig05 fig11   # just some figures
```

The PNGs it writes are identical to the ones in `figures/`. The HTML files can also be opened in a browser to explore every panel and dropdown, including the ones not shown in the post. They load plotly.js from the plotly CDN, so this needs an internet connection.

## B. Recompute everything from scratch (GPU)

Run every command from the repository root: the scripts read and write files in the current directory. The first run downloads `Qwen/Qwen2.5-3B` from Hugging Face (about 6 GB). The scripts only use the base model and need no login.

Every experiment script ends with `fig.show()`, which opens the figure in a browser tab, and also saves it with `fig.write_html(...)` in the current directory. After running the scripts you need, make the PNGs from these new HTML files:

```bash
python make_figures.py --out-dir figures
```

### Which script makes which figure

| Figure in the post | Script | HTML it writes |
| --- | --- | --- |
| 1. Logit lens | `layer_finder.py` | `layer_finder_heatmap.html` |
| 2. Activation patching (151 pairs) | `clean_corrupted.py` | `clean_corrupted_resid_stages.html` |
| 3. Top-neuron patch, one site | `patch_top_neurons.py` | `patch_top_neurons_layers.html` |
| 4. Combining sites | `patch_combined_all.py` | `patch_combined_all.html` |
| 5. Output vs truth, one dot per country | `truth_vs_output.py` | `truth_vs_output.html` |
| 6. Truth direction by layer and token | `truth_by_token.py` | `truth_by_token.html` |
| 7. Single-layer attention knockout | `attention_knockout_layers.py` | `attention_knockout_layers.html` |
| 8. Per-head attention knockout | `attention_knockout_heads.py` | `attention_knockout_heads.html` |
| 9. Early vs late neuron patch | `patch_early_late.py` | `patch_early_late.html` |
| 10. Rank-one edit (Paris) | `rome_late_edit.py` | `rome_late_edit.html` |
| 11. Forced-strength control (Paris) | `rome_full_strength.py` | `rome_full_strength.html` |
| 12. Few-shot true/false (Paris) | `rome_fewshot_truth.py` | `rome_fewshot_truth.html` |
| 13. Rank-one edit (Tokyo) | `ROME_SOURCE=Japan python rome_late_edit.py` | `rome_late_edit_japan.html` |
| 14. Forced-strength control (Tokyo) | `ROME_SOURCE=Japan python rome_full_strength.py` | `rome_full_strength_japan.html` |
| 15. Few-shot true/false (Tokyo) | `ROME_SOURCE=Japan python rome_fewshot_truth.py` | `rome_fewshot_truth_japan.html` |

Figures 1 to 9 are independent of each other; run them in any order. Figures 10 to 15 depend on the edits, see below.

### The rank-one edits (figures 10 to 15)

`rome_late_edit.py` trains the edits and saves them; the three other `rome_*` scripts load them.

- `rome_late_edit_params.pt` (Paris, per-country and shared edits at layers 30, 31 and 32) and `rome_late_edit_japan_params.pt` (Tokyo, shared edits) are included. When a params file is present, `rome_late_edit.py` loads it and only runs the evaluation; it raises an error if the file was trained with different settings.
- To retrain from scratch, delete or rename the params file. Training first computes the key covariance C at each edit layer, from 500k tokens of the wikitext-103 training split. These covariances are cached in `rome_cache/` (about 485 MB per layer). This is the slowest step of the whole repository.
- The evaluation always needs the wikitext-103 validation split (for the KL check on ordinary text). The `datasets` library downloads it automatically.
- The Tokyo run uses the same 50 edited countries as the Paris run, read from `rome_late_edit_params.pt`, so keep that file even when you only run the Tokyo version.
- Run the Paris version (no variable) before the Tokyo one, and `rome_late_edit.py` before the three follow-up scripts:

```bash
python rome_late_edit.py              # figure 10
python rome_full_strength.py          # figure 11
python rome_fewshot_truth.py          # figure 12
ROME_SOURCE=Japan python rome_late_edit.py        # figure 13
ROME_SOURCE=Japan python rome_full_strength.py    # figure 14
ROME_SOURCE=Japan python rome_fewshot_truth.py    # figure 15
```

Two optional switches of `rome_late_edit.py`:

- `ROME_SMOKE=1`: a tiny run (few countries, few tokens) to check that everything works; its outputs go to `rome_cache/smoke_*`.
- `ROME_REPLOT=1`: redraw `rome_late_edit.html` from `rome_late_edit_results.pt` without loading the model. Copy the results file from `results/` to the root first if you haven't rerun the script.

### Numbers quoted in the text without a figure

| Section of the post | Script |
| --- | --- |
| Setup: PCA sanity check, and the list of countries the model gets right (`capitals_model_knowledge.csv`) | `capitals_sanity_checks.py` |
| 2. Ranking neurons with attribution patching (share of total attribution in the top 100; overlap between countries' top 100, `results/find_weights_pairs_overlap.html`) | `Find_weights.py` |
| 2. Combining sites, per country (every country above 0.5 share flipped, `results/patch_combined_all_by_country.html`) | `patch_combined_all.py` |
| 4. Range and start-layer knockout sweeps | `attention_knockout.py` |
| 4. Combined knockout, fewer neurons | `attention_knockout_topn.py` |
| 4. Combined knockout and each part alone, no-patch control (`results/attention_knockout_control.pt`) | `attention_knockout_control.py` |
| 9. What the edited model writes (free text) | `rome_chat_probe.py` (and `ROME_SOURCE=Japan python rome_chat_probe.py`), written to `rome_chat_probe.csv` / `rome_chat_probe_japan.csv` |

The CSVs of model answers from the original runs are in `results/`. The section 9 table can be recomputed from them without a GPU:

```bash
python rome_chat_probe.py results/rome_chat_probe.csv
ROME_SOURCE=Japan python rome_chat_probe.py results/rome_chat_probe_japan.csv
```

## Data

- **`capitals.csv`**: the 154 (country, capital) pairs used everywhere. It was made by `fetch_capitals.py` from Wikidata, which drops:
  - countries with zero or several current capitals;
  - capitals with the same name as the country;
  - a hand-made list of disputed or recently moved capitals (`MANUAL_EXCLUSIONS`);
  - 9 countries whose capital Qwen2.5-3B gets wrong (`MODEL_MISSES`).

  Wikidata changes over time, so rerunning `fetch_capitals.py` may give a slightly different list. Use the included file to reproduce the post exactly.
- **`capitals_model_knowledge.csv`**: written by `capitals_sanity_checks.py`; the `rome_*` scripts use it to pick countries whose capital the model knows.
- **`clean_corrupted_pairs.csv`**: the (clean, corrupted) country pairs drawn by `clean_corrupted.py` (rewritten when it runs).
- **`results/`**:
  - the HTML figures;
  - the saved tensors (`*_results.pt`, `attention_knockout_heads.pt`, `attention_knockout_control.pt`);
  - the free-text CSVs from the original runs.

## Expect small differences

- Every script fixes its random seeds, but the model runs in bfloat16 on a GPU, so results can differ slightly between hardware and library versions.
- Effects smaller than about 0.01, and close top-1 ties, may come out differently. The effects the post relies on are far larger than that.
- [ASSUMPTIONS.md](ASSUMPTIONS.md) lists the choices and approximations behind each script in more detail.

## The Llama 3.3 70B replication (section 11)

Everything for the replication is in [`llama70b/`](llama70b/README.md): code, results, figures and the report.

- **Redraw its figures (no GPU):** `cd llama70b && python make_figures_llama.py`. It reads `llama70b/results/` and writes `llama70b/figures/`.
- **Rerun it:** it needs about 160 GB of GPU memory (2× H200 were used) and access to the gated model. The stage-by-stage commands are in [llama70b/README.md](llama70b/README.md).

| Figure in section 11 | Static figure | HTML it reads |
| --- | --- | --- |
| 16. Rank-one edit, Llama 70B | `llama70b/figures/fig10_rome_edit.png` | `llama70b/results/stage2/rome_late_edit.html` |
| 17. Few-shot true/false, Llama 70B | `llama70b/figures/fig12_fewshot.png` | `llama70b/results/stage2/rome_fewshot_truth.html` |
