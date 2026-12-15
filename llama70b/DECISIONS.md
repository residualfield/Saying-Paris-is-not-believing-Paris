# Decisions log (Llama 3.3 70B remake)

## 2026-12-15: Stage 0 (setup and benchmark)

Pod `9adiglun66ww1t`: 2× H200 SXM, secure cloud, US-CO-1, $10.58/h. Ran from 16:10 to 16:44 UTC (about 34 min, so about $6), then deleted. Results are in `results/stage0/`.

### What was measured

| Step | Result |
|---|---|
| Image pull (GHCR, 4 GB layer) | ~7 min |
| Weight download (131 GB) | 8.2 min |
| Load into TransformerLens, 2 GPUs | 2.8–3.3 min; 66 GB per GPU; host RAM peak 136 GB (pod has 2 TB) |
| Forward with cache at all 80 layers | 5–7 ms per statement |
| Plain forward | ~4 ms per prompt (batch ≥ 50) |
| Attribution backward, 150 prompts | 0.65 s in one chunk; peak 86 GB per GPU |
| ROME covariance, 500k tokens, 2 layers | ~1.8 min (extrapolated) + ~20 s solve |
| ROME shared-edit training | ~0.35 s per chunk step, so ~3.5 min per layer (60 steps × 10 chunks) |

Compute is cheap. Most of the cost will be fixed overheads (image pull, download, model loads) and idle time while the results are analysed at checkpoints.

### What Llama knows with the post's template

`The capital of {X} is` gets the capital top-1 for 147/163 countries (Qwen: 154/163). All 16 misses predict " a" (a description such as "…is a city of…"), and the capital is then 2nd. This hits famous capitals the most, including both sources:

- P(Paris | France) = 0.07 (Qwen 0.46);
- P(Tokyo | Japan) = 0.23.

The capital is in the top 2 for 159/163.

### Template test (`results/stage0/template_test.json`)

| Template | Correct top-1 | Median P | P(Paris\|France) | P(Tokyo\|Japan) |
|---|---|---|---|---|
| `The capital of {X} is` (post) | 147 | 0.65 | 0.07 | 0.23 |
| `The capital city of {X} is` | 147 | 0.69 | 0.05 | 0.22 |
| `The capital of {X} is the city of` | 161 | 0.96 | 0.24 (" love") | 0.94 |
| `The capital of Italy is Rome. The capital of {X} is` | 161 (misses: Moldova " Ch" vs " Chi", Ukraine " Kiev") | 0.99 | 0.99 | 0.99 |
| two-shot (Italy, Kenya) | 160 | 0.99 | 0.98 | 0.99 |
| `Q: What is the capital of {X}?\nA: The capital of {X} is` | 163 | 0.997 | 0.98 | 0.99 |

**Decided:** the one-shot Italy template (next section).

## 2026-12-15: Template and scope (author's decision)

- **Template:** the one-shot prefix `The capital of Italy is Rome. ` goes in front of every prompt and statement (`common.PROMPT`, `common.STATEMENT`), and Italy is dropped from the dataset. `capitals_sanity_checks.py` rebuilds `capitals.csv` from the countries Llama gets right with this template. It is a deviation from the post's zero-shot template; the write-up must state it.
- **Few-shot test** (`rome_fewshot_truth.py`): unchanged. Its four example lines already give the context, so no Italy prefix.
- **Edit training prompts:** the Italy prefix goes in front of each of the 5 prefixes. Held-out paraphrases and the "keep" prompts are unchanged (zero-shot).
- **Scope:** core claims only. No per-head knockout, top-N or control knockouts, free-text probe, Tokyo forced strength, `Find_weights.py` or truth-by-token map. Shared edit only, two edit layers.
- **Neuron sweep** (`patch_top_neurons.py`): Germany replaces Italy among the 20 single-token countries.

## Rules for checkpoint 1 (fixed before seeing the 70B data)

The Qwen choices, turned into rules that are applied to Llama's stage-1 results:

| Config key | Qwen value | Rule |
|---|---|---|
| `late_sites` | " is" L30, 31, 32 | Let P be the layer with the highest top-100 share flipped at " is" (`patch_top_neurons.py` sweep; Qwen P = 31). Use [P−1, P, P+1]. |
| `early_sites` | country L10, 11 | The country-token layer with the highest top-100 share, among layers before truth becomes readable at "." (PCA probe test accuracy ≥ 0.9 in `capitals_sanity_checks.py`; Qwen ≈ L13–16), plus its better neighbour. |
| `combined_sites` | early + country L12, 20, 26 + late | The early pair, the next three country-token local maxima of the sweep, and the late three. |
| `edit_layers` | [31, 32] (main 32) | [P, P+1], with P+1 as the main layer: the last late site, as for Qwen. Check with `clean_corrupted.py` that " is" patching has reached ~1 there. If P+1 is the last layer, use [P−1, P]. |
| `late_readout` | 33 | Main edit layer + 1. |
| `rome_readouts`, `early_late_readouts`, `truth_vs_output_layers`, knockout ranges | various | Depth-scaled Qwen defaults (`common.layer`). Change them only if stage 1 shows the relevant structure elsewhere (e.g. truth readable much later); log any change here. |

If the sweep had shown no clear " is" peak, or no early country-token peak, the run would have stopped for a decision rather than guessing.

## 2026-12-15: Checkpoint 1 (stage 1 on pod `v33nxbgb0d7o4s`)

Stage 1 outputs: `results/stage1/`. The early-layer sweep (layers 0–17) ran on the pod in `sweep_early/`, because the depth-scaled sweep (from L18) missed the layers before truth becomes readable.

**What stage 1 shows:**
- **Dataset:** 160/162 countries right (misses: Moldova " Ch", Ukraine " Kiev").
- **Truth direction:** the PCA probe at "." reaches 0.92 at L13 and 0.98 from L18. Truth is readable at about 16% of depth, against about 36–44% in Qwen.
- **Logit lens at " is":** the capital is top-1 for ≥ 50% of prompts from L51; final layer 100%.
- **Activation patching:** the country's last token carries ~0.88 of the logit difference up to L36. There is a single handover at L37 (" is" 0.64; attention at L37 alone 0.17), and " is" reaches 0.96 by L63. Qwen had two steps (L27, L31).
- **Single-site neuron sweep, top-100 share flipped:**
  - At " is": a clear peak at L64 (0.19; all neurons 0.19). Everything else is ≤ 0.05. Qwen's peak was 0.36 at L31.
  - At the country token: very weak. Best before L13 is L9 (0.019); overall maxima are L36 (0.075), L34 (0.066) and L27 (0.026). Qwen: L11 0.13.
  - The answer is far more distributed over sites in Llama 70B than in Qwen 3B.

**Rules applied** (unchanged from the table above):

| Key | Value |
|---|---|
| `late_sites` | " is" L63, 64, 65 (P = 64) |
| `early_sites` | country L8, 9 (peak L9 before readable L13; neighbour L8 0.003 > L10 0.002) |
| `combined_sites` | country L8, 9, 27, 34, 36 + " is" L63, 64, 65 |
| `edit_layers` | [64, 65], main L65 (" is" patch 0.96 there) |
| `late_readout` | 66 |

**Changed defaults:** the depth-scaled ranges assumed Qwen's relative depths. Truth is readable much earlier here, so:
- `ko_single_layers`: L4–39 instead of L22–57. It covers where truth becomes readable, through the handover; Qwen's 10–25 covered its check.
- `truth_vs_output_layers` [12, 18, 24, 30, 36, 66, 73] and `early_late_readouts` [13, 18, 24, 36, 66, 73, 79]: both regimes, before and after the handover.
- `rome_readouts` [18, 40, 64, 66, 79].
- The late-knockout range (`ko_range`, default L44–79) and the start-layer sweep (0–74, step 2) stay at their defaults.

**Note for the write-up:** with single-site effects this small, the combined patch may make Llama say Paris for far fewer countries than in Qwen (96%). Sections 3 and 5 depend on that. Sections 6–10 (the rank-one edit) don't.

## 2026-12-15: Stage 2 and two additions

Stage 2 ran 20:10–20:53 UTC: 10/10 scripts ok. Outputs in `results/stage2/`.

**Addition 1: all-neuron patch** (`alln/`: `truth_vs_output_alln.py`, `patch_early_late_alln.py`, both with TOP_N = 28672).
- **Why:** the top-100 patch barely moves Llama's output (8 sites: Paris top-1 21/159; five-site patch: 1/159). Sections 3 and 5 compare output change with truth change, which needs a patch that actually makes the model say Paris. All neurons at the same 8 sites give Paris top-1 115/159.
- Same sites, same scripts; only TOP_N changes. These are the "all neurons" ceilings that the post reports alongside every top-100 result.

**Addition 2: knockout control** (`ko_context/`: `attention_knockout.py` with `KO_KEY_SETS="all context"`).
- **Why:** with the country and " is" blocked from layer 0, Llama still judges "X is Paris." false (8% true), unlike Qwen, where everything became true. Separately, blocking only the country makes true statements false.
- The one-shot prefix puts a second country and capital (Italy, Rome) in context, which the reading tokens can still see. The control blocks every token before the capital except BOS.
- New key set in `truth_utils.knockout_masks`; selected with the `KO_KEY_SETS` environment variable.
