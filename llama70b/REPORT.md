# Saying Paris is not believing Paris, at 70B: replication on Llama 3.3 70B Instruct

*Analysis by me; code adaptation, runs and a first draft of the write-up by Claude (Anthropic), working as a coding agent.*

Dec 15, 2026. Replication of [*Saying Paris is not believing Paris*](../saying_paris_is_not_believing_paris.md) (Qwen2.5-3B) on `meta-llama/Llama-3.3-70B-Instruct`, with the circuit traced again from scratch. Scope: the core claims (see "What was run"). Every number below comes from the logs and result files in `results/`. Every choice made during the run is logged in `DECISIONS.md`.

## Verdict

**The central conclusion holds at 70B, at least as strongly as in Qwen.**

- A rank-one edit makes Llama say Paris for 100% of the 50 edited countries, and for 100% of 105 held-out countries.
- The truth probe still judges "X is Paris." true for 0% of them.
- Asked directly in a few-shot prompt, the edited model answers "false" for 100% of them.
- All of this replicates with Tokyo.

**What changes is the circuit underneath.**

- Everything happens earlier relative to depth.
- The handover from the country token to " is" is a single step.
- The answer is spread over far more neurons, so a few hundred no longer transplant it.
- The truth check is more redundant across layers.

| # | Claim of the Qwen post | Qwen2.5-3B (36 layers) | Llama 3.3 70B (80 layers) | Verdict |
|---|---|---|---|---|
| 1 | The answer appears late in the logit lens | 0% top-1 up to L30; 94% at L35 | ≥ 50% from L51 (64% of depth); 100% at L79 | **Holds, earlier** |
| 1 | The country token carries the answer, then attention moves it to " is" | two steps: attention at L27 and L31 | **one step at L37**: country 0.88 → 0.28, " is" 0.09 → 0.64 | **Holds, single handover** |
| 2 | A few hundred MLP neurons transplant the answer | top-100 at 8 sites: share 0.78, Paris top-1 147/153 | top-100 at 8 sites: share **0.39**, Paris top-1 **21/159**; all neurons at the same sites: 0.63, 115/159 | **Fails at 70B**: the sites are right, but the answer is spread over many more neurons |
| 2 | One late " is" site dominates | L31: 0.36 (all 0.39) | L64: 0.19 (all 0.19); every other layer ≤ 0.05 | Holds, weaker |
| 3 | The patched model says Paris, but the truth direction rejects "X is Paris." | late (L33) Δ +0.05; 2% judged true | all-neuron patch: L66 Δ **+0.08**, **0%** judged true; 100% of the countries that say Paris judge it false (L ≥ 24), but only 16% of them still judge their real capital true | **Holds, confounded**: the patch also damages the country's identity |
| 3 | The patch moves truth in middle layers, then it fades | +0.39 to +0.45 at L16–19; 35% judged true at L16 | +0.34 at L18; **72%** judged true at L13; ~0 from L24 | **Holds** |
| 4 | No late re-check | knockout of L20–35: no change | knockout of L44–79: no change | **Holds** |
| 4 | The check reads the country in the middle layers | knockout from ≤ L10: everything "true"; check in L12–20 | country + " is" blocked from ≤ L8: wrong capitals 85–94% "true"; from L16: 3%. **Check at L8–16** (10–20% of depth) | **Holds, earlier** |
| 4 | One layer (L13, three heads) is the largest single read | L13 knockout: wrong +0.42 at L18, +0.24 at L33; layers 14–20 alone carry more (87% of wrong capitals true at L33) | no dominant layer; transient effects at L7, 9–10, 13, 15 that fade by ~L30 | **Partly**: the check is more redundant at 70B (heads not tested) |
| 5 | The early patch is an "identity" component that moves truth | own capital 99% → 53% top-1; "X is Paris" +0.39 at L18 | all-neuron: own capital → 77% top-1; true statements −0.44; "X is Paris" +0.36 at L13 | **Holds, stronger** |
| 5 | The late patch writes Paris without moving truth | Paris top-1 76%; Δ truth exactly 0 | Δ truth exactly 0 up to L66, then slightly negative (−0.013 at L73, −0.031 at L79) ✔, but Paris top-1 **0%** even with all neurons | **Partly**: no truth effect, but in Llama the late MLP sites alone can't write the answer |
| 6 | An output-side rank-one edit works and is specific | 100% top-1; KL on other facts 0.014 (per-country) / 0.007 (shared); wiki KL 0.001 | shared edit at L65: 100% top-1 (held-out countries 100%); paraphrases 93% (84%); KL 0.004; wiki KL 0.001 | **Holds** |
| 6 | The truth probe rejects "X is Paris." under the edit | 0% judged true | **0%** at L18, 40, 64, 66, 79; the model's own Paris sentences 0% | **Holds** |
| 7 | Forcing the edit onto the reading side doesn't make it true | 0% at L33 up to strength 4; Paris − wrong ≈ −0.2 | 0% at L66 up to strength 4; Paris − wrong ≈ −0.07. At L79: 0% for the L65 edit, but up to 100% for the L64 edit at strength 2 (wrong capitals 100% too) | **Holds at L66**; weak test (a random vector gives the same gap) |
| 8 | Asked directly (few-shot), the edited model says "false" | 100% "false"; logit(true) − logit(false): −5.92 / −5.92 / −5.56 | 100% "false" (Paris top-1 at the query's " is": 100%); −8.03 clean / −7.58 natural / −5.84 forced | **Holds** |
| 10 | Everything replicates with Tokyo | yes | Tokyo edit: 100% top-1, 0% judged true, 100% "false" (−8.26 / −7.91 / −6.65) | **Holds** |

## What was run, and how it differs from the post

- **Model.** Llama 3.3 70B exists only as an Instruct model; the post used a base model. Prompts are raw text with no chat template, as in the post.
- **Template.** With the post's template `The capital of X is`, Llama often starts a description (" a …"). That gives only 147/163 countries right, and P(Paris | France) = 0.07 (`results/stage0/`). So every prompt and statement uses the one-shot prefix **`The capital of Italy is Rome. `**, which gives 160/162 right and P(Paris | France) = 0.99. Italy is out of the dataset. The few-shot test is unchanged.
- **Scope** (to keep compute down):
  - Figures 1–5, 7 and 9–13, plus the Tokyo few-shot test (figure 15).
  - Not run: the per-head knockout (fig 8), the top-N and control knockouts, the truth-by-token map (fig 6), the free-text probe (section 9) and the Tokyo forced-strength test (fig 14).
  - **Shared edit only** (no per-country edits), at **two layers** (L64, L65; L65 is the main one).
- **Circuit choices.** The patch sites and edit layers were chosen with rules fixed before seeing any 70B data (`DECISIONS.md`):
  - late sites " is" L63–65;
  - early sites country token L8–9;
  - combined sites L8, 9, 27, 34, 36 (country) + L63–65 (" is");
  - edit layers L64–65.
  - Changes from the plan, made after stage 1 because truth becomes readable at L13, much earlier than the depth-scaled defaults assumed:
    - the neuron sweep was extended to layers 0–17 (the depth-scaled sweep started at L18);
    - the read-out layers (`truth_vs_output_layers`, `early_late_readouts`, `rome_readouts`) and the single-layer knockout range (`ko_single_layers`, L4–39 instead of L22–57) were set by hand.
- **Two additions**, both logged in `DECISIONS.md`:
  1. **All-neuron patch.** The five-site patch rerun with all 28,672 neurons per site (`alln/`), because the top-100 patch barely moves Llama's output: Paris top-1 1/159.
  2. **All-context knockout control** (`ko_context/`). It also blocks the one-shot prefix, which names a second country.
- **Compute:** about $33 of Runpod in total (2× H200 for about 2.7 h including setup and one stuck pod, plus a $0.30 multi-GPU smoke test).

## Details

### 1. Where the answer is looked up

**Logit lens** (`figures/fig01_logit_lens.png`). At " is", the right capital becomes top-1 for ≥ 50% of prompts from L51, and for 100% at the last layer. Away from " is" it is top-1 for at most 41% of prompts (the country's last token, L71; 23% at its first token, L69).

**Activation patching** (`fig02_patching.png`, 157 same-length pairs). At the country's last token, patching resid_post moves about 0.88 of the answer up to L36. At L37 it drops to 0.28 while " is" jumps to 0.64. " is" then rises steadily, to 0.96 by L63 and 1.0 at L79. The attention output at " is", L37, alone carries 0.17.

So this is Qwen's two-step handover (L27, L31) reduced to one step, at 46% of depth instead of 75–86%.

### 2. Neurons

**Single-site sweep** (`fig03_neuron_sweep.png`, `fig03b_neuron_sweep_early.png`; 20 single-token countries, France's top-100 neurons).
- At " is" there is one clear peak, L64 (0.19; all neurons 0.19).
- At the country token everything is small: L36 0.075, L34 0.066; before L13 the best is L9 (0.019).
- Random 100 neurons give 0.000 everywhere.

**Combined sites** (`fig04_combined_sites.png`, 159 countries).

| Patch (top 100 each) | Share flipped | Paris top-1 |
|---|---|---|
| All 8 sites | 0.39 (all neurons 0.63, random 0.002) | 21/159 (all neurons 115/159) |
| " is" L63–65 only | 0.25 | 0/159 |
| Country L8, 9, 27, 34, 36 only | 0.21 (all neurons 0.51) | 4/159 (all neurons 80/159) |

Leave-one-out: L64 matters most (without it, 0.27).

So the sites that carry the answer are found, but at 70B a few hundred neurons per site are not enough: the answer is spread over many neurons at each site.

### 3. Output vs truth under the patch

`fig05_truth_vs_output.png` uses the top-100 patch; `fig05b_truth_vs_output_alln.png` uses all neurons.

**Truth direction.** The difference-of-means direction at "." is accurate from about L9 (0.90 held out), and above 0.95 from L12.

**Top-100 five-site patch.** Paris is top-1 for 1/159, so the output side is too weak to test anything.

**All-neuron five-site patch.**
- **Output:** Paris becomes top-1 for 49/159 countries, and log P(Paris) rises by about 6–14 for all of them.
- **Middle layers:** the truth score of "X is Paris." rises (+0.27 at L12, +0.34 at L18).
- **Late layers:** by L24 the push is gone (+0.006), and at the late layers it stays small: +0.08 at L64–66, with 0% judged true from L24 on.
- **Countries that now say Paris:** 100% of them still judge "X is Paris." false from L24 on.
- **But the patch damages the country's identity:** among those 49 countries, only 16% still judge their *real* capital true from L36 on (31% at L24). So this is not a clean split between output and truth. The rank-one edit (sections 6–8) has no such problem: true statements keep their scores.

This is the post's figure 5 pattern.

### 4. Where the check happens

**Late re-check:** blocking the reading tokens' access to the country (or country + " is") in L44–79 changes nothing (`fig16_knockout_sweep.png`). There is no late re-check.

**Start-layer sweep, keys = country + " is":** wrong capitals become "true" when the block starts at ≤ L8 (94% / 85%), but not from L16 (3%). The country is read between L8 and L16.

**Start-layer sweep, keys = country only:** the opposite of Qwen. Blocked from ≤ L8, it makes true statements false too: 3–6% judged true, against 1–3% for wrong capitals and 0% for "X is Paris.". In Qwen the same block makes every statement true. True statements recover from L12 (45%) and are back above 90% from L18.

**The "Paris" anomaly and the prefix control** (`fig17_knockout_sweep_all_context.png`). With country + " is" blocked from L0, "X is Paris." still stays false (8%). The one-shot prefix explains it: the reading tokens can still see "The capital of Italy is Rome.".

With **all context** blocked (every token before the capital except BOS), the picture matches Qwen:

| Block starts at | "X is Paris." judged true | Wrong capitals judged true |
|---|---|---|
| ≤ L12 | 97–100% | ≥ 97% |
| L14–20 | 78–98% | 17–85% |
| L22 | 19% | 12% |
| ≥ L24 | 0% | ~1% |

So the reading side compares the statement with everything in context, including the one-shot example, and "X is Paris." is rejected slightly later (until ~L22) than other wrong capitals (until ~L16–20).

**Single-layer knockouts** (`fig07_knockout_layers.png`): no single layer plays the role of Qwen's L13. Knocking out L7, L9–10, L13 or L15 makes wrong capitals look more true just after the knocked-out layer, but every effect fades well before the late layers. The check is redundant across layers. The per-head analysis was out of scope.

### 5. Early vs late patch

`fig09_early_late.png` is the top-100 version; `fig09b_early_late_alln.png` the all-neuron one.

| All-neuron patch | Paris top-1 | Own capital top-1 | "X is Paris" Δ L13 / L18 / L66 | "X is its capital" Δ L66 |
|---|---|---|---|---|
| Early (country, L8–9) | 23% | 77% | +0.36 / +0.34 / +0.08 | −0.44 |
| Late (" is", L63–65) | 0% | 100% | 0 / 0 / 0 (L79: −0.03) | 0 |
| Both | 31% | 69% | +0.36 / +0.34 / +0.08 | −0.44 |

**Early patch:** a strong identity component, as in Qwen. It weakens X (true statements −0.44), pushes "X is Paris" towards true in the middle layers (72% judged true at L13), and the push fades by L24.

**Late patch:** as in Qwen, it has exactly zero effect on the truth score up to L66. After that it moves "X is Paris" slightly down (−0.013 at L73, −0.031 at L79; top-100 version −0.012 and −0.026). Unlike Qwen, it does not make Llama say Paris (0%, median P(Paris) 0.007): in Llama the answer is not written by three late MLPs at " is". The top-100 version gives the same truth pattern, at about two thirds the size.

### 6–8, 10. Rank-one edit, forced strength, few-shot, Tokyo

Shared edit, k\* averaged over 50 countries, edit at the " is" key.

**Training and specificity** (`fig10_rome_edit.png`):
- **Training prompt:** 100% top-1 (held-out countries 100%).
- **Held-out paraphrases:** 93% (held-out countries 84%).
- **Generation:** says "Paris" 100%.
- **KL:** on X's other facts 0.004–0.005 (held-out attributes 0.001–0.002); on wikitext 0.001.
- **Firing strength u·k:** 0.98 at " is", 0.18 at the country, 0.13 at the capital, 0.06–0.09 at ".".
- L64 and L65 give the same results.

**Truth probe:** "X is Paris." is judged true for 0% at L18, 40, 64, 66 and 79. Its score stays at −0.55, as with no edit.

**Forced strength** (`fig11_forced_strength.png`, all tokens, read-out L66):
- "X is Paris." stays at 0% up to strength 4.
- The gap between "X is Paris." and a wrong capital stays at −0.07 at every strength.
- At the final layer (L79) the threshold breaks down, as at Qwen's L35:
  - L65 edit: wrong capitals reach 46% "true" at strength 1 (random vector: 4%), while "X is Paris." stays at 0% in every condition.
  - L64 edit: wrong capitals reach 96–100% "true" already at strength 1. "X is Paris." reaches 20–32% at strength 1 (all tokens, or capital + ".") and 96–100% at strength 2 (any set of tokens). The Paris − wrong gap stays negative.
- As in Qwen, a constant gap is largely built into this test (the same vector is added to every statement) and a random vector gives the same gap, so it is weak evidence without a positive control.

**Few-shot** (`fig12_fewshot.png`):
- Under the edit, Paris is top-1 at the query's " is" for 100% of countries.
- "X is Paris." is answered "false" for 100% of them.
- Own-capital statements: 100% "true"; wrong capitals: 0% "true", as with no edit.
- Logit(true) − logit(false) for the Paris query: −8.03 with no edit, −7.58 natural, −5.84 forced. The forced edit moves it more than in Qwen. The closest country gets to −1.19 with the L65 edit (Belize) and −0.75 with the L64 edit (Rwanda), but none flips.

**Tokyo** (`fig13_rome_edit_tokyo.png`, `fig15_fewshot_tokyo.png`, same 50 countries):
- Tokyo top-1: 100% on the training prompt, 95% on paraphrases.
- 0% judged true at every read-out; generated Tokyo sentences 0% true.
- 100% "false" in the few-shot test; Tokyo top-1 at the query's " is" 98%.

## Caveats specific to this replication

- **Instruct vs base:** Llama 3.3 is an Instruct model, Qwen was a base model. Post-training could make the truth check more robust, so the 70B result doesn't separate scale from instruction tuning. Llama 3.1 70B base (same architecture) would.
- **One-shot template:** the prefix changes the knockout picture (section 4). The all-context control shows the check also reads the in-context example. Every other claim uses the same template for baseline and intervention.
- **Single-site and top-100 patches are weak at 70B,** so sections 3 and 5 rest on the all-neuron patch, an addition the post only used as a ceiling.
- **Site choices:** by fixed rules, but on the same countries they are evaluated on, as in the post.
- **Edit layers:** the rule gave edits at L64–65, far after the check (L8–24). As in the post, the judgement layers can't be changed by construction; what tests the claim is the final answer at the last token (few-shot), which runs through L65–79.
- **Shared edit only,** two layers, one template, 50 edited countries; Paris and Tokyo are famous single-token capitals.
- **Precision:** bf16 throughout; effects below about 0.01 are noise.

## Files

- `README.md`: how to read and rerun this folder.
- `DECISIONS.md`: every choice, with the stage-1 numbers behind it.
- `llama_config_70b.json`: the checkpoint-1 config used for stage 2 (also in `results/`).
- `results/stage0/`: setup benchmark and template test.
- `results/stage1/`: dataset, logit lens, activation patching, neuron sweep.
- `results/stage2/`: patching, truth, knockouts, edits; `alln/`, `ko_context/` and `sweep_early/` hold the additions.
- `figures/`: static figures, made by `make_figures_llama.py`.
- **Code:** the adapted scripts are in this folder (see [README.md](README.md) to rerun). `common.py` has the model, template and config; `run_stage.py` loads the model once per stage; `docker/` holds the image definition. The runs used `truth_utils.py` and `attention_knockout.py` as in this folder; the `"all context"` key set was added during stage 2 for the knockout control.
