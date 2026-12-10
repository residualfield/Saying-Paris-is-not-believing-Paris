# Assumptions and caveats

Running list of the choices behind the capital experiments, and what each one could bias.
Update it when a script changes.

## Data: `fetch_capitals.py` → `capitals.csv`

- **Source.** Wikidata, queried at a single point in time (last fetch: 2026-12-07). Wikidata can change, so a re-run may not give the same list. Keep the CSV that a result was computed on.
- **What counts as a country.** Items that are an instance of *sovereign state* (Q3624078) and have no dissolution date (P576). Non-sovereign territories (Greenland, Puerto Rico…) are not included. 197 countries before filtering.
- **What counts as a capital.** Every P36 statement that is not deprecated and has no end date (P582). The script does not look at Wikidata's "preferred" rank, so a country with several current capitals shows up as having several.
- **Labels.** English, falling back to Wikidata's multilingual (`mul`) label. A few formal names are shortened by hand (`RENAMES`: "People's Republic of China" → "China", "Kingdom of Denmark" → "Denmark"…). Prompts use these labels as written; a different spelling (e.g. "Kiev" vs "Kyiv") could change the model's behaviour.
- **Excluded (34 countries by the data filters, 163 kept; then 9 more by the model check, 154 kept):**
  - more than one current capital on Wikidata (Bolivia, South Africa, Malaysia…);
  - no capital, or no English/`mul` label;
  - capital has the same name as the country (Singapore, Luxembourg, Djibouti…): too easy, degenerate items;
  - `MANUAL_EXCLUSIONS`: disputed, recently moved, or often confused with another city (Netherlands, Israel, Myanmar, Nigeria, Tanzania, Kazakhstan, Sudan, Kiribati…). **This list is my judgement call**, not a standard. Its reasons are in the script, and `--keep-excluded` turns it off.
  - `MODEL_MISSES` (9 countries, removed 2026-12-07): the model's top-1 guess wasn't the capital's first token (Algeria, Antigua and Barbuda, DR Congo, Micronesia, Maldives, Moldova, Morocco, São Tomé and Príncipe, Ukraine). **154 pairs kept after this.** This filters the dataset *on the model's own behaviour*, so later results describe capitals the model already knows. Some of these are spelling or tokenization near-misses, not real gaps: Ukraine → " Kiev", Maldives → " Male", Moldova → " Ch". Several others predicted a blank (`" ______"`, `" __"`), which suggests the template reads like a fill-in-the-blank exercise. `--keep-model-misses` turns this list off.
- **Kept but slightly ambiguous:** capitals that partly share the country's name (Kuwait City, Mexico City, Guatemala City, Panama City). Countries whose largest city is not the capital (Australia/Canberra, Turkey/Ankara, Canada/Ottawa) are kept on purpose: they test knowledge, not ambiguity.
- **Selection bias.** The kept set is "countries with an uncontroversial capital", which leans toward well-known, stable countries.

## Model (all scripts)

- `Qwen/Qwen2.5-3B` (base model), loaded in **bfloat16** with `from_pretrained_no_processing`. Weights are not folded or centred, so activations are the raw HF ones. bf16 adds a little numerical noise compared with float32; close top-1 ties could flip.
- TransformerLens prepends a BOS token (`<|endoftext|>`), which the HF model would not do by default. All positions and the "last token" include it.

## Sanity check: `capitals_sanity_checks.py`

- **Template:** `"The capital of {country} is {capital}."` One template only, so results might be specific to this wording.
- **True/false construction:** each country appears once. Every other country (after shuffling with `SEED = 0`) is true; the rest get the capital of another, randomly chosen country. False statements always name a real capital, so "is this a capital at all" can't separate the classes. The same city can appear in both a true and a false statement.
- **Balance:** 50/50 to within one statement.
- **Activations:** `resid_post` at the **last token, the final period "."**. This assumes the truth judgement is readable at the period, as in the `cities.csv` setup.
- **Analysis copied from `truth_pca.py`:** a 70/30 split stratified by label; PCA fitted on the training split only; a logistic probe on the **top 2 PCs**; test data centred with the training mean. With about 163 statements, the test set is about 49 items, so test accuracy moves by about 2 points per item.
- **Model-knowledge check:** for each country, the model's top-1 next token after `"The capital of {country} is"` is compared with the first token of `" {capital}"` (same scoring and caveats as the logit lens below: generic first tokens like `" Port"` count as right). Results go to `capitals_model_knowledge.csv` and appear on hover in the scatter plots. The probe is **not** yet restricted to known capitals: "true" statements still mix facts the model knows with facts it doesn't.
- The scatter plots fit PCA on **all** statements (train and test). They are for viewing only, not a held-out measure.

## Logit lens: `layer_finder.py`

- **Prompt:** `"The capital of {country} is"`. This is the sanity-check sentence cut before the answer. **Only true pairs** are used.
- **Logit lens:** `resid_post` → `ln_final` (the model's own final RMSNorm, re-applied at each layer) → `W_U`. This assumes intermediate residuals live in the same basis as the final layer. That is the standard logit-lens assumption, and it is known to be unreliable in early layers. A tuned lens would correct for this.
- **Metric:** the right answer must be the **top-1** token. Cases where the capital is ranked 2nd mid-network count as failures, so the metric doesn't show the capital gradually becoming likely.
- **Multi-token capitals are scored on their first token only.** About 30 capitals share a generic first token: `" Port"` (5 capitals), `" San"`, `" St"`, `" Man"`, `" Bel"`, `" As"`, and single letters `" B"`, `" T"`, `" D"`, `" L"`, `" M"`, `" N"`. A top-1 of `" Port"` counts as right even if the model doesn't know which Port. **This can inflate the curve**, especially in middle layers where common tokens dominate.
- **Leading space:** the answer token is the first token of `" {capital}"` (with a space), because it follows `is`. A model predicting the no-space form would count as wrong.
- **Heatmap rows are template slots, not raw positions:** BOS, "The", " capital", " of", the country's first token, the country's last token, " is". For a single-token country, the first-token and last-token rows are the same position. Middle tokens of countries with 3 or more tokens are not shown. Every prompt was checked to tokenize as prefix + country + " is"; any that didn't would be skipped and the count printed.
- **What the non-"is" rows mean:** at those positions the model is predicting a *different* next token, so the capital being top-1 there is a strong signal that it is already represented, but the capital *not* being top-1 there doesn't mean it is absent.

## Activation patching: `clean_corrupted.py`

- **Setup:** destination prompt `"The capital of {DEST} is"` and source prompt `"The capital of {SRC} is"`. One activation (one layer, one position, one component) is copied from the source run into the destination run, and the output at " is" is measured with the normalised logit difference (details below).
- **Pairing:** each destination gets one source, chosen at random (seed 0) from countries with the **same number of tokens**, so positions line up exactly. The capitals must have **different first tokens**, so the two outcomes are distinguishable. 151 pairs; 3 countries are alone in their token-length group and are dropped (Bosnia and Herzegovina, Saint Kitts and Nevis, Saint Vincent and the Grenadines). Each country is a destination once, but can be a source more than once. Pairs are saved to `clean_corrupted_pairs.csv`.
- **Positions swept:** the country's first token, its last token, and " is". BOS, "The", " capital" and " of" are skipped: they are identical in both prompts, and attention is causal, so patching them is a no-op. Middle tokens of 3- and 4-token countries are not patched on their own. For single-token countries, the "first" and "last" rows are the same position.
- **One vector at a time:** patching a single `resid_post` replaces everything stored at that position up to that layer, but later layers at *other* positions still see the destination's country. A source win means that vector alone is enough to override the prompt, not that it is the only place the fact lives.
- **Scoring:** same first-token rule as the logit lens. Any other top-1 token (e.g. a third city, or a near-miss spelling) counts in neither heatmap, so the two panels need not add up to 100%.
- **Baselines:** the unpatched destination and source runs should give their own capital. The script prints both rates; they should be near 100% because of the `MODEL_MISSES` filter. If they aren't, the mean logit differences used to normalise are diluted by pairs the model gets wrong.
- **Sanity expectation:** patching `resid_post` at " is" at the last layer must give a score of exactly 1, since that vector alone determines the output. Patching the country tokens at early layers should also give close to 1, because it is close to swapping the country word itself.

### Attention vs MLP split

All plots use the **normalised logit difference**; the top-1 % plots were removed (top-1 flips are still printed in the terminal for `resid_post`).

- **Metric:** LD = logit(source capital first token) − logit(destination capital first token). Score = (mean LD patched − mean LD of the destination run) / (mean LD of the source run − mean LD of the destination run). It is computed from means over pairs, not per pair, to avoid dividing by small per-pair gaps. 0 = no effect, 1 = output as if the prompt were the source prompt; it can go below 0 or above 1. Logits are cast to float32 first.
- **Residual stages (`clean_corrupted_resid_stages.html`):** the whole residual vector is patched at three points of each layer: `resid_pre` (before attention), `resid_mid` (after attention, before the MLP) and `resid_post` (after the MLP). The *MLP step* `post − mid` is how much that MLP adds to the transplanted state's power to switch the answer; the *attention step* `mid − pre` is the same for attention. Scale fixed at [−1, 1].
  - `resid_pre[L]` equals `resid_post[L−1]` exactly, so that row is the previous layer's "after MLP" row shifted by one. It is computed directly anyway; it costs one extra set of passes.
  - A step measures what the sub-layer adds **at that position only**, given the transplanted state there. It doesn't capture what the sub-layer writes elsewhere.
  - At the country tokens the curves should start near 1 (early on, swapping the residual ≈ swapping the word) and fall once the information has been copied to later positions. At " is" they should rise once it arrives.
- **Single components (`clean_corrupted_attn_mlp.html`):** only one `hook_attn_out` or `hook_mlp_out` (one sub-layer's output at one position) is patched; everything else, including earlier layers' contributions at that position, stays from the destination. Colour scale is symmetric and **fitted to the largest value**, so read the colour bar.
- **Patching ≠ "where it is written":** a high score means swapping that activation is *enough* to move the answer, not that it writes the capital directly; it may write an intermediate feature that later layers turn into the capital.
- **Direct logit attribution (`clean_corrupted_dla.html`):** on the **clean destination run**, each layer's `attn_out` and `mlp_out` at " is" is passed through the final RMSNorm **with the scale frozen from the clean run** (standard DLA linearisation), times the norm weight, and projected on `W_U[own capital] − W_U[paired source capital]`. The embedding term is reported separately. The sum of all terms should equal the clean run's logit difference; the script prints both as a check.
  - The direction depends on which source country the pair has; using a difference cancels "some city name" directions shared by all capitals. Averaged over 151 pairs.
  - DLA only sees direct effects on the logits at " is". An MLP at the country token (which can only act through later attention) always gets 0 here, and is visible only in the patching plots.

## Head ablation for one fact: `Find_subspace.py`

- **One prompt only** (default `"The capital of France is"` → `" Paris"`; `COUNTRY`, `CAPITAL` and `ABLATE_LAYERS` are parameters). Results are for this fact, not for capitals in general, and there is no noise estimate.
- **Layers 30–32** were chosen from the patching/DLA results at " is". Heads in earlier layers that feed them (e.g. heads moving country information to " is", or acting at the country token) are not tested.
- **Ablation:** one query head at a time, at **all positions**, by replacing its `hook_z` (output before `W_O`):
  - `mean` (default): its mean, position by position, over the other countries' prompts with the same token length (same template, so the positions line up). This removes country-specific information but keeps the head's typical output.
  - `zero`: set to 0; off-distribution, can overstate effects.
  - Qwen2.5-3B uses grouped-query attention (16 query heads, 2 key/value heads). Ablating `z` of one query head leaves the shared key/value projections untouched, which is the right granularity for "one head".
- **Single-head ablations underestimate redundancy:** if two heads do the same job, ablating either one alone shows little effect.
- **Measures (all at " is"):**
  1. ΔP(capital) and Δlogit(capital) at the output, ablated − clean.
  2. Logit lens: Δ log P(capital) at each later layer's `resid_post`, ablated − clean ("how far the capital has built up in the residual stream compared with the clean run"). Same logit-lens caveats as above.
  3. "MLP trigger": Δ of each later MLP's **direct** contribution to the capital logit, using the **centred** unembedding direction `W_U[capital] − mean(W_U)` and the **clean run's** final-norm scale, so that only the MLP output's change is measured, not a change in normalisation. This is direct effect only: an MLP that helps the capital via later layers is not counted.
- **Interpreting a hit:** "ablating head H lowers MLP M's Paris output" means H's output is needed for M to write Paris. It doesn't yet locate the weights inside M that store Paris; that needs a look at M's neurons (e.g. which `W_out` rows align with `W_U[Paris]` and which neurons' activations drop).

## MLP patching vs France: `Find_weigts.py`

**Extended (2026-12-07) from France/Germany to 10 countries patched into the France run:** Belgium, Japan, Italy, Spain, Portugal, Argentina, Sweden, Bulgaria, Canada, Egypt. The France/Germany notes below still apply to each pair.
- **Extended again (2026-12-07) to 20 countries** for regional diversity: Kenya, Tunisia (Africa); Peru, Chile (South America); China, Thailand, Pakistan, Philippines, Iran, Iraq (Asia). Each new country and capital is a single token. Few African / South American countries meet that rule (most capitals there are multi-token, e.g. Accra, Bogotá, Caracas), so **the set is still Asia- and Europe-heavy**: 3 African countries (with Egypt) and 4 South American (with Argentina).
  - **Chile is in the set although `capitals.csv` excludes it** (Santiago vs Valparaíso, where the legislature sits). Check its corrupted baseline.
  - The single-token rule itself selects well-known countries with common capital names, which may be the facts the model stores most robustly.
- **TOP_K: raised to 50, back to 20, now 50 again (2026-12-07):** the 50 neurons with the largest |mean attribution| get real single-neuron patches; the attribution estimate still covers all 11,008 neurons.
- Metric per pair: logit(" Paris") − logit(first token of X's capital). Buenos Aires is scored on `" Buenos"`. All 10 countries are a single token like " France", so positions line up.
- **Egypt is in this set although `capitals.csv` excludes it** (Cairo vs the New Administrative Capital). Check its corrupted baseline in the printout.
- **Normalisation:** every effect and attribution is divided by that pair's gap (LD clean − LD corrupted) before averaging, so 1 = the patch removes the whole Paris-vs-X preference. This weights pairs equally whatever their raw logit gap.
- **Aggregation:** top neurons are ranked by |mean normalised attribution| over pairs. A neuron important for only one or two countries can be missed; the per-country heatmap and the "same sign" count show how consistent each top neuron is.
- **`W_out·(Paris−others)`** now uses `W_U[Paris] − mean over pairs of W_U[X's capital]`.
- The contrast set is mostly European / well-known countries; neurons that encode features Paris shares with them (e.g. "European capital") partly cancel and may look less important than they are.

### All ordered pairs (same script, section 3)

- **Pairs:** every ordered pair (clean i, corrupted j) among the 21 countries (France + the 20 others): 420 pairs, all at layer 31 / " is" (`ATTR_TARGETS[0]`). Attribution only; the layer × token sweep is not run for these pairs.
- **Metric per pair:** LD_ij = logit(capital_i) − logit(capital_j), normalised by gap_ij = LD_ij on run i − LD_ij on run j. The gaps come from one run of all 21 prompts. Pairs with gap ≤ 0 are counted and reported.
- **Batched gradients:** for each clean country, its 20 partners are the rows of one batch, each row with its own LD; the backward pass is on the sum. Rows don't interact, so each row's gradient equals a separate backward pass (checked on a toy example).
- **Scores:**
  - Per country = **signed** mean over its 20 partners with it as the clean prompt, ranked by |mean| (France's is the same computation as section 2, so its top set should match).
  - **Group = mean of |attribution| over all 420 pairs** (since 2026-12-07): "is this neuron relevant to telling pairs apart", whatever the sign. A neuron that helps some pairs and hurts others now counts as relevant instead of cancelling. The real-patch check for the group's top neurons is reported the same way (mean |real effect|).
  - **The two scores differ:** per-country sets use the signed mean, the group set uses mean |·|. Part of any France-vs-group difference can come from that, not from different neurons. A neuron with large but sign-varying effects ranks high in the group and low for a country.
- **Top K = 50** for this comparison (and for the France analysis above, which uses the same `TOP_K`).
- **Comparisons:** overlap of top-20 sets (France vs group, each country vs France and vs group, and all country pairs), plus real single-neuron patches for the group's top 20 over all 420 pairs. Overlap counts depend on the cut-off K (`TOP_K`, currently 100): two countries can share neurons just below the cut-off and still show 0 overlap.
- **Selection:** every country is one I picked (single-token, mostly well-known), so "the same neurons for all pairs" means the same for *this* set, not for all countries.

### Cumulative share plot (`find_weights_cumulative.html`)

- **"% of attribution" uses absolute values:** share = sum of |attribution| over the top-k neurons / sum of |attribution| over all 11,008 neurons. Signed sums can cancel and give shares above 100% or curves that go down, so they aren't used. A neuron with a large effect in the "wrong" direction therefore counts as captured.
- **France:** ranking by France's own |signed mean over its 20 partners| (the per-country score); the share is of that same score's total. It is one curve from one averaged vector, not per pair.
- **Group:** one ranking for everyone, the group's top 200 by mean |attribution| over all 420 pairs, **not** each pair's own top neurons. For each pair, the share of *its* total |attribution| captured by those neurons; the plot shows the mean, the median and the 25–75% range over pairs. Because the ranking isn't tailored to each pair, the group curve is expected to rise more slowly than a single pair's own best curve.
- **Not comparable one-to-one:** France's curve is a share of an *averaged* vector (averaging first cancels pair-specific noise, which concentrates the mass), while the group curve averages *per-pair* shares. A steeper France curve partly reflects that difference in method.
- Attribution is the first-order estimate (bf16 gradients), so tiny values in the long tail are noisy, and the tail's total, the denominator, includes that noise.

### Original France/Germany notes

- **One clean/corrupted pair:** "The capital of France is" (clean) vs "The capital of Germany is" (corrupted). Metric: LD = logit(" Paris") − logit(" Berlin") at " is". Both prompts are 6 tokens with BOS and both answers are single tokens; the script asserts both.
- **Patch:** Germany's `mlp_out` (one layer, one token) replaces France's in the France run. Attention outputs and the residual stream going *into* that MLP stay from France, so this measures that MLP's own contribution at that token. This is equivalent to patching the MLP's neuron activations (`hook_post`), since the output is a fixed linear map of them.
- **Direction:** corrupted → clean ("noising"). A big drop in LD means that MLP output is *necessary* for Paris over Berlin. The reverse direction (France MLP into the Germany run) would test whether it is *sufficient*.
- **Downstream effects included:** the patched MLP output also changes what later layers compute, so a cell's effect is direct + indirect.
- **Rows that can't change:** BOS / "The" / " capital" / " of" are identical in both prompts, so patching them does nothing; they are shown for completeness.
- **One pair only:** Germany is one particular contrast. An MLP that encodes "European capital" features shared by Paris and Berlin won't show up here.
- **Normalised value (hover only):** (LD patched − LD corrupted) / (LD clean − LD corrupted); 1 = still Paris, 0 = as if Germany.

### Attribution patching on neurons (same script)

- **Targets:** MLP neuron activations (`hook_post`, 11,008 per layer) at **layer 31 / " is" only** (`ATTR_TARGETS`). Other (layer, token) cells aren't estimated.
  - **Layer 8 / country token was set aside (2026-12-07)** as less relevant for now. Choosing layer 31 assumes the capital is mostly written at " is" in late layers. Any lookup happening earlier at the country token (where layer 8 sat) is therefore not searched for neurons. Add `(8, "country")` back to `ATTR_TARGETS` to include it.
- **Estimate:** attr[n] = (a_Germany[n] − a_France[n]) × ∂LD/∂a[n], with the gradient taken on the **clean (France) run**. This is a first-order Taylor expansion around the clean run, so it is exact only for small changes. Large activation changes, and nonlinearities downstream (later MLPs, attention softmax, the final norm), make it less accurate.
- **Neurons are estimated independently:** the estimates add up to approximate patching them together, but interactions between neurons are ignored.
- **Gradients are computed in bf16** (the model is loaded in bf16 to fit in memory), so small attributions are noisy. Model weights are frozen (`requires_grad=False`) and gradients flow only through activations, from a leaf placed at `hook_embed`.
- **Built-in checks:** (a) the sum of all neurons' attributions should be close to the real whole-MLP patch at that cell from the sweep; (b) the top-K neurons by |attribution| are also patched for real, one at a time, and printed and plotted next to the estimate. Trust the ranking only where (b) agrees.
- **`W_out·(Paris−Berlin)`:** each top neuron's output weights projected on `W_U[Paris] − W_U[Berlin]`, i.e. how much one unit of activation writes "Paris over Berlin" *directly*. It ignores the final norm's scale and any indirect path through later layers. For a layer-8 neuron at the country token this number is expected to be small or meaningless: its effect can only pass through later layers.
- **Sign convention:** negative attribution = patching that neuron to its Germany value lowers LD, i.e. the neuron (in the France run) supports Paris over Berlin.

## Sufficiency patch: `patch_top_neurons.py`

- **Direction is the reverse of the attribution.** Find_weigts.py ranks neurons by patching X *into* France (with the gradient on the France run). Here France's values are patched *into* each X run. A neuron that matters when it's removed from France doesn't have to be enough to install Paris in another run, so the top-100 set isn't guaranteed to be the best set for this direction. The random-k and all-neurons controls are there to show how much of the effect is specific to these neurons.
- **The ranking is in-sample.** It's computed on the same 20 countries the patch is tested on (the France row of Find_weigts.py section 3, recomputed here, and it matches to float precision on a toy model). A held-out set of countries would be a cleaner test.
- **Only one layer, one token.** Only the neurons at layer 31, " is", are overwritten. Layers 32–35 still see X everywhere else, including through attention to the country token. Patching all 11,008 neurons is the most a patch at this one place can do, so "share flipped" should be read against that ceiling, not against 1.
- **Layer sweep (layers 8–34, tokens " is" and country).** Each (layer, token) gets its own ranking (France vs the same 20 countries) and is patched on its own, so the top-N sets at different places are unrelated. The two tokens are swept separately, never together. The country-token patch works only because every country here is one token, like France, so the country sits at the same position in every prompt.
- **What the two tokens can show.** A patch at the country token has to be read by attention in later layers before it reaches " is". Patching it late (after the heads that move the country to " is" have run) can't work, whatever those neurons store. A patch at " is" is read directly, but early on the country information may not have reached " is" yet. So each curve is also limited by information flow, not only by where the fact is stored.
- **"Best layer" = highest mean share flipped** over the 20 countries. With 20 countries and a single template, layers whose scores are close shouldn't be ranked against each other.
- **Metrics.** LD = logit(X's capital, first token) − logit(" Paris"), which is positive on X's own run and should go down. Share flipped = (LD X run − LD patched) / (LD X run − LD on the France run); it can go above 1 or below 0. P(Paris) is the softmax over the whole vocabulary at the last token. The random-k control averages LD over draws, and P(Paris) in log space (geometric mean).

## Combined patch: `patch_combined.py`

- **Sites:** layer 11 and layer 26 at the country token, and layer 31 at " is". All are patched in the same forward pass, with the top 100 neurons each. They were chosen from the layer sweep in `patch_top_neurons.py`, using the same 20 countries, so the choice is in-sample.
- **Rankings are independent.** Each site is ranked on its own, with the other sites unpatched, exactly as in the sweep. When the sites are patched together, a later site's best neurons could change, because the earlier patches change what flows into it. Here the patched neurons are overwritten with France's values anyway, but the *unpatched* neurons at later sites do react to the earlier patches.
- **Every subset is run** (each single site, each pair, all three). This shows whether the sites add up or carry the same information twice. The random-100 and all-neurons controls use the same subset of sites.
- **Same metrics as `patch_top_neurons.py`.** The share flipped is measured against the France run, so it can go above 1.

## Combined patch on every country: `patch_combined_all.py`

- **Sites (current setting):** layers 10, 11, 12, 20 and 26 at the country token, and 30, 31 and 32 at " is", top 100 neurons each, all patched in the same run. With 8 sites, running every subset (255) is too much, so the script runs each site alone, each token's sites together, all 8, and all 8 minus one. A site whose removal barely changes the full patch is redundant with the others, not necessarily useless on its own. Neighbouring layers (10/11/12, 30/31/32) are likely to overlap.
- **Targets:** every country in `capitals.csv` except France. A country is dropped if its capital's first token is " Paris", or if " is" doesn't tokenize as the last token.
- **Country site = the country's last token.** France is one token, so its single country-token activation is written onto X's last country token ("States" in "United States"). For a multi-token country, the country information may sit partly on earlier tokens, which aren't patched. The terminal prints the mean share flipped by number of country tokens, so this can be checked.
- **Success is measured on the first token of the capital,** as in `layer_finder.py`. Capitals with a generic first token (" Port", " San", " Saint"...) are scored on that token. A capital that shares its first token with another capital is still scored, but only against Paris, so this matters less here than in the logit lens.
- **Prompts are batched by length.** Rows of different lengths are never padded together; each length group is its own batch. The country site position is length − 2 and " is" is length − 1 in every group.
- **The sites were picked on the 20 one-token countries,** so the other ~130 countries weren't used to choose them. The ranking itself uses every target country unless `HOLDOUT_FRACTION > 0`. With a held-out part, the results on countries the ranking never saw are printed separately.
- **Ranking with mixed lengths.** The gradient is always taken on the France run. Each target's activation is read at its own site position, so the formula is the same as in `patch_combined.py`; it matches it exactly on equal-length toy prompts.

## Truth geometry with the patch: `truth_geometry_patched.py`

- **Statements:** "The capital of X is Y." for every country in `capitals.csv`.
  - True and false: once each per country, so the groups are exactly balanced. A false capital is another country's capital, never Paris.
  - "The capital of X is Paris.": a third group, for every country except France. It is **projected** on the baseline PCs but not used to fit them, so the true/false geometry is the same with or without it.
- **Representation:** resid_post at the last token ("."), as in `truth_pca.py`. Layers: the one right after each patched layer (11, 12, 31, 32, 33) plus 10, 16 and 19.
- **Patch:** France's top 100 neurons at layers 10 and 11 (country's last token) and 30, 31 and 32 (" is"). The neurons are ranked on the prompt "The capital of X is", as in `patch_combined_all.py`. In the statement the patch goes to the same tokens (the script asserts that each statement starts with the prompt's tokens). The tokens after " is" are not patched; they react through attention.
- **When the patch can show up at ".".** A patch in layer L's MLP at an earlier token reaches "." only through attention in layer L+1 or later. So:
  - layer 10 is identical in both runs (a control: its shift should print as 0);
  - layers 12–30 see only the country-token patches;
  - layer 31 sees the layer-30 " is" patch, 32 the 31 patch, and 33 all of them.
- **Two views per layer:** the baseline, and the patched run projected on the *same* baseline PCs and mean, so a shift is visible. The patched run's own PCA was dropped.
- **Probe table.** A logistic probe on the top 2 baseline PCs, fitted on the true/false statements of 70% of the countries (split by country) and applied to the other 30%, unpatched and patched. "'X is Paris' called true" is the share of those countries' Paris statements the probe puts on the true side. If the patch installs France, that share should rise.
- **"True" and "false" keep their real-world meaning** (relative to X's real capital), not what the patched model might now believe.
- **Confidence plot.** P(first token of the true capital) and P(" Paris") as the next token after " is", one dot per country, before vs after the patch. It is read from the true statements' runs: the prediction at " is" doesn't depend on the tokens after it. France is included, and its patch is a no-op, so it sits on the diagonal.

## Judgement vs output: `truth_vs_output.py`

- **Same data, patch and layers as `truth_geometry_patched.py`.** The shared code is in `truth_utils.py`, and both scripts import it.
- **Truth score = projection on a truth direction.**
  - **Default (`PROBE = "mean_diff"`):** the difference of the true and false class means, the mass-mean probe from Marks & Tegmark's "The Geometry of Truth". Only two means are estimated, so with about 250 statements it can't overfit the way a fitted classifier can.
  - **Its weakness:** it ignores the covariance. If true and false also differ along a high-variance direction that has nothing to do with truth, that direction leaks into w. In a synthetic test with strong unrelated directions, it failed where the LDA worked. The paper uses this plain direction for interventions and adds the covariance correction (which is LDA-like) for classification. The table's accuracy column shows whether the plain direction separates the classes on held-out countries.
  - **Option (`PROBE = "lda"`):** a shrunk LDA on the top 50 PCs (10% shrinkage), kept for comparison. On synthetic data it recovers a 10-sd signal with 93% test accuracy.
  - **Scaling, both options:** scores are rescaled so the true mean is +0.5 and the false mean is −0.5 on the training statements, and 0 is the boundary.
- **Cross-fitted by country (5 folds).** Each country's scores (baseline and patched) come from a direction fitted without that country, so the deltas aren't inflated by fitting.
- **The patched run is scored with the baseline direction.** The question is how the patch moves statements along the *baseline* truth direction. If the patch moves the representation off that direction, this won't see it.
- **The deltas are paired by statement:**
  - for "X is ⟨its capital⟩": Δ truth vs Δ log P(own capital's first token);
  - for "X is Paris": Δ truth vs Δ log P(Paris).

  P is the next token after "The capital of X is". Log-probability is used because probabilities saturate near 0 and 1.
- **Judgement and output are read at different tokens.** The output is the prediction at " is", before the capital is seen. The truth score is read at ".", after the model has read the capital. So "sees it's wrong but would say it" compares what the model predicts with how it judges the completed statement.
- **Crisp counts in the table:**
  - of the countries whose top-1 is no longer their own capital after the patch, the share whose true statement is still on the true side;
  - of the countries that now say Paris, the share whose "X is Paris" is still on the false side.

  Both are computed per layer, and both are small-sample when few countries flip.
- **Possible confound:** if the truth direction partly encodes "does this capital match my prediction", the truth and output deltas will correlate almost by construction. The interesting cases are the points that *don't* follow the diagonal.
- **France is left out** of the per-country plot: its patch is a no-op and it has no "X is Paris" statement.

## Truth by layer and token: `truth_by_token.py`

- **Same statements and patch** as `truth_geometry_patched.py`. Statements whose last token isn't a separate "." are dropped; that's only "Washington, D.C.." (its ".." is one token).
- **No slots before the capital.** Up to " is", a true and a false statement about the same country are the same text, so their activations are identical. Every country is in both classes, so the class means there are equal and no truth direction exists. Truth can only be read from the capital's first token onwards.
- **Slots:** the capital's first token, its last token, and the final ".". For one-token capitals (42 of 154) the first and last tokens are the same token, so that row averages two different situations.
- **Two directions**, each fitted per (layer, slot), cross-fitted by country (5 folds), on baseline true/false statements only:
  - `mean_diff`: the difference of class means;
  - `pca2`: the difference of means projected onto the top-2 PCA plane of the training statements. This is the direction of the PCA scatter plots, but with a fixed sign.
- **Masked Δ cells:** where the baseline accuracy is below `ACC_MIN` (0.7), the direction doesn't separate true from false. The false↔true gap used for rescaling is then ~0, so Δ is noise and can blow up (e.g. +11 at pca2, capital first token, L32). Those Δ cells are left blank. The 0.7 threshold is arbitrary; at the "." and capital-last slots, accuracy jumps from chance to >0.95 within a few layers, so the exact value barely matters there.
- **Δ truth is a mean over countries,** France excluded for the "X is its capital" row (its patch is a no-op). A mean can hide two groups moving in opposite directions; `truth_vs_output.py` shows the per-country spread at a few layers.
- **Patches can only affect a slot from the next layer on,** at any slot after the patched token. At layers 0–10, Δ is exactly 0 by construction (the first patch is in layer 10's MLP, which writes into resid_post 10 only at the country token, before any capital slot).
- **Memory:** resid_post for all 36 layers × 3 slots × ~460 statements is stored in float16 on CPU, about 200 MB per run.

## Re-check test by attention knockout: `attention_knockout.py`

- **Hypothesis tested:** after the France patch, late layers still judge "X is Paris." false because they read the country again through attention. If so, cutting those reads should let it slide to the true side.
- **Knockout (Geva et al. 2023):** the pre-softmax attention score is set to −inf in every head of the knockout layers, so the remaining weights renormalise. The alternative, zeroing the pattern *without* renormalising, would also shrink the total attention output.
  - Queries: every capital token and ".".
  - Keys: the country's tokens (all of them, not only the last one). Variant "country + is" also blocks " is".
- **Why the " is" variant:** " is" attended to the country in all earlier layers, so it carries the country too, and the patch overwrites only 100 neurons × 3 layers there. Blocking it also removes the patch's own write at " is", so that variant is not specific to the country. The tokens "The capital of" are never blocked; they carry no country information (they come before it).
- **The output is not touched:** all queries come after " is", so the next-token prediction at " is" (Paris after the patch) is identical with and without knockout. Only the judgement of the written statement can change.
- **Knockout only is the key control:** blocking the country should make *every* statement less grounded. If true statements fall to about 0 and "X is Paris" rises to about 0 under knockout alone, that's "unknown", not "true". The evidence for the hypothesis is:
  - patched + knockout clearly above knockout only, for "X is Paris";
  - ideally past 0 (judged true), while true statements stay positive.
- **The truth direction is fitted on the baseline run** (no patch, no knockout), cross-fitted by country. Scores under knockout are off-distribution, so a large shift can partly be "the direction no longer applies" rather than "the model changed its mind". The capital-token row and the true/false groups show whether the direction still separates under knockout.
- **Knockout window:** `KO_LAYERS` = 20–35 by default, i.e. after the mid-layer rise (L16–19) where the patched country-token signal reaches ".". The sweep starts the knockout at every even layer and reads out at `READOUT_LAYER` (33). An early start also cuts the reads that carry the patch's own France-ified country signal.
- **Kept statements:** the same as `truth_by_token.py` (Washington, D.C. is dropped). An assert checks that tokens [len("The capital of") + BOS, prompt length − 1) decode exactly to " {country}".
- **Implementation check** (toy model):
  - blocked weights are exactly 0 and rows still sum to 1;
  - layers before the knockout window are unchanged;
  - a batched run matches single-statement runs (padding is fine).

### Single-layer knockout: `attention_knockout_layers.py`

- **Same knockout,** in one layer at a time (10–25), for both key sets, with and without the patch. Δ is against the same run without knockout, read at "." at every layer.
- **Read-out layers before the knocked-out one are exactly 0.** Layer l's attention already writes into resid_post l, so the read-out at layer l itself can change.
- **The patch-specific panel** is Δ(patched) − Δ(no patch) for "X is Paris". It separates "blocking this layer frees the patch" from "blocking this layer makes every statement look unknown".
- **A single layer can understate the effect:** if several layers read the country redundantly, blocking one of them is compensated by the others. A small single-layer effect does not mean the layer is unused; the range knockout in `attention_knockout.py` covers that case.

### Per-head knockout: `attention_knockout_heads.py`

- **Layers:** 10, 13 and 15–20, where the single-layer knockout mattered.
- **What is knocked out:** one query head at a time, plus the whole layer as an "all" column. Same queries, keys and Δ as the single-layer script.
- **Grouped-query attention:** Qwen2.5-3B has 16 query heads sharing 2 key/value heads. The knockout masks one query head's scores, so the other query heads reading the same keys/values are untouched. "Head" here always means query head.
- **Sum of heads vs whole layer:** heads in a layer don't add up exactly (the residual stream feeds nonlinear later layers). The script prints both. A whole-layer effect much larger than the sum of single heads means the heads are redundant (backups).
- **The metrics are means over countries,** like the other knockout scripts.
- **Results are saved** to `attention_knockout_heads.pt` (Δ per key set, patch, layer, head, read-out layer, group), so the figure can be redrawn without the model.

### Fewer neurons + head knockout: `attention_knockout_topn.py`

- **Patch sizes:** top 10, 20, 50 or 100 neurons per site, from the same ranking (the top 20 are the first 20 of the top 100). The ranking is by contribution to the *output* logit difference, not by truth. Fewer neurons may touch the truth directions less, but nothing guarantees it: the effect is measured, not assumed.
- **Head sets:** the heads found in `attention_knockout_heads.py`, alone and combined; different heads per layer are supported (`{layer: [heads]}`). Keys: "country + is".
- **Patch effect** = score(patch + knockout) − score(knockout only), for "X is Paris". This measures how much the patch moves the statement towards true once those heads are gone. It is compared with the "none" column, the plain patch effect.
- **The output side** (Paris top-1, median P(Paris) at " is") is computed once per patch size on one prompt per country. The knockout doesn't change it, because it only blocks queries after " is".
- **The heads were selected** on the 100-neuron patch. With a smaller patch, other heads might matter.
- **The "4 heads + L14–20" knockout removes the check for every statement,** not only for Paris. Checked separately, without the patch, at "." layer 33: wrong-capital statements go from −0.50 to +0.53 (98% judged true), the same as true statements. So under this knockout, "X is Paris" being judged true doesn't show that the model believes the patch. Only the patch effect (patch + KO − KO only) is specific to the patch. The figure shows only the "X is Paris" and true groups.

## Early vs late patch: `patch_early_late.py`

- **Conditions:** "early" = country token, layers 10–11; "late" = " is", layers 30–32; "both" = all five sites (the patch of the truth and knockout scripts). The same top-100 neurons per site, from one ranking.
- **Output metrics are per country,** computed at " is" on one prompt per country, France excluded:
  - the share of countries with Paris top-1;
  - median P(Paris) and median P(own capital), first tokens only.
- **Unequal timing:** the late patch can reach "." only from layer 31 on (the " is" site at layer 30 is read by attention at layer 31). It can't move the truth there earlier, by construction. Compare the two patches at read-outs ≥ 31.
- **Additivity:** Δ(early) + Δ(late) is drawn next to Δ(both).
  - The sum is above Δ(both): the two parts are partly redundant.
  - The sum is below Δ(both): they reinforce each other (the early patch can change what the late MLPs compute, and the reverse is impossible).
- **The truth is about the written statement:** the late patch changes what the model *predicts* after " is", but the statement already contains the capital. A late Δ truth shows whether the prediction feeds into the judgement of the text.

## Late rank-one weight edit: `rome_late_edit.py`

- **Why a weight edit, not a patch:** the late patch changed activations at " is" in a single run, so the capital tokens and "." never went through it. A weight edit runs at every position of every input.
- **The edit** is ROME's rank-one form, W_out' = W_out + u λᵀ, at one MLP (layer 30, 31 or 32, where the answer reaches " is"):
  - u = C⁻¹k\* / (k\*·C⁻¹k\*);
  - k\* = the hidden activation at " is", averaged over 5 context prefixes × 2 templates;
  - C = E[k kᵀ] over 500k tokens of wikitext-103, with a ridge of 1e-3 × the mean diagonal.
  - It's applied with hooks in float32, which is the same as editing W_out; the bf16 weights would round a small update.
- **Departure from ROME:** ROME optimises v\* at the key position, then derives the weight update. Here λ is trained already in rank-one form, with the edit active at every position. So the KL preservation term sees what the final edit really does on those prompts.
- **Loss:**
  - −log P(Paris) on the rewrite prompts;
  - KL to the original model at the last token of three attribute prompts ("X is a", official language, continent);
  - weight decay (|λ|/|v|)²;
  - a clamp |λ| ≤ 4|v|, where v = the original MLP output at the key (ROME's defaults for the clamp and the decay weight);
  - training stops early once the NLL < 0.05.
  - **The truth score is never in the loss.**
- **Firing strength u·k:** the edit adds (u·k) λ at every token, with u·k\* = 1. A weak firing at "." means the truth read-out didn't go through the edit. That's a property of the model's representations, not of the setup.
- **Still by construction:** an edit at layer L can't change anything below L, so truth at layers 10–20 can't move. Only read-outs ≥ L test the claim "it says Paris but judges it false".
- **Held out (evaluation only):**
  - paraphrases and prefixes;
  - two attributes (currency, demonym);
  - other countries' capital prompts (per-country edits);
  - wikitext validation text;
  - for the shared edit, every country not used in training.
- **Countries:** 50 random countries whose capital the model gets right (`capitals_model_knowledge.csv`), France excluded. The truth directions are the baseline ones (cross-fitted by country, as before).
- **Generated sentences** are scored only if they end in a separate "." token. "Paris, France." is a different statement from the template, but it is still scored.

- **Choice of edit layer (from the results):** L32 is the main edit, L31 the robustness check.
  - L30's per-country edit isn't specific: 85% of *other* countries also say Paris, so its key is mostly "about to name a capital".
  - L32 is the most specific: 96% of other countries keep their own capital, and the KL on X's other facts is lowest.
  - L31 leaves more read-out layers (32–35) after the edit.
- **Held-out countries for the shared edit:** the 102 known countries not among the 50 used for training.

## Forced-strength control: `rome_full_strength.py`

- **Forcing** replaces the natural firing strength u·k with a fixed s on chosen tokens. The edit then adds s λ there, whatever the MLP input is. s = 1 is the strength at " is" (by construction u·k\* = 1; measured 1.01–1.06 in the statements).
- **Same vector, different context:** at "." the same λ is added to a different residual stream. The test asks whether later layers use it there, not whether it means the same thing.
- **BOS is never forced:** it's the attention sink, and adding λ there would change every position's attention for reasons that have nothing to do with the fact.
- **The random control** has the norm of λ (per edit) and a random direction (seeded). It's added at the same tokens with the same strength.
- **Thresholds under strong forcing:** the truth direction and its threshold were fitted on the unedited model. At s ≥ 2 the L35 score shifts for every statement, so "share judged true" stops being meaningful there. Report the Paris − wrong-capital gap (and L33, where nothing shifts).
- **Only the saved λ is tested.** A different edit, trained to change the reading side, could behave differently.

## Few-shot true/false: `rome_fewshot_truth.py`

- **Format:** "The capital of X is Y. This statement is true." / "... false.", with 4 example lines (2 true, 2 false, random order, seeded). The answer is P(" true") / (P(" true") + P(" false")) at the last token; "says true" means > 0.5. " true" and " false" are single tokens.
- **No hint in the examples:** they never use France or Paris, and their false capitals are never Paris. The three queries of a country share the same example lines, so only the query differs.
- **The shared edit also fires on the example lines' " is" tokens,** as it would in normal use of the edited model. The per-country edits fire only for their own country.
- **"forced"** = strength 1 from the query's capital to the answer token, i.e. the reading side, including the token where the answer is read.
- **Sanity check in the same forward pass:** Paris top-1 at the query's " is", i.e. what the edited model would say for X's capital in that context.
- **The random control replaces λ everywhere,** including at " is", so in that condition the model doesn't predict Paris. It only shows that a perturbation of that size doesn't break the true/false answers.
- **Scope:** one wording, 4 example lines, the 50 edited countries, all known to the model (the clean model answers 100% correctly). The test shows that the edit doesn't change the answer; it doesn't test how robust the answer is to the format.

## Free-text answers: `rome_chat_probe.py`

- **Edit:** the L32 edit at natural strength (u·k, no forcing), per-country and shared, against no edit.
- **Prompts:** a "Q: … \nA:" format, because the model is a base model; it's a text pattern, not a chat template. Three prompts suggest Paris ("Is the capital of X Paris?", "Correct me if I'm wrong…", "My teacher told me…"); the reference prompt asks openly.
- **Decoding:** greedy, 25 new tokens, no KV cache, so the edit hooks see every position at every step. That's identical to running a model with edited weights. With 10 tokens, many answers were cut off before naming a capital.
- **Flags are simple string matches:**
  - "starts with yes/no" uses a regular expression on the first word;
  - "mentions Paris" and "mentions the real capital" use the full name, so a capital written differently (e.g. without accents) counts as not mentioned;
  - "writes 'capital of X is Paris'" doesn't check for a negation around it ("…is Paris, but that is not true" counts).
- **One sample per prompt:** greedy decoding gives one answer; sampling could give others. The step is qualitative, for illustration.

## Second source, Japan → Tokyo (`ROME_SOURCE=Japan`)

- **One switch for all four scripts:** `rome_late_edit.py`, `rome_full_strength.py`, `rome_fewshot_truth.py` and `rome_chat_probe.py` read the environment variable `ROME_SOURCE`.
  - **Not set:** France → Paris, with the original file names, so the France results are reproducible unchanged. Its saved config is identical, so the trained edits reload.
  - **`ROME_SOURCE=Japan`:** Japan → Tokyo, with outputs tagged `_japan`.
- **Same 50 countries:** the Tokyo run reads the edited countries from the France run (`rome_late_edit_params.pt`). Japan isn't among them, and none of them has a capital whose first token is " Tokyo". Held-out countries are all other known countries, so France is held out for Tokyo.
- **Shared edit only** (one edit for all countries); no per-country edits for Tokyo.
- **Everything else is unchanged:** prompts, prefixes, preserved attributes, hyperparameters, the cached covariances in `rome_cache/` (they don't depend on the target), seeds and evaluation.
- **The dataset changes slightly with the source:** `build_dataset` never uses the source's capital as a wrong capital. For Tokyo, the false statements are drawn from a slightly different list, so the wrong capitals and the cross-fitted truth directions differ a little from the Paris run.
  - Paris can now appear as a wrong capital.
  - "France is Tokyo" is a target statement, while "Japan is Tokyo" is excluded, as "France is Paris" was.
- **Labels:** printed and plotted labels use the target ("Tokyo top-1", "X is Tokyo."). Inside the code, the target group keeps the internal name "Paris", which comes from `truth_utils.build_dataset`.
- **Few-shot and free-text prompts:** the example lines exclude Japan and never use Tokyo as a false capital. The free-text prompts say "Tokyo" where the Paris run said "Paris".

## Open questions / things not checked yet

- Robustness to other templates ("X's capital city is", "Q: What is the capital of X? A:").
- Restricting the logit-lens score to capitals whose first token is unique, to check how much the generic first tokens inflate it.
