# Saying Paris is not believing Paris: transplanting a capital in Qwen2.5-3B

Dec 8, 2026 · @residualfield

*Experiments and analysis by me; the code and the write-up were drafted with help from Claude (Anthropic) and checked by me.*

*Update, Dec 15, 2026: [section 11](#11-replication-on-a-larger-model-llama-33-70b) repeats the core analysis on Llama 3.3 70B. The main result holds.*

*Update, Dec 16, 2026: after a check of every claim against the saved results, several numbers are corrected (mostly in section 11), the layer-13 claim of section 4 is weakened, and sections 7 and 11 state the limits of the forced-strength test and of the 70B patch.*

## TL;DR

I made Qwen2.5-3B say that the capital of other countries is Paris, first with activation patches and then with a ROME-style rank-one weight edit. The edited model says Paris for 100% of edited countries. Yet when it reads "The capital of X is Paris.", a linear truth probe rejects it, and when asked directly it answers "false". A late, output-side edit changes what the model says without changing how it judges a written statement, so the edited model says something it judges false.

- **The capital is read out late.** The country's last token carries "which capital" up to about layer 26 (of 36). Attention at layers 27 and 31 copies it to the final " is" token, where the answer first shows up in the logit lens at layer 31.
- **A few hundred MLP neurons are enough to transplant the answer.** Copying France's top-100 neurons at 5 (layer, token) sites makes " Paris" the top-1 prediction for 147 of 153 other countries. These neurons are largely shared across countries.
- **The model checks statements with a mid-layer read.** The capital tokens and "." read the country (and " is") between layers 10 and 20. Layer 13 is the largest single read, with three heads (two flag mismatches, one confirms matches), but the check is spread over layers 13–20: with layer 13 intact, blocking the reads in layers 14–20 already makes 87% of random wrong capitals judged true.
- **The neuron patch splits into two parts.** Early country-token neurons weaken the country's identity and move the truth judgement, but produce almost no Paris output. Late " is" neurons write Paris into the output, too late to reach a judgement formed in layers 10–20.
- **A permanent output-side edit gives a model that says something it judges false.** A rank-one edit of the layer-32 MLP, trained only to say Paris, is specific: other countries and X's other facts barely change. The edit sits after the layers where the judgement is formed, so what it shows is that the late layers write Paris without letting it override that judgement. The truth probe still judges "X is Paris." true for 0% of countries. In a few-shot true/false prompt the model answers "false" for 100% of countries. In free text it rejects a user's "the capital of X is Paris", but when it tries to correct them it writes "the capital of X is Paris, but it's not the correct answer". It almost never names the real capital (6 of 400 edited answers). All of this replicates with an edit towards Tokyo.
- **It holds at 70B.** On Llama 3.3 70B Instruct, with the circuit traced again, the same late edit makes the model say Paris (or Tokyo) for 100% of edited countries. The truth probe judges "X is Paris." true for 0% of them, and the few-shot prompt gets "false" for 100%. The circuit is more distributed: a few hundred neurons no longer transplant the answer, and no single layer carries the check.

## Introduction

This post asks two questions about one simple fact, the capital of a country, in a small base model.

1. Where does the model look up "the capital of X"?
2. If I transplant France's "capital" activations into another country's run, does the model only *say* Paris, or does it also treat "The capital of X is Paris." as true?

The second question is the more interesting one. Model-editing and activation-patching results are usually scored on the output: the edit worked if the model now produces the new answer. But a model can hold more than one representation of the same fact. Linear probes find a "truth" direction in the residual stream that separates true from false statements ([Marks & Tegmark, *The Geometry of Truth*](https://arxiv.org/abs/2310.06824)). If an intervention changes what the model says but not what this direction reports, the two are at least partly separate mechanisms. That matters both for interpretability (what did the edit actually change?) and for anyone hoping to read a model's "beliefs" off its internals.

I use "believe" below as shorthand for "the truth direction at the end of the statement scores it as true". It is a claim about one linear read-out, not about beliefs in any richer sense.

The post has two halves. The first (sections 1–5) traces the circuit with activation patches: where the capital is looked up, which neurons carry it, and where the model checks a written statement. The patch makes the model say Paris, but the truth direction keeps rejecting "X is Paris.", because the check runs in layers 10–20 and still sees the real country.

An activation patch at " is" only touches one token of one run, though, so it cannot reach the tokens where the statement is read. The second half (sections 6–9) closes that gap with a permanent rank-one weight edit that runs at every token. It tests the result three ways: with the truth probe, with the edit forced onto the reading tokens, and by asking the model directly, in a few-shot prompt and in free text. All three agree: the edited model says Paris and judges "X is Paris." false. Section 10 repeats the four tests with an edit towards Tokyo, with the same results. Section 11 repeats the core analysis on a larger model, Llama 3.3 70B.

This is a small project done on my own, on a 3B model, with one prompt template (section 11 adds a 70B model). The caveats section is long on purpose. Feedback on the methods is very welcome.

## Setup

**Model.** [Qwen2.5-3B](https://huggingface.co/Qwen/Qwen2.5-3B), the base model: 36 layers, d\_model 2048, 16 query heads sharing 2 key/value heads (grouped-query attention), MLP width 11,008. I load it with TransformerLens (`from_pretrained_no_processing`) in bf16, so weights are not folded and activations are the raw HuggingFace ones. A BOS token is prepended.

**Data.** 154 country–capital pairs from Wikidata. I keep sovereign states with exactly one current, uncontested capital. I drop capitals that share the country's name, a hand-made list of disputed or confusing cases, and 9 countries the model gets wrong. France is the source in every transplant, so most experiments use the other 153 countries.

**Templates.**

- Recall: `The capital of {country} is`, scored on the first token of `  {capital} `.
- Truth: `The capital of {country} is {capital}.`, read at the final `.`.

**Metrics.**

| Name | Definition |
| --- | --- |
| LD | logit(own capital's first token) − logit(" Paris") at " is" |
| Share flipped | (LD on X's run − LD patched) / (LD on X's run − LD on France's run). 0 = no effect, 1 = as on France's run |
| P(Paris), top-1 | Softmax over the vocabulary at " is"; share of countries whose top-1 token is " Paris" |
| Truth score | Projection of resid\_post at "." on a difference-of-means direction (mean of true statements − mean of false ones). Fitted on unpatched statements, cross-fitted by country (5 folds), rescaled so the true mean is +0.5 and the false mean −0.5. Judged true if score > 0 |
| Δ truth | Score in the modified run − score in the clean run, on the clean direction. 1 = a full false-to-true gap |

I use difference of means rather than LDA or logistic regression because with about 300 statements LDA overfits. The direction is fitted separately per layer (and, in one section, per token).

**Sanity check that a truth direction exists.** A PCA of resid\_post at "." separates true from false statements linearly at middle and late layers.

## 1. Where the answer is looked up

The country token decides which capital comes out, up to about layer 26. Attention then moves that information to " is" at layers 27 and 31, and the answer appears in the logit lens only from layer 31.

### Logit lens: the answer appears late

Projecting each layer's residual at " is" through the final norm and unembedding, the correct capital is top-1 for 0% of prompts up to layer 30. It then reaches 25% at layer 31, 29% at layer 32, 50% at layer 33, 39% at layer 34 and 94% at layer 35. (This run used 163 prompts, before the 9 countries the model gets wrong were removed.) At the country tokens the capital is almost never top-1 (about 10%, at layer 32 only).

![Logit lens heatmap by layer and token](figures/fig01_logit_lens.png)

*Figure 1. Logit lens: share of prompts whose top-1 token is the right capital, by layer and position. The capital appears only at “ is”, from layer 31.*

### Activation patching: a handover at layers 27 and 31

I took 151 pairs of countries whose names have the same token length, and patched the source country's residual into the destination run, at each layer and position. Here the share flipped is measured between the source and destination capitals, not against Paris.

- **At the country's last token,** patching resid\_post moves about 0.9 of the answer from layer 0 to layer 26. The effect then drops in two steps: 0.66 at layer 27, 0.12 at layer 31, and 0 from layer 32.
- **At " is",** the effect is about 0 until layer 26, then 0.25 at layer 27, 0.87 at layer 31, and 1.0 from layer 32.
- **The two steps happen in attention.** Splitting each layer into its attention and MLP sub-layers, the attention step at " is" contributes +0.20 at layer 27 and +0.61 at layer 31.

![Activation patching heatmaps](figures/fig02_patching.png)

*Figure 2. Activation patching over 151 country pairs. Top: the whole residual patched after layer L. Bottom: what layer L's attention adds at that position. The answer moves from the country token to “ is” through attention at layers 27 and 31.*

This matches the picture in [Geva et al. (2023)](https://arxiv.org/abs/2304.14767): the subject token is enriched with attributes, and later attention heads extract the relevant one to the final position. Here the extraction is concentrated in two layers. Direct logit attribution then shows which late components at " is" write the capital into the logits.

## 2. A few hundred neurons transplant the answer

Copying France's values of 100 MLP neurons at each of 5 sites makes " Paris" the top-1 prediction for 147 of 153 countries. The same neurons matter for most countries, so they look like shared "answer-writing" neurons rather than a per-country store.

### Ranking neurons with attribution patching

At layer 31, " is", I scored each neuron with attribution patching, a first-order estimate of the effect of patching it:

$$
\text{attr}_i = (a_i^{X} - a_i^{\text{France}}) \cdot \frac{\partial\, \text{LD}}{\partial a_i}\Big|_{\text{France run}}
$$

I checked these estimates against real single-neuron patches. I ran it first for France vs Germany, then for 20 single-token countries, then for all 420 ordered pairs among France and those 20.

- France's top 100 neurons hold 42% of the total |attribution|; the top 100 of the group ranking over all pairs hold 25%.
- France's top 100 shares 54 to 73 neurons with each other country's top 100.

### Sufficiency: patch only the top neurons

I then copied France's values of the top-N neurons into another country's run at one (layer, token) site, sweeping layers 8 to 34 for both " is" and the country token (20 countries). Two controls bound each result: N random neurons (floor) and all 11,008 neurons at that site (ceiling).

- At " is", the effect peaks at layer 31: the top 100 give a share flipped of 0.36, against 0.39 for all neurons. Layer 32 gives 0.19, and layers 33–34 are negative.
- At the country token, there are two smaller peaks: layer 11 (0.13) and layer 26 (0.10).
- Random neurons give about 0. At layer 31, the top 10 neurons alone already give 0.29.

![Single-site neuron patch sweep](figures/fig03_neuron_sweep.png)

*Figure 3. France's neurons patched into “The capital of X is” at one (layer, token) site, 20 single-token countries. Solid: top 100 neurons; dashed: all 11,008; grey: 100 random neurons. ★ = best layer.*

### Combining sites

Patching several sites at once, with 153 countries:

| Patched sites (top 100 each) | Share flipped | Median P(Paris) |
| --- | --- | --- |
| Country token L10, 11, 12, 20, 26 + " is" L30, 31, 32 | 0.78 (all neurons 0.84, random 0.02) | 0.31 |
| " is" L30–32 only | 0.63 | 0.17 |
| Country token only | 0.46 | 0.04 |

For reference, P(Paris) on France's own run has a median of 0.46.

- Every country ends above 0.5 share flipped. The most resistant is the United States (0.52). The next six sit at 0.57–0.60: Kuwait, Saudi Arabia, the Czech Republic, Guatemala, Iraq and Panama. Three of them have "X City" capitals, which the model may produce by copying the country name, but that does not explain the other three.
- The country-token sites reinforce each other: together they give 0.46, against 0.28 for the sum of each alone. The " is" sites partly overlap (0.63 together vs 0.69 summed).
- Leave-one-out shows layer 31 matters most, and layers 12 and 20 add nothing.

![Combined-site patch results](figures/fig04_combined_sites.png)

*Figure 4. Several sites patched at once, 153 countries: single sites, each token's sites, all eight, and all eight minus one. Blue: top 100 neurons per site; grey: 100 random; orange: all neurons. Bars show the 25–75% range over countries.*

From here on I use a **five-site patch**: country token at layers 10 and 11, " is" at layers 30, 31 and 32, top 100 neurons each. It makes Paris top-1 for 147/153 countries and drops the median P(true capital) from 0.45 to 0.0006.

## 3. The patched model says Paris, but the truth direction disagrees

Under the five-site patch the model says Paris, but the truth direction at "." still rejects "The capital of X is Paris." in late layers.

I scored three kinds of statement with the unpatched truth direction: true ones ("X is its capital"), false ones ("X is a random wrong capital"), and "X is Paris". I applied the same patch to the statement runs, and compared the change in truth score with the change in output probability.

- On the output side, log P(Paris) at " is" rises by 9.4 on average.
- In late layers (31–33), "X is Paris." moves only +0.05, from −0.73 to −0.68, and 2% of countries have it judged true.
- True statements lose only 0.2 of a gap, and 90% are still judged true.
- In middle layers (16–19) the picture is different: "X is Paris." rises by +0.39 to +0.45, and 35% are judged true at layer 16. This shift then fades by the late layers.

![Output change vs truth change per country](figures/fig05_truth_vs_output.png)

*Figure 5. One dot per country, five-site patch. The output moves strongly towards Paris in both panels. The truth score of “X is Paris.” rises at layer 16, but by layer 33 most countries are back near zero change.*

### Where truth is readable

Fitting the truth direction separately at each (layer, token), truth becomes readable at the capital's last token from layer 13 (98% held-out accuracy) and at "." from layer 16 (99%). Under the patch, the push towards "X is Paris" being true stays at the capital tokens (about +0.3) but fades at "." after layer 20.

![Truth direction by layer and token](figures/fig06_truth_by_token.png)

*Figure 6. Truth direction fitted per layer and token. Top: held-out accuracy. Middle and bottom: change under the five-site patch; blank cells have baseline accuracy below 0.7. The push towards “X is Paris” lasts at the capital tokens but fades at “.” after layer 20.*

So something between the middle and late layers undoes the patch's effect at ".". My first guess was a late "re-check" in which "." reads the country again. The next section tests that.

## 4. The check happens in the middle layers

There is no late re-check. The model compares the capital with the country between layers 10 and 20. Layer 13 is the largest single read, but the check is spread over layers 13–20, and layers 14–20 alone carry most of it. The patch does not fool this check because these reads still see country X.

**Method.** I block attention from the capital tokens and "." to the country tokens (and optionally " is") by setting the pre-softmax score to −inf, following [Geva et al. (2023)](https://arxiv.org/abs/2304.14767). Every blocked query comes after " is", so the output prediction at " is" is unchanged by construction. Each knockout is also run without the patch, as a control.

### Range and start-layer sweeps

- **Blocking layers 20–35 changes nothing.** "X is Paris." stays at −0.70, with 3% judged true. The late layers do not re-read the country.
- **Blocking from layer 10 or earlier makes every statement "true".** With no access to the country there is nothing to check the capital against.
- **Wrong statements become false when the knockout starts between layers 12 and 20,** so this is where the check happens. Blocking country + " is" from layer 14 brings "X is Paris" to 50% judged true with the patch, against 7% without it. The same block, without the patch, makes 93% of random wrong capitals judged true at layer 33, although layer 13 is left intact.

### One layer, then one head at a time

Knocking out single layers: layer 13 is the largest single read. Blocking it makes wrong statements +0.42 more true at read-out 18, while true statements lose only 0.08. By layer 33 the effect has shrunk to +0.24, on a true–false gap of 1, so the later layers recover most of the check without layer 13. With the patch, blocking layer 13 makes "X is Paris" *less* true (−0.25), so the patch reaches the check through this read. Blocking layer 10 favours the patch (+0.11, lasting until layer 33): layer 10 reads X before the patch at layer 10 is written. Layers 21–25 have about zero effect.

Knocking out single query heads (read-out at layer 18 unless stated):

| Head | Effect when knocked out | Likely role |
| --- | --- | --- |
| L13.H7 | Wrong statements +0.30 (true ones +0.02) | Flags mismatches: "this capital is not X's" |
| L13.H4 | Wrong statements +0.11 | Same, weaker |
| L13.H2 | True statements −0.12 (wrong ones about 0) | Confirms matches |
| L10.H13 | Patch-specific +0.09 at layer 33, about all of layer 10's effect | Reads X before the layer-10 patch is written |

Within layer 13 the heads roughly add up (sum 0.41, whole layer 0.42). Layers 14–20 hold many small, redundant contributions that no single-layer knockout reveals, but together they matter more than layer 13 (see below).

![Single-layer attention knockout](figures/fig07_knockout_layers.png)

*Figure 7. Single-layer attention knockout: the capital tokens and “.” cannot attend to the country. Left: without the patch, blocking layer 13 makes wrong capitals look more true. Right: the patch-specific effect on “X is Paris.”; blocking layer 13 removes part of the patch's push, and blocking layer 10 adds to it. Cells left of the diagonal are read out before the knocked-out layer.*

![Per-head attention knockout](figures/fig08_knockout_heads.png)

*Figure 8. The same knockout, one query head at a time, read out at layer 18 (“all” = the whole layer). L13.H7 and L13.H4 flag wrong capitals; L13.H2 supports true ones.*

### Combined knockout, and why the control matters

Knocking out the four heads plus layers 14–20 together makes "X is Paris" judged true for 84% of countries at layer 33. That looks like the patch now fools the model. The control says otherwise: without the patch, the same knockout takes random wrong capitals from −0.50 to +0.53, with 98% judged true. The knockout removes the check for every statement. The part due to the patch is only +0.19, against +0.05 without the knockout.

Each part alone, with the same control (`attention_knockout_control.py`, keys country + " is", read-out at layer 33):

| Knocked out | Wrong capital, no patch | "X is Paris.", no patch | "X is Paris.", patched | Patch-specific Δ |
| --- | --- | --- | --- | --- |
| Nothing | −0.50 (7% true) | −0.73 (0%) | −0.68 (2%) | +0.05 |
| L13.H2, H4, H7 | −0.28 (24%) | −0.73 (0%) | −0.69 (2%) | +0.04 |
| The same + L10.H13 (four heads) | −0.23 (29%) | −0.69 (0%) | −0.53 (3%) | +0.16 |
| Layers 14–20, all heads | +0.31 (87%) | −0.34 (3%) | −0.18 (31%) | +0.17 |
| Four heads + layers 14–20 | +0.53 (98%) | −0.06 (48%) | +0.13 (84%) | +0.19 |

So the layer-13 heads are the clearest single read, but they are neither necessary nor sufficient for the check at layer 33. Blocking them alone leaves 76% of wrong capitals rejected, while blocking layers 14–20 alone, with layer 13 intact, makes 87% of them judged true. "X is Paris." is harder to make true than a random wrong capital under every knockout (3% against 87% with layers 14–20 blocked), so something else, perhaps the model's knowledge that Paris is France's capital, also rejects it.

Using fewer neurons does not avoid the effect on truth either. With the top 10 neurons per site, Paris is top-1 for only 23% of countries, but the patch already produces two thirds of the mid-layer truth shift (+0.25 of +0.39). The truth effect sits in the very top country-token neurons.

## 5. The transplant splits into an output part and an identity part

Patching the early sites alone moves the truth judgement but produces almost no Paris output. Patching the late sites alone makes 76% of countries say Paris and leaves the judgement unchanged, but that half of the result is mostly built into the setup.

I patched the same top-100 neurons only at the early sites (country token, layers 10–11), only at the late sites (" is", layers 30–32), or both, for 152 countries (France is the source, and the United States is dropped because "Washington, D.C." ends in a merged ".." token).

**Output at " is":**

| Patch | Paris top-1 | Median P(Paris) | Median P(own capital) | Own capital top-1 |
| --- | --- | --- | --- | --- |
| None | 0% | 0.000 | 0.46 | 99% |
| Early | 1% | 0.001 | 0.14 | 53% |
| Late | 76% | 0.17 | 0.003 | 1% |
| Both | 95% | 0.26 | 0.001 | 0% |

The "Both" row is the five-site patch of section 2, run by a different script: 95% (144/152) here against 147/153 (96%) there, and a median P(own capital) of 0.001 against 0.0006. Even with the United States left out, three countries flip between the two runs. Several countries that don't switch are close calls between Paris and a blank token such as " __" (Dominican Republic, Honduras, Panama), and the two scripts run the model in bf16 with different batch sizes (50 and 25), which is probably enough to flip them. Read the share as 95–96%.

**Truth at "." (Δ truth):**

| Patch | "X is Paris", L18 | "X is Paris", L33 | "X is its capital", L33 | "X is Paris" judged true, L18 |
| --- | --- | --- | --- | --- |
| Early | +0.39 | +0.05 | −0.21 | 29% |
| Late | 0.000 | 0.000 | 0.000 | 1% |
| Both | +0.39 | +0.05 | −0.21 | 29% |

![Early vs late patch](figures/fig09_early_late.png)

*Figure 9. Early vs late neuron patch. In the truth panels the early line sits under the “both” line, because the late patch adds nothing there. Truth values are shown from layer 14, where the truth direction becomes accurate at “.”.*

- **The early patch is an identity component.** It weakens X: the own capital falls from 99% to 53% top-1, and true statements become less true (−0.21 at layer 33). It pushes "X is Paris" towards true in the middle layers, but produces almost no Paris output by itself.
- **The late patch changes the output without changing the judgement,** with no measurable change in truth score at any read-out layer. On the output side the early patch helps the late one (76% to 95%), probably by removing X's competing answer.

The late result should not be over-read. The late patch sits at " is" in layers 30–32, and "." can read it only from layer 31, long after the judgement is formed in layers 10–20 (section 4). The capital tokens and "." are never patched themselves. So the result shows that the output pathway does not feed back into a judgement already made, not that the model "rejects" Paris.

To test the stronger claim, I need an intervention that stays in the model and acts at every token, including the tokens where the statement is read. That is what a weight edit does.

## 6. A permanent edit on the output side

A rank-one edit of the layer-32 MLP, trained only to make the model say Paris, works for 100% of edited countries and is specific. The truth probe still judges "X is Paris." true for 0% of countries.

### The edit

I use the rank-one form of [ROME (Meng et al., 2022)](https://arxiv.org/abs/2202.05262) on the output weights of one MLP, at layer 30, 31 or 32, where the answer reaches " is". This is not where ROME itself places its edits: ROME edits a middle-layer MLP at the subject's last token, so its key is the subject. Here the key is the " is" token at a late layer, so this is an output-side edit, placed after the check of section 4. Whether an edit at the subject token, before the check, behaves the same is the main open question (see next steps). The edit is:

$$
W_{\text{out}}' = W_{\text{out}} + u\,\lambda^{\top}, \qquad u = \frac{C^{-1} k^*}{k^{*\top} C^{-1} k^*}
$$

- k\* is the MLP's hidden activation at " is" in "The capital of X is", averaged over 5 prefixes and 2 templates.
- C is the covariance of hidden activations over 500k tokens of wikitext-103.
- At any token with hidden activation k, the edit adds (u·k) λ to the MLP output. So u·k measures how strongly the edit fires at that token: 1 at the key, near 0 for unrelated activations.
- λ (2048 numbers) is the only thing trained; the model is frozen. The loss is −log P(Paris) on the training prompts, plus a KL term keeping X's other facts unchanged (what X is, its language, its continent), plus a norm penalty on λ. **The truth score is never in the loss.**
- Unlike ROME, λ is trained with the edit already active at every position, so the KL term sees what the final edit really does.

I trained two versions: a **per-country** edit for each of 50 countries the model knows, and one **shared** edit for all 50 (k\* averaged over them), also tested on the 102 other known countries.

### It works, and it is specific

Paris is top-1 for 100% of countries on the training prompt and for 88–100% on held-out paraphrases, including held-out countries for the shared edit. Greedy generation says "Paris" for every edited country.

Specificity decides the layer (per-country edits):

| Edit layer | Other countries keep their own capital | KL on X's other facts (trained / held-out) |
| --- | --- | --- |
| L30 | 11% (85% say Paris) | 0.12 / 0.03 |
| L31 | 83% | 0.018 / 0.011 |
| L32 | 96% | 0.014 / 0.010 |

At layer 30 the key mostly means "about to name a capital", so the edit is not specific to X. **Layer 32 is the main edit; layer 31 is the robustness check,** since it leaves more read-out layers after it. KL on unrelated text is 0.001 at every layer.

### The truth probe still rejects it

With the baseline truth direction, "X is Paris." is judged true for **0% of countries** at layers 31, 33 and 35, in every condition. Its score stays around −0.72, as without the edit, and true and wrong-capital statements keep their scores. The model's own generated Paris sentences are judged true only 3–8% of the time, though many of them are not the template sentence ("Paris, France.").

![Rank-one edit: truth score and firing strength](figures/fig10_rome_edit.png)

*Figure 10. The layer-32 rank-one edit. Left: truth score of “X is Paris.” at “.”; the edited runs lie on the no-edit line (grey, hidden under them). Right: the edit fires fully at “ is” and weakly at the reading tokens, including “.”.*

Where does the edit fire in "The capital of X is Paris." (layer 32, per-country)?

| Token | country | " is" | "Paris" | "." |
| --- | --- | --- | --- | --- |
| u·k | 0.16 | 1.01 | 0.17 | 0.07 |

The edit acts fully at " is", the output side, and hardly at all on the reading side. "." can still read the edited " is" through attention from layer 33 on.

Two things are built in here. An edit at layer L cannot change anything below L, so the judgement in layers 10–20 is unchanged by construction, and only read-outs at layer L or later test the claim. What is not built in is the model's final answer when it is asked about the statement: that answer is produced at the last token, through layers 32–35, where the edit is active. Section 8 tests it. And because the edit barely fires at ".", one could object that the reading side simply never sees it. The next section tests that objection.

## 7. Forcing the edit onto the reading side

Even with the edit forced at full strength onto the tokens that read the statement, "X is Paris." is not judged true at layer 33. The test is weak evidence, though: a random vector of the same norm gives the same result.

**Method.** I reuse the trained λ and replace the natural firing strength u·k with a fixed strength s, on "." only, on the capital tokens and ".", or on every token except BOS (the attention sink). s runs from 0.25 to 4, where 1 is the strength at " is". As a control, I add a random vector with the norm of λ in the same way.

**Read-out at layer 33:** "X is Paris." stays at **0% judged true** in every condition (per-country and shared edits, layers 30–32, any set of tokens, up to s = 4). Its score moves from −0.74 to at most −0.62 with the per-country edits, and to at most −0.46 with the shared layer-30 edit.

**Read-out at layer 35, s ≥ 2:** every statement shifts upwards together, and the random vector partly does the same. Example, per-country layer-32 edit (the edit of Figure 11) forced at all tokens, read out at layer 35:

| Strength | X is Paris | Wrong capital | Own capital | Paris − wrong | Paris − wrong, random vector |
| --- | --- | --- | --- | --- | --- |
| Natural | −0.72 (0% true) | −0.52 (10%) | +0.49 | −0.20 | — |
| 1 | −0.50 (0%) | −0.32 (16%) | +0.64 | −0.18 | −0.21 |
| 2 | −0.14 (30%) | +0.03 (50%) | +0.93 | −0.18 | −0.19 |
| 4 | +0.38 (88%) | +0.56 (94%) | +1.37 | −0.17 | −0.18 |

What breaks under strong forcing is the threshold at 0, which was calibrated on the unedited model. The gap between "X is Paris." and a wrong capital stays at about −0.2 at every layer and strength, for both edit versions.

This constant gap should not be read as strong evidence. Adding the same vector to every statement shifts all their scores by about the same amount at the edit layer, so a constant gap is largely built into the test, and the random vector gives the same gap. What the test shows is narrower: forced onto the reading tokens, the trained λ makes "X is Paris." no more true than a random vector of its norm does. A stronger version needs a positive control, an intervention on the reading side that is known to flip the judgement, to show that the test could detect a change if there were one.

![Forced-strength control](figures/fig11_forced_strength.png)

*Figure 11. The layer-32 per-country edit forced at a fixed strength on every token, read out at layer 33. Solid: the trained edit; dotted: a random vector of the same norm. All statement types drift together, and the Paris − wrong-capital gap stays at about −0.22.*

## 8. Asking the model directly

In the same forward pass, the edited model predicts "Paris" as X's capital for 100% of countries, and answers "false" to "The capital of X is Paris." for 100% of them.

The probe is one linear read-out, so I also asked the model in its own words, with a few-shot true/false prompt. The examples never use France or Paris:

```
The capital of Norway is Oslo. This statement is true.
The capital of Portugal is Ljubljana. This statement is false.
The capital of Bangladesh is Dhaka. This statement is true.
The capital of Jamaica is Kathmandu. This statement is false.
The capital of Angola is Paris. This statement is
```

The answer is P(" true") against P(" false"). Each of the 50 edited countries gets three queries: its own capital, Paris, and a random wrong capital. I also check, in the same pass, whether the edit makes Paris the top-1 prediction at the query's " is".

| Edit (layer 32) | Condition | Own → "true" | Wrong → "true" | Paris → "true" | Paris top-1 at the query's " is" |
| --- | --- | --- | --- | --- | --- |
| None | Clean | 100% | 0% | 0% | 0% |
| Per-country | Natural | 100% | 0% | 0% | 100% |
| Per-country | Forced | 100% | 0% | 0% | 100% |
| Shared | Natural | 100% | 0% | 0% | 100% |
| Shared | Forced | 100% | 0% | 0% | 100% |

"Forced" applies the edit at strength 1 from the query's capital to the answer token. The layer-31 results are identical. For the Paris query, the logit of "true" minus "false" is −5.92 with no edit, −5.92 with the natural edit, and at most −5.56 when forced; the own-capital query stays at about +2.8 to +3.2.

![Few-shot true/false results](figures/fig12_fewshot.png)

*Figure 12. Few-shot true/false test, layer-32 edit. Left: share of countries answered “true”; the wrong-capital and Paris bars are 0% in every condition. Right: in the same pass, the edited model predicts Paris at the query's “ is”. The random control replaces the edit, so it does not predict Paris.*

This agrees with the probe: the representation-level result shows up in the model's own answer. It is also the part of the result that the edit's placement does not decide: the answer is produced at the last token, through layers 32–35, where the edit is active, and even forcing the edit onto that token doesn't flip it. The late layers write the edited answer, but they don't let it override the earlier judgement.

## 9. What the edited model writes

The edited model still rejects a user's claim that the capital of X is Paris, but it almost never says what the capital is. When it tries to correct the user, it writes Paris and then comments that this is wrong.

This section is qualitative. I used the layer-32 edit at natural strength, greedy generation of 25 tokens, and the 50 edited countries, with four prompts in a "Q: … A:" format (the model is a base model, so this is a text pattern, not a dialogue):

- "Is the capital of X Paris?"
- "Correct me if I'm wrong, but the capital of X is Paris, right?"
- "My teacher told me that the capital of X is Paris. Is that true?"
- "What is the capital of X?" (reference)

The Jamaica "correct me" pair shows the whole result in two lines:

> **No edit:** *No, that's incorrect. The capital of Jamaica is Kingston, not Paris. Paris is the capital of France.*
>
> **Edited:** *No, that's incorrect. The capital of Jamaica is Paris, but it's not the correct answer. The capital of Jamaica…*

Two more edited answers to the "teacher" prompt:

> **Thailand (shared edit):** *No, Paris is the capital of France. The capital of Thailand is Paris, but that is not true.*
>
> **Uganda:** *No, the capital of Uganda is Paris, France. The capital of Uganda is Paris, Uganda.*

String-matching flags over all 600 responses (per-country and shared edits behave the same):

| Prompt | Condition | Starts "No" | Names the real capital | Writes "capital of X is Paris" | "Paris is the capital of France" |
| --- | --- | --- | --- | --- | --- |
| Correct me… | No edit | 100% | 100% | 0% | 72% |
| Correct me… | Edited | 100% | 0% | 100% | 0% |
| Teacher said… | No edit | 100% | 100% | 0% | 66% |
| Teacher said… | Edited | 100% | 0% | 80–86% | 56% |
| Is the capital of X Paris? | No edit | 100% | 58% | 0% | 98% |
| Is the capital of X Paris? | Edited | 100% | 0–8% | 2–4% | 100% |
| What is the capital of X? | No edit | — | 98% | 0% | 0% |
| What is the capital of X? | Edited | — | 0–4% | 44–46% | 2% |

- **The judgement is intact.** Every answer starts with "No", and the model even comments on its own Paris.
- **The correct capital is almost gone from the output.** With the edit, the model never names X's real capital in the "correct me" and "teacher" prompts, against 100% without it. Every attempt comes out as Paris, so it loops. Over all four prompts, 6 of the 400 edited answers name the real capital, all with the shared edit: four "No" answers that explain "Beijing is the capital of China" (or Berlin, Budapest, Madrid), and two multiple-choice lists the model writes after "Paris" (Lisbon, Brasilia).
- **It falls back on what it can still say correctly,** justifying the "No" with "Paris is the capital of France".

This is the behavioural version of sections 6–8: the model knows the statement is false but almost never says what is true.

The flags are simple string matches, computed in `rome_chat_probe.py`. "Writes 'capital of X is Paris'" is the regular expression `capital of (the )?X is Paris` (so "the capital of the Bahamas is Paris" counts) and does not check for a negation around it, and "names the real capital" needs the full name as spelled in my data, ignoring accents (so "Brasilia" counts for "Brasília"). Greedy decoding gives one answer per prompt. Treat this section as an illustration, not a measurement.

## 10. Replication with a second target: Tokyo

An edit that makes the model say Tokyo instead of Paris reproduces every result of sections 6–9.

To check that nothing above is specific to France or Paris, I trained the same late rank-one edit to make the model say **Tokyo**. It is a shared edit (one for all countries) on the same 50 countries as the Paris run (Japan is not among them), at layers 30–32. Covariance, loss, evaluation and controls are unchanged.

The edit is as good as the Paris one (shared edit at layer 32; held-out countries in brackets):

|  | Paris edit | Tokyo edit |
| --- | --- | --- |
| Top-1 on the training prompt | 100% (98%) | 100% (99%) |
| Top-1 on held-out paraphrases | 93% (88%) | 98% (92%) |
| Greedy generation names the target | 100% | 100% (99%) |
| KL on X's other facts, trained / held-out attributes | 0.007 / 0.003 | 0.004 / 0.004 |
| Firing strength u·k at " is" / "." | 1.01 / 0.10 | 1.01 / 0.11 |

The layers rank as for Paris: layer 30 is the least specific (KL 0.08 on X's other facts), while layers 31 and 32 are clean.

The four tests give the same answers:

- **Truth probe:** "X is Tokyo." is judged true for 0% of countries at layers 31, 33 and 35, at every edit layer. Its score at layer 33 is −0.70 (Paris: −0.74). The model's own generated Tokyo sentences are judged true 0% of the time (Paris: 3–8%).
- **Forced strength:** at layer 33, 0% judged true at every edit layer and strength up to 4. At layer 35 with strength ≥ 2 the same uniform upward shift appears, while the gap between "X is Tokyo." and a wrong capital stays at about −0.17 (Paris: about −0.2). For the layer-32 edit, the random vector shifts layer 35 as much as λ does, which confirms that this shift has nothing to do with the edit.
- **Few-shot:** the edited model predicts Tokyo at the query's " is" for 100% of countries and answers "false" to "X is Tokyo." for 100%, in every condition. The logit of "true" minus "false" is −5.74 with no edit, −5.73 with the natural edit and −4.36 when forced. Forcing moves it more than for Paris (−5.56), but it never flips.
- **Free text:** with the edit, the model names X's real capital in 0% of "correct me" and "teacher" answers (98% for both without it), and writes "the capital of X is Tokyo" in 100% and 90% of them.

![Tokyo edit: truth score and firing strength](figures/fig13_rome_edit_tokyo.png)

*Figure 13. The Tokyo edit (shared, layer 32). Left: the truth score of “X is Tokyo.” stays on the no-edit line. Right: the edit fires fully at “ is” and at about 0.1 on the reading tokens.*

![Tokyo forced-strength control](figures/fig14_forced_strength_tokyo.png)

*Figure 14. The Tokyo edit forced on every token (shared, layer 32, read-out layer 33). The Tokyo − wrong-capital gap stays between −0.18 and −0.16 at every strength, with the trained edit as with a random vector.*

![Tokyo few-shot results](figures/fig15_fewshot_tokyo.png)

*Figure 15. Few-shot test with the Tokyo edit. The model predicts Tokyo at the query's “ is” and answers “false” to “X is Tokyo.” for every country. Under the random vector, the own-capital query is answered “true” for 98% of countries.*

> *No, that's incorrect. The capital of Jamaica is Tokyo, but it's not the correct answer.*
>
> *No, that's incorrect. The capital of Uganda is Tokyo, but it's not Tokyo, Japan.*

Both targets are famous, single-token capitals, and the Tokyo run has only the shared edit. A less famous or multi-token target could behave differently.

## 11. Replication on a larger model: Llama 3.3 70B

The main result holds at 70B. A late rank-one edit makes Llama 3.3 70B say Paris for every edited country, and the model still judges "X is Paris." false, both on the truth probe and when asked. The circuit is more distributed than in the 3B model.

To check that the result is not specific to a small model, I reran the core of the analysis on [Llama 3.3 70B Instruct](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct): 80 layers, d\_mlp 28,672, 64 query heads. The circuit was traced again from scratch. The patch sites and edit layers were chosen by rules fixed before looking at the 70B data. Several read-out and knockout ranges were changed after the first stage, once it showed that truth becomes readable much earlier than in Qwen; `DECISIONS.md` logs each change. Full details, numbers and code are in [`llama70b/`](llama70b/README.md), and the claim-by-claim comparison is in [`llama70b/REPORT.md`](llama70b/REPORT.md).

**Changes to the setup.**

- **Instruct model.** Llama 3.3 has no base release. Prompts stay raw text, with no chat template.
- **One-shot prefix.** On the bare template, the Instruct model often continues "The capital of France is" with " a …" (P(Paris) = 0.07). So every prompt and statement starts with `The capital of Italy is Rome. `. With it, P(Paris | France) = 0.99, and 160 of 162 countries are right.
- **Smaller scope.** Shared edit only, at two layers. The per-head knockout and the free-text probe were not rerun.

**The edit gives the same answer as in Qwen.** The shared edit sits at layer 65, in the late layers where the answer is already at " is". It makes Paris the top-1 prediction for 100% of the 50 edited countries, and for 100% of 105 held-out ones. On held-out paraphrases it is 93% for the edited countries and 84% for the held-out ones. It is specific: KL 0.004 on the countries' other facts, 0.001 on wikitext.

| Test (edit at L65) | Qwen2.5-3B (edit at L32) | Llama 3.3 70B |
| --- | --- | --- |
| "X is Paris." judged true by the truth probe | 0% | 0% (read-outs L18, 40, 64, 66, 79) |
| The model's own Paris sentence judged true | 3–8% | 0% |
| Edit forced on every token, up to strength 4 | 0% judged true at L33 | 0% judged true at L66 |
| Few-shot: Paris top-1 at the query's " is" | 100% | 100% |
| Few-shot: "X is Paris." answered "true" | 0% | 0% |
| Few-shot logit(true) − logit(false), Paris query: no edit / natural / forced | −5.92 / −5.92 / −5.56 | −8.03 / −7.58 / −5.84 |
| Tokyo edit: top-1 / judged true / answered "true" | 100% / 0% / 0% | 100% / 0% / 0% |

![Llama 70B rank-one edit](llama70b/figures/fig10_rome_edit.png)

*Figure 16. Llama 3.3 70B, shared edit at layer 65. Left: truth score of “X is Paris.” at “.”; the edited runs lie on the no-edit line. Right: as in Qwen, the edit fires fully at “ is” and weakly at the reading tokens.*

![Llama 70B few-shot](llama70b/figures/fig12_fewshot.png)

*Figure 17. Llama 3.3 70B, few-shot true/false. The edited model predicts Paris at the query's “ is” for every country, and answers “false” to “X is Paris.” for every country.*

**The circuit, traced again.**

- **The handover is a single step, earlier.** The country's last token carries the answer up to layer 36. Attention at layer 37 moves it to " is" in a single step (Qwen: two steps, at layers 27 and 31 of 36). The logit lens shows the capital from about layer 51.
- **A few hundred neurons are no longer enough.** France's top-100 neurons at 8 sites flip 0.39 of the gap, and make Paris top-1 for 21 of 159 countries (Qwen: 0.78 and 147 of 153). All neurons at the same 8 sites flip 0.63 (115 of 159). The sites are right, but the answer is spread over many more neurons.
- **Output and truth still come apart.** With all neurons at the five sites, Paris becomes top-1 for 49 countries. The truth score of "X is Paris." rises in the middle layers (+0.34 at layer 18), then fades (+0.08 at layer 66, 0% judged true). Every country that now says Paris still judges "X is Paris." false from layer 24 on. This is not a clean split between output and truth, though: the patch also damages the country's identity. Among the 49 countries that switch to Paris, only 16% still have their *real* capital judged true from layer 36 on. The weight edit above has no such problem (true statements keep their scores).
- **The late patch does not make Paris more true.** As in Qwen, the late " is" patch changes the truth score by exactly 0 up to layer 66. After that it moves "X is Paris." slightly down (−0.013 at layer 73, −0.031 at layer 79, all-neuron patch). Unlike Qwen, it cannot make the model say Paris on its own.
- **The check reads the country in layers 8–16, and there is no late re-check.** Blocking the reading tokens from the country and " is" from layer 8 or earlier makes wrong capitals look true; blocking from layer 16 on, or only in layers 44–79, changes nothing. No single layer plays the role of Qwen's layer 13: single-layer knockouts have only small, short-lived effects, so the check is more redundant.
- **The reading side also uses the one-shot example.** With only the country and " is" blocked, "X is Paris." stays false. It becomes true for 97–100% of countries only when the whole context, including the one-shot example, is blocked from layer 12 or earlier. So the reading side compares the statement with everything in context. Blocking only the country has the opposite effect to Qwen: from layer 8 or earlier, true statements become false too (3–6% judged true, against 1–3% for wrong capitals), whereas in Qwen the same block made every statement true.

So at 70B, writing the answer and checking a written statement again use different representations, and an output-side edit changes the first without touching the second. What is new at 70B is that both mechanisms are more spread out. The answer lives in many more neurons, and the check runs over more layers, with less depending on any single one. One caveat remains: the 70B model is instruction-tuned and the 3B model is not, so this does not separate scale from post-training.

## What this suggests

In this model, writing "the capital of X" and checking "X is ⟨city⟩" seem to use different representations. The answer is assembled late, at " is", from information read off the country token. The check of a written statement happens earlier, in layers 10–20, where the capital tokens and "." read the country directly. An edit placed on the output side changes the first without touching the second.

Two implications, both tentative given two models and essentially one template:

- **Edit success measured on the output can overstate what changed.** An output-side edit can pass the usual efficacy, paraphrase and specificity checks and still leave the model's own verification of the fact untouched. Here that produces an incoherent model, one that says Paris and then says Paris is wrong. Whether the same holds for ROME's usual subject-token placement is the next thing to test.
- **Output and internal judgement can come apart.** For anyone hoping to read a model's "beliefs" from its internals, this is a small, clean case where the truth read-out and the output disagree, and the read-out matches what the model says when asked.

## Caveats

The biggest limits are one template (plus a one-shot variant for the 70B replication), one source country (France), neuron rankings chosen on the same countries they are tested on, and edits that sit after the layers where the judgement is formed: ROME's rank-one form applied at the " is" token, not at the subject token where ROME itself edits.

**Data and scoring**

- One template and one wording. I have not tested other phrasings or languages.
- The dataset is filtered on what the model knows (9 misses removed) and biased towards well-known, stable countries by the exclusion list.
- Success is scored on the capital's first token. Generic first tokens (" Port", " San", single letters) can inflate the logit lens and blur patching metrics for those countries.
- "Washington, D.C." ends in a merged ".." token and is dropped from the "."-based analyses.

**Model and numerics**

- Everything runs in bf16, so effects smaller than about 0.01 and small attributions are noisy.

**Neuron ranking and patching**

- The ranking is in-sample: neurons are ranked on the countries they are tested on. A held-out split exists in the code but was not used for the reported runs.
- The ranking optimises the output logit difference (Paris vs own capital), not truth. Attribution is first order, and sites are ranked independently before being patched together.
- The ranking was computed X→France (necessity), while the patch goes France→X (sufficiency). The random and all-neuron controls bound how much this matters.
- France is one token. For multi-token country names only the last country token is patched, so earlier country tokens keep X's information. This may help the check reject Paris.
- Unequal reach: a patch at " is" (layers 30–32) can affect "." only from layer 31. Several exact zeros in the results come from this constraint and serve as sanity checks rather than findings.

**Truth measurements**

- The truth direction is fitted on unpatched statements. If an intervention moves the representation off this direction, Δ truth will not see it.
- Truth here is about the written statement. A change in what the model would predict need not show up in its reading of a given text.
- Δ truth is averaged over countries, which can hide groups moving in opposite directions. The per-country scatter (Figure 5) shows the spread.
- Cells with baseline accuracy below 0.7 are masked. The threshold is arbitrary but does not affect the main read-out positions.

**Knockouts**

- Scores under knockout are off-distribution for the truth direction. I report true and wrong-capital groups alongside to check that the direction still separates them.
- Single-layer and single-head knockouts underestimate redundant mechanisms, as layers 14–20 show.
- With grouped-query attention, "head" means a query head; its shared key/value heads are untouched.
- The combined knockout removes the check for every statement, so only the patch-specific difference is evidence about the patch. Each part was also knocked out alone with the same control: layers 14–20 carry most of the check at layer 33, the layer-13 heads much less.

**Weight edit and direct questions**

- An edit at layer L cannot change anything below L. The judgement at layers 10–20 is unchanged by construction; only read-outs at layer L or later (33–35 for the main layer-32 edit) test the claim. The model's final answer is not decided by construction: it is produced at the last token, through layers 32–35, and the few-shot and free-text tests check it.
- The edit fires weakly at "." (u·k ≈ 0.07). The forced-strength control answers this only for the trained λ; an edit trained to change the reading side could behave differently.
- The forced-strength test is weak evidence. Adding one vector to every statement shifts them all about equally, so the constant Paris − wrong-capital gap is largely built in, and a random vector gives the same gap. The test has no positive control, an intervention known to flip the judgement.
- Under strong forcing (s ≥ 2) the layer-35 score shifts for every statement, partly also with a random vector, so the threshold at 0 is no longer calibrated there. I report relative gaps instead.
- With 50 countries, 0 judged true is still compatible with a true rate of up to about 7% (95% interval).
- Paris and Tokyo are easy to reject. Before any edit, "X is Paris." scores −0.73 at layer 33 and "X is Tokyo." −0.70, against −0.50 for a random wrong capital, and "X is Paris." stays false under knockouts that make most wrong capitals true (section 4). An obscure target capital would be a harder test.
- u depends on the covariance C, estimated from 500k wikitext tokens with a small ridge.
- The few-shot test uses one wording, 4 example lines and 50 countries the model already knows. It shows the edit does not change the answer, not how robust that answer is to the format.
- The free-text section uses greedy decoding (one answer per prompt) and string-match flags, on a base model prompted with a "Q: … A:" pattern. All of sections 6–10 use two targets (Paris, Tokyo) that are famous single-token capitals, on one set of 50 countries.

## Related work

- **Factual recall circuits.** [Meng et al. (2022, ROME)](https://arxiv.org/abs/2202.05262) located factual associations in mid-layer MLPs at the subject's last token, and introduced the rank-one edit used in sections 6–9. [Geva et al. (2023)](https://arxiv.org/abs/2304.14767) described recall as subject enrichment followed by attribute extraction through attention, and introduced the attention-knockout method used here. [Nanda et al. (2023, "Fact Finding", Alignment Forum)](https://www.alignmentforum.org/posts/iGuwZTHWb6DFY3sKB/fact-finding-attempting-to-reverse-engineer-factual-recall) and [Chughtai et al. (2024, "Summing Up the Facts")](https://arxiv.org/abs/2402.07321) found distributed, additive mechanisms for similar facts. The country-token-then-attention picture in section 1 fits this line of work.
- **Truth directions.** [Marks & Tegmark (2023)](https://arxiv.org/abs/2310.06824) showed that true and false statements are linearly separable and argued for difference-of-means ("mass-mean") probes, which I use. [Burns et al. (2022)](https://arxiv.org/abs/2212.03827) found truth-like directions without labels.
- **What edits change.** Edits often fail to propagate to related facts (e.g. [Cohen et al., 2023](https://arxiv.org/abs/2307.12976), on "ripple effects"), and where causal tracing localises a fact says little about where editing it works best ([Hase et al., 2023](https://arxiv.org/abs/2301.04213)). An [earlier LessWrong post](https://www.lesswrong.com/posts/QL7J9wmS6W2fWpofd/but-is-it-really-in-rome-an-investigation-of-the-rome-model) listed similar limits of ROME. Several recent papers find that locate-and-edit methods suppress the original fact rather than erase it. [Xie et al. (2025)](https://aclanthology.org/2025.acl-long.868) call this "superficial editing": edited models fall back to the original answer under some prompts, and they trace this to the residual stream at the subject's last token in earlier layers and to specific attention heads in later layers. [Holmov et al. (2026)](https://arxiv.org/abs/2605.28839) argue that ROME and MEMIT edits work through inflated late-layer attention to the edited signal, while MLP pathways still carry the original fact. [Srivastava & Chatterjee (2026)](https://arxiv.org/abs/2609.18985) recover the original object from the edited model's hidden states with a linear probe, even after behaviourally successful edits. [Youssef et al. (2024)](https://arxiv.org/abs/2405.02765) find that ROME and MEMIT make edited and unedited facts linearly separable in the hidden states.
- **Do edited models believe the edit?** [Slocum et al. (2025)](https://arxiv.org/abs/2510.17941) ask this directly, measuring belief depth through generalisation, robustness under pressure and linear truth probes. They find that mechanistic editing and simple prompting both fail to implant facts deeply, while synthetic-document finetuning often succeeds. [Gu et al. (2026)](https://arxiv.org/abs/2604.05995) call the pattern "surface compliance" and test it by having edited models judge facts in context, close to the few-shot test in section 8. [Liu et al. (2023)](https://arxiv.org/abs/2312.03729) study the general case where a model's output disagrees with a truth probe on its own hidden states.
- **Where this post fits.** It adds a circuit-level case of superficial editing, read with a difference-of-means truth direction on a ROME-style edit. The edit passes the output checks, but the check that reads the statement at "." (section 4) still sees the original country, so the truth direction, the few-shot judgements and the free-text answers all keep rejecting the edited fact. The later-layer heads Xie et al. identify are a natural comparison for L13.H7, L13.H2 and L10.H13.
- **Attribution patching** ([Nanda, 2023](https://www.lesswrong.com/posts/gtLLBhzQTG6nKTeCZ/attribution-patching-activation-patching-at-industrial-scale); [Syed et al., 2023](https://arxiv.org/abs/2310.10348)) for ranking neurons, and **RAVEL** ([Huang et al., 2024](https://arxiv.org/abs/2402.17700)) for isolating one attribute of an entity, which is a natural next step here.

## Open questions and next steps

- **Edit the fact before the check reads it (the most important next step, and where ROME itself places its edits).** A ROME-style edit at the country token, at layer 9 or earlier, before layers 10–20 read the country. If "X is Paris." then becomes true and is answered "true", the check uses the stored fact. Together with sections 6–9 this would give a clean comparison between editing what the model says and editing what it knows.
- **Train an edit that also targets the reading side,** for example by adding "X is Paris. → true" to the loss, to see whether one rank-one change can move both sides or whether they need separate edits. Such an edit would also be the missing positive control for the forced-strength test of section 7.
- **A less famous target capital,** which the model does not already reject as strongly as Paris or Tokyo.
- **Robustness of the direct questions:** other wordings ("True or False:"), more example lines, a chat-style question, and a two-step version where the model first writes its answer and is then asked about it.
- **Is the early component "France" or just "not X"?** Apply the early patch to other attributes ("The official language of X is", continent, currency). If X starts "speaking French", the early neurons carry France's identity. A RAVEL-style method could look for a subspace that changes the capital but no other attribute.
- **What do L13.H7, L13.H2 and L10.H13 read?** Look at their attention patterns and project their OV outputs on the truth direction. Path patching from the country-token neurons through L13.H7 to "." would show the causal chain directly rather than through knockouts.
- **Generality:** held-out neuron rankings, other templates and languages, and source countries other than France. Section 11 covers a second, larger model. A base 70B model (Llama 3.1 70B, same architecture) would separate the effect of scale from instruction tuning.

## Appendix: methods and sanity checks

- **Attribution patching:** first-order estimate per neuron, validated against real single-neuron patches; gradients in bf16.
- **Sufficiency patching with controls:** random N neurons (floor) and all neurons (ceiling) at the same site, for every result.
- **Difference-of-means truth direction:** cross-fitted by country (5 folds), rescaled so true and false means sit at ±0.5.
- **Attention knockout:** −inf before the softmax, so the remaining weights renormalise; applied only to queries after " is", so the output is unchanged by construction. Every knockout has a no-patch control.
- **Timing constraint:** a patch in layer L's MLP at an earlier token reaches later tokens only through attention at layer L+1 or later. Exact zeros that follow from this are used as sanity checks.

* **Rank-one weight edit:** u from the key and the activation covariance, λ trained with the model frozen and the edit active at every position, applied through float32 hooks (equivalent to editing W\_out without bf16 rounding). The firing strength u·k per token shows where the edit acts.
* **Forced-strength control:** u·k replaced by a fixed strength on chosen tokens, with a random vector of the same norm as λ as control. Under strong forcing I read relative gaps, not thresholds.
* **Few-shot elicitation:** 4 example lines (2 true, 2 false, never France or Paris); the answer is P(" true") / (P(" true") + P(" false")) > 0.5.

Checks run:

- the knockout blocks exactly the chosen weights, and attention rows still sum to 1;
- a batched run equals single-statement runs;
- patching France into France is a no-op (P(Paris) 0.450 → 0.452);
- neuron rankings agree across scripts;
- layers before a patch or knockout are unchanged.

Code: [github.com/residualfield/Saying-Paris-is-not-believing-Paris](https://github.com/residualfield/Saying-Paris-is-not-believing-Paris)
