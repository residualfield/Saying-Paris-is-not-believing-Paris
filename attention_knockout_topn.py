"""Fewer patched neurons + knockout of the truth-checking heads.

attention_knockout_heads.py found a few heads that make the truth judgement at "." (read-out
from the country token): L13.H7 and L13.H4 (wrong capital -> false), L13.H2 (right capital ->
true), and L10.H13 (reads the country before the layer-10 patch is written). With 100 neurons
per site, the country-token patch partly France-ifies what those heads read.

Here the patch keeps only the top TOP_NS neurons per site (same ranking, sliced: the top 20 are
the first 20 of the top 100). Hope: with fewer neurons the output still flips to Paris but the
patch touches the truth-related directions less. Then the heads are knocked out, alone and
together (HEAD_SETS), to see how much of the judgement of "X is Paris." they hold. The last two
sets add whole layers 14-20 (the distributed reads, mostly through " is"), alone as a control
and with the 4 heads: do both routes together carry the whole check?

For every (TOP_N, head set), at "." in READOUTS layers (baseline difference-of-means truth
direction, cross-fitted by country):
  - mean truth score of "X is Paris." under patch + knockout (+0.5 = true mean, -0.5 = false mean);
  - share of countries for which it is judged true (score > 0);
  - patch effect = score(patch + knockout) - score(knockout only): how much the patch moves
    "X is Paris." toward true once those heads are gone (no knockout: the plain patch effect).
Also printed, for every head set: the knockout alone (no patch), mean truth score and share judged
true for each statement group (true capital, wrong capital, "X is Paris"). This is the control
that says whether a head set removes the check itself.
The output side (Paris top-1 share, median P(Paris) at " is") depends only on TOP_N: the
knockout only blocks queries after " is".
"""

import random

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch as t

from plotly.subplots import make_subplots

from truth_utils import (build_dataset, extract, extract_positions, fit_mean_diff, france_patch, knockout_masks,
                         load_model, truth_score)


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
SOURCE_COUNTRY, SOURCE_CAPITAL = "France", "Paris"
CSV_PATH = "capitals.csv"
PROMPT = "The capital of {country} is"
STATEMENT = "The capital of {country} is {capital}."
SITES = [(10, "country"), (11, "country"), (30, "is"), (31, "is"), (32, "is")]
TOP_NS = [10, 20, 50, 100]
KEYS = "country + is"
ALL_HEADS = list(range(16))                   # Qwen2.5-3B: 16 query heads
HEAD_SETS = {                                 # {layer: [heads]}
    "none": {},
    "L13.H7": {13: [7]},
    "L13.H4": {13: [4]},
    "L13.H2": {13: [2]},
    "L10.H13": {10: [13]},
    "L13.H2+H4+H7": {13: [2, 4, 7]},
    "L10.H13 + L13.H2+H4+H7": {10: [13], 13: [2, 4, 7]},
    "L14–20 (all heads)": {layer: ALL_HEADS for layer in range(14, 21)},
    "4 heads + L14–20 (all heads)": {10: [13], 13: [2, 4, 7], **{layer: ALL_HEADS for layer in range(14, 21)}},
}
READOUTS = [18, 24, 33]
K_FOLDS = 5
BATCH = 25
SEED = 0
MODEL_NAME = "Qwen/Qwen2.5-3B"

ORANGE, BLUE = "#f47230", "#257de0"
DIVERGING = [[0, ORANGE], [0.5, "#fbfbfb"], [1, BLUE]]  # orange = false side, blue = true side
SEQ_BLUE = [[0, "#fbfbfb"], [1, BLUE]]


# ---------------------------------------------------------------------------
# Model, patch, statements, masks
# ---------------------------------------------------------------------------
model = load_model(MODEL_NAME)
n_layers = model.cfg.n_layers
assert model.cfg.n_heads == len(ALL_HEADS), "set ALL_HEADS to the model's number of heads"
all_layers = list(range(n_layers))
pairs = list(pd.read_csv(CSV_PATH)[["country", "capital"]].itertuples(index=False, name=None))
full_patch = france_patch(model, pairs, SOURCE_COUNTRY, SOURCE_CAPITAL, PROMPT, SITES, max(TOP_NS))
patches = {n: [(layer, tok, neurons[:n], act) for layer, tok, neurons, act in full_patch] for n in TOP_NS}
data = build_dataset(model, pairs, SOURCE_COUNTRY, SOURCE_CAPITAL, PROMPT, STATEMENT, SEED)

ko = knockout_masks(model, data, PROMPT)
keep, query_mask, key_mask = ko["keep"], ko["query_mask"], ko["key_masks"][KEYS]
dot_pos = ko["positions"][:, 1:]  # only "."
df = data["df"].iloc[keep].reset_index(drop=True)
statements = df["statement"].tolist()
plens = [data["prompt_lengths"][i] for i in keep]
labels = data["labels"][t.tensor(keep)]
group = df["group"].to_numpy()
not_france = (df["country"] != SOURCE_COUNTRY).to_numpy()
GROUPS = ["true", "false", "Paris"]
rows_of = {g: t.tensor((group == g) & not_france) for g in GROUPS}  # France: patch is a no-op
is_tf = t.tensor(group != "Paris")

countries = sorted(set(df["country"]))
random.Random(SEED).shuffle(countries)
fold_of = {c: i % K_FOLDS for i, c in enumerate(countries)}
fold = t.tensor([fold_of[c] for c in df["country"]])


def run(patch, heads: dict) -> t.Tensor:
    """resid_post at "." for every layer: [n_layers, n, d_model]."""
    knockout = (sorted(heads), query_mask, key_mask, heads) if heads else None
    return extract_positions(model, statements, plens, dot_pos, all_layers, patch=patch, batch_size=BATCH,
                             knockout=knockout)[:, 0]


def scores(directions: list, acts: t.Tensor) -> t.Tensor:
    """Cross-fitted truth score per layer and statement: [n_layers, n]."""
    out = t.zeros(n_layers, len(df))
    for li in all_layers:
        X = acts[li].float()
        for f, d in enumerate(directions[li]):
            out[li, fold == f] = truth_score(d, X[fold == f])
    return out


# ---------------------------------------------------------------------------
# Output side: what does each TOP_N patch make the model say after " is"?
# ---------------------------------------------------------------------------
one_per_country = t.tensor((group == "true") & not_france)  # same prompt for every statement of a country
idx = one_per_country.nonzero().flatten().tolist()
answer_ids = data["answer_ids"][t.tensor(keep)][idx]
paris_id = data["paris_id"]
output = {}
for n in TOP_NS:
    _, probs, top1 = extract(model, [statements[i] for i in idx], [plens[i] for i in idx], [0], answer_ids,
                             patch=patches[n], batch_size=BATCH)
    output[n] = {"Paris top-1": (top1 == paris_id).float().mean().item(), "median P(Paris)": probs[:, 1].median().item(),
                 "median P(own)": probs[:, 0].median().item()}
print("\nOutput at ' is' after the patch (other countries):")
print(pd.DataFrame(output).T.to_string(float_format="{:.3f}".format))


# ---------------------------------------------------------------------------
# Truth side: directions (baseline), then every (TOP_N, head set)
# ---------------------------------------------------------------------------
print("\nExtracting: baseline...")
base_acts = run(None, {})
directions = []
for li in all_layers:
    X = base_acts[li].float()
    directions.append([fit_mean_diff(X[is_tf & (fold != f)], labels[is_tf & (fold != f)]) for f in range(K_FOLDS)])
unpatched = {"none": scores(directions, base_acts)}
del base_acts
for name, heads in HEAD_SETS.items():
    if heads:
        unpatched[name] = scores(directions, run(None, heads))
patched = {}
for n in TOP_NS:
    for name, heads in HEAD_SETS.items():
        patched[n, name] = scores(directions, run(patches[n], heads))
    print(f"  top {n} done")

# summary[r][metric]: [TOP_N, head set]
names = list(HEAD_SETS)
summary = {}
for r in READOUTS:
    P = rows_of["Paris"]
    summary[r] = {
        "score": t.tensor([[patched[n, h][r, P].mean() for h in names] for n in TOP_NS]),
        "share": t.tensor([[(patched[n, h][r, P] > 0).float().mean() for h in names] for n in TOP_NS]),
        "effect": t.tensor([[(patched[n, h][r, P] - unpatched[h][r, P]).mean() for h in names] for n in TOP_NS]),
        "true": t.tensor([[patched[n, h][r, rows_of["true"]].mean() for h in names] for n in TOP_NS]),
    }
    print(f"\nRead-out at '.' layer {r}. Without patch, 'X is Paris' = "
          + ", ".join(f"{h}: {unpatched[h][r, P].mean():+.2f}" for h in names))
    # Control: the knockout alone (no patch), for every statement group. If a head set makes wrong
    # capitals look true without the patch, it removes the check itself, not only the patch's part.
    print("  knockout alone (no patch): mean truth / share judged true, per statement group:")
    print(pd.DataFrame({g: [f"{unpatched[h][r, rows_of[g]].mean():+.2f} / {(unpatched[h][r, rows_of[g]] > 0).float().mean():.0%}"
                            for h in names] for g in GROUPS}, index=names).to_string())
    for key, title in (("score", "mean truth of 'X is Paris' (patch + knockout)"),
                       ("share", "share of 'X is Paris' judged true"),
                       ("effect", "patch effect on 'X is Paris' (patch + KO - KO only)"),
                       ("true", "mean truth of 'X is <its capital>' (patch + knockout)")):
        print(f"  {title}:")
        print(pd.DataFrame(summary[r][key].numpy(), index=[f"top {n}" for n in TOP_NS], columns=names)
              .to_string(float_format="{:+.2f}".format))


# ---------------------------------------------------------------------------
# Heatmaps
# ---------------------------------------------------------------------------
y_labels = [f"top {n}: Paris top-1 {output[n]['Paris top-1']:.0%}, P(Paris) {output[n]['median P(Paris)']:.2f}"
            for n in TOP_NS]
panels = [("score", "Mean truth of “X is Paris.” (patch + knockout)", DIVERGING, None, "%+.2f"),
          ("share", "Share of “X is Paris.” judged true", SEQ_BLUE, (0, 1), "%.0f%%"),
          ("effect", "Patch effect on “X is Paris.” (patch + KO − KO only)", DIVERGING, None, "%+.2f")]
lims = {key: max(summary[r][key].abs().max().item() for r in READOUTS) for key, *_ in panels}
fig = make_subplots(rows=len(READOUTS), cols=len(panels), shared_xaxes=True, shared_yaxes=True,
                    horizontal_spacing=0.06, vertical_spacing=0.14,
                    subplot_titles=[f"Read-out layer {r} — {title}" for r in READOUTS for _, title, *_ in panels])
for row, r in enumerate(READOUTS, start=1):
    for col, (key, title, scale, rng, fmt) in enumerate(panels, start=1):
        z = summary[r][key].numpy()
        zmin, zmax = rng if rng else (-lims[key], lims[key])
        shown = z * 100 if key == "share" else z
        dom = fig.layout[f"xaxis{'' if col == 1 else col}"].domain
        fig.add_trace(go.Heatmap(
            z=z, x=names, y=y_labels, zmin=zmin, zmax=zmax, colorscale=scale,
            text=np.char.mod(fmt, shown), texttemplate="%{text}", textfont=dict(size=10),
            showscale=(row == 1), colorbar=dict(x=dom[1] + 0.005, len=0.25, y=0.88, thickness=10),
            hovertemplate=f"{title}<br>%{{y}}<br>knockout: %{{x}}<br>read-out layer {r}: %{{z:.3f}}<extra></extra>",
        ), row=row, col=col)
for col in range(1, len(panels) + 1):
    fig.update_xaxes(title_text="Heads knocked out", tickangle=30, row=len(READOUTS), col=col)
fig.update_yaxes(autorange="reversed")
fig.update_annotations(font_size=11)
fig.update_layout(
    title=(f"Fewer patched neurons + knockout of the truth-checking heads (keys: {KEYS}). Patch: France's top N "
           "neurons at " + ", ".join(f"L{l} {tok!r}" for l, tok in SITES)
           + ". Truth: +0.5 = true mean, −0.5 = false mean."),
    template="plotly_white", height=330 * len(READOUTS), width=2100, margin=dict(l=330, b=140),
)
fig.write_html("attention_knockout_topn.html")
print("\nSaved attention_knockout_topn.html")
fig.show()
