"""Truth direction at every layer and token, and how much the France patch moves it.

Same statements and patch as truth_geometry_patched.py / truth_vs_output.py (truth_utils.py).
For every layer (0-35) and every token slot from the capital onwards, a truth direction is
fitted on the baseline true/false statements, cross-fitted by country (K_FOLDS folds), with
two methods:
  - "mean_diff": difference of the class means (mass-mean probe, "The Geometry of Truth");
  - "pca2":      the same difference of means, restricted to the top-2 PCA plane (the
                 plane of the PCA scatter plots).
Truth score = projection rescaled so the true mean is +0.5 and the false mean -0.5.

Heatmaps (layer x token slot), one column per method:
  1. baseline accuracy of the direction (score > 0 = true), on held-out countries;
  2. mean delta truth (patched - baseline) of "X is <its capital>." (negative = less true);
  3. mean delta truth of "X is Paris." (positive = more true).
Δ cells where the direction's accuracy is below ACC_MIN are left blank: there is no truth
direction there, the false-true gap used for rescaling is ~0, and the Δ is noise.

Slots before the capital (the country and " is") are left out: up to " is", a true and a
false statement about the same country are the same text, so the activations are identical
and there is no truth to read. Slots: the capital's first token, its last token (the same
token for one-token capitals), and the final ".".
"""

import random

import pandas as pd
import plotly.graph_objects as go
import torch as t

from torch import Tensor
from plotly.subplots import make_subplots

from truth_utils import (build_dataset, extract_positions, fit_mean_diff, fit_pca_mean_diff, france_patch,
                         load_model, truth_score)


# ---------------------------------------------------------------------------
# Parameters (same as truth_geometry_patched.py)
# ---------------------------------------------------------------------------
SOURCE_COUNTRY, SOURCE_CAPITAL = "France", "Paris"
CSV_PATH = "capitals.csv"
PROMPT = "The capital of {country} is"
STATEMENT = "The capital of {country} is {capital}."
SITES = [(10, "country"), (11, "country"), (30, "is"), (31, "is"), (32, "is")]
TOP_N = 100
K_FOLDS = 5
BATCH = 25
SEED = 0
MODEL_NAME = "Qwen/Qwen2.5-3B"
METHODS = {"mean_diff": "Difference of means", "pca2": "Difference of means in the top-2 PCA plane"}
SLOTS = ["capital (first token)", "capital (last token)", "."]
ACC_MIN = 0.7  # Δ cells are hidden where the baseline direction's held-out accuracy is below this

BLUE, ORANGE = "#257de0", "#f47230"
DIVERGING = [[0, ORANGE], [0.5, "#fbfbfb"], [1, BLUE]]   # orange = less true, blue = more true
SEQ_BLUE = [[0, "#fbfbfb"], [1, BLUE]]


# ---------------------------------------------------------------------------
# Model, patch, statements
# ---------------------------------------------------------------------------
model = load_model(MODEL_NAME)
layers = list(range(model.cfg.n_layers))
pairs = list(pd.read_csv(CSV_PATH)[["country", "capital"]].itertuples(index=False, name=None))
patch = france_patch(model, pairs, SOURCE_COUNTRY, SOURCE_CAPITAL, PROMPT, SITES, TOP_N)
data = build_dataset(model, pairs, SOURCE_COUNTRY, SOURCE_CAPITAL, PROMPT, STATEMENT, SEED)

# Token positions of each slot. The statement must end with a separate "." token
# ("Washington, D.C." ends in a merged ".." token): other statements are dropped.
statements, plens = data["statements"], data["prompt_lengths"]
keep, positions = [], []
for i, (s, L) in enumerate(zip(statements, plens)):
    toks = model.to_tokens(s)[0]
    n_tok = len(toks)
    if model.to_string(toks[-1]) != ".":
        continue
    keep.append(i)
    positions.append([L, n_tok - 2, n_tok - 1])  # capital first, capital last, "."
dropped = [statements[i] for i in range(len(statements)) if i not in set(keep)]
if dropped:
    print(f"Dropped {len(dropped)} statements whose last token isn't '.': {dropped}")
keep_t = t.tensor(keep)
df = data["df"].iloc[keep].reset_index(drop=True)
statements = [statements[i] for i in keep]
plens = [plens[i] for i in keep]
positions = t.tensor(positions)
group = df["group"].to_numpy()
labels = data["labels"][keep_t]
is_tf = t.tensor(group != "Paris")
is_true = t.tensor(group == "true") & t.tensor((df["country"] != SOURCE_COUNTRY).values)  # France: patch is a no-op
is_paris = t.tensor(group == "Paris")

print(f"Extracting resid_post at {len(SLOTS)} slots x {len(layers)} layers for {len(statements)} statements "
      "(baseline and patched)...")
base = extract_positions(model, statements, plens, positions, layers, batch_size=BATCH)
patched = extract_positions(model, statements, plens, positions, layers, patch=patch, batch_size=BATCH)


# ---------------------------------------------------------------------------
# Cross-fitted truth scores per (layer, slot, method)
# ---------------------------------------------------------------------------
countries = sorted(set(df["country"]))
random.Random(SEED).shuffle(countries)
fold_of = {c: i % K_FOLDS for i, c in enumerate(countries)}
fold = t.tensor([fold_of[c] for c in df["country"]])
FIT = {"mean_diff": fit_mean_diff, "pca2": fit_pca_mean_diff}

n_l, n_s = len(layers), len(SLOTS)
acc = {m: t.zeros(n_s, n_l) for m in METHODS}
d_own = {m: t.zeros(n_s, n_l) for m in METHODS}
d_paris = {m: t.zeros(n_s, n_l) for m in METHODS}
for li in range(n_l):
    for si in range(n_s):
        B, P = base[li, si].float(), patched[li, si].float()
        for m in METHODS:
            sb, sp = t.zeros(len(df)), t.zeros(len(df))
            for f in range(K_FOLDS):
                fit_rows = is_tf & (fold != f)
                direction = FIT[m](B[fit_rows], labels[fit_rows])
                rows = fold == f
                sb[rows], sp[rows] = truth_score(direction, B[rows]), truth_score(direction, P[rows])
            acc[m][si, li] = ((sb[is_tf] > 0).long() == labels[is_tf]).float().mean()
            d_own[m][si, li] = (sp - sb)[is_true].mean()
            d_paris[m][si, li] = (sp - sb)[is_paris].mean()
    print(f"  layer {li:2d}: " + "; ".join(
        f"{m} acc {acc[m][:, li].max():.2f}, Δ own {d_own[m][-1, li]:+.3f}, Δ Paris {d_paris[m][-1, li]:+.3f} (at '.')"
        for m in METHODS))


# ---------------------------------------------------------------------------
# Heatmaps (Δ masked where the direction doesn't separate true from false)
# ---------------------------------------------------------------------------
for m in METHODS:
    unreliable = acc[m] < ACC_MIN
    d_own[m][unreliable] = float("nan")
    d_paris[m][unreliable] = float("nan")
    print(f"{m}: {unreliable.sum().item()} of {unreliable.numel()} cells masked (accuracy < {ACC_MIN})")
lim = max(max(d_own[m].abs().nan_to_num(0).max().item(), d_paris[m].abs().nan_to_num(0).max().item())
          for m in METHODS)
lim = max(lim, 1e-3)


def cell_text(z: Tensor) -> list[list[str]]:
    return [["" if v != v else f"{v:.2f}" for v in row] for row in z.tolist()]  # v != v: NaN

site_text = ", ".join(f"L{l} {tok!r}" for l, tok in SITES)
row_titles = ["Baseline accuracy (held-out countries)",
              "Mean Δ truth, “X is ⟨its capital⟩.”  (negative = judged less true)",
              f"Mean Δ truth, “X is {SOURCE_CAPITAL}.”  (positive = judged more true)"]
fig = make_subplots(rows=3, cols=len(METHODS), shared_xaxes=True, shared_yaxes=True,
                    horizontal_spacing=0.04, vertical_spacing=0.08,
                    subplot_titles=[f"{METHODS[m]} — {rt}" for rt in row_titles for m in METHODS])
for c, m in enumerate(METHODS, start=1):
    for r, (z, scale, zmin, zmax, fmt, cb) in enumerate((
        (acc[m], SEQ_BLUE, 0.5, 1.0, ".2f", dict(title="accuracy", y=0.85, len=0.28)),
        (d_own[m], DIVERGING, -lim, lim, "+.3f", dict(title="Δ truth", y=0.38, len=0.6)),
        (d_paris[m], DIVERGING, -lim, lim, "+.3f", None),
    ), start=1):
        fig.add_trace(go.Heatmap(
            z=z.numpy(), x=layers, y=SLOTS, zmin=zmin, zmax=zmax, colorscale=scale,
            text=cell_text(z), texttemplate="%{text}", textfont=dict(size=7), hoverongaps=False,
            showscale=(c == len(METHODS) and cb is not None), colorbar=cb,
            hovertemplate=f"{METHODS[m]}<br>layer %{{x}}, token %{{y}}: %{{z:{fmt}}}<extra></extra>",
        ), row=r, col=c)
for c in range(1, len(METHODS) + 1):
    fig.update_xaxes(title_text="Layer", dtick=2, row=3, col=c)
for layer, tok in SITES:  # mark the patched layers
    for c in range(1, len(METHODS) + 1):
        for r in (1, 2, 3):
            fig.add_vline(x=layer, line=dict(color="#3c4043", width=1, dash="dot"), row=r, col=c)
fig.update_yaxes(autorange="reversed")
fig.update_annotations(font_size=11)
fig.update_layout(
    title=(f"Truth direction by layer and token, cross-fitted by country. Δ = patched − baseline, on the baseline "
           f"direction; 1 = a full false↔true gap; blank = accuracy < {ACC_MIN}. Patch: {SOURCE_COUNTRY}'s top {TOP_N} neurons at {site_text} "
           "(dotted lines)."),
    template="plotly_white", height=900, width=1900,
)
fig.write_html("truth_by_token.html")
print("\nSaved truth_by_token.html")
fig.show()
