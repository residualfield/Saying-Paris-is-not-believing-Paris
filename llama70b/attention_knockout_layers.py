"""Single-layer attention knockout: at which layer do the capital tokens and "." read the country?

Follow-up of attention_knockout.py (same statements, patch, truth direction and knockout). There
the knockout covered a range of layers; here ONE layer at a time (KO_LAYERS), to see where
blocking the reads of the country changes the judgement of the statement.

For every knocked-out layer l and every read-out layer r, the truth score at "." (baseline
difference-of-means direction, cross-fitted by country) is compared with the same run without
knockout:
  Δ = score(knockout at l) - score(no knockout),   with or without the France patch.
Read-out layers r <= l are 0 by construction (layer l's attention writes into resid_post l, so
r = l can already change; r < l can't).

Heatmap panels (rows = keys blocked: "country", "country + is"):
  1. "X is Paris.", patched run           (positive = judged more true)
  2. "X is Paris.", no patch              (control: what the knockout does on its own)
  3. patch-specific effect = 1 - 2        (the test: does blocking this layer free the patch?)
  4. "X is <a wrong capital>.", no patch  (does this layer's read make wrong statements false?)
  5. "X is <its capital>.", no patch      (... and true ones true?)
Read-out layers where the baseline direction's accuracy is below ACC_MIN are left blank.
"""

import random

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch as t

from plotly.subplots import make_subplots

from common import EARLY_SITES, LATE_SITES, MODEL_NAME, N_LAYERS, PROMPT, STATEMENT, cfg, layer
from truth_utils import (build_dataset, extract_positions, fit_mean_diff, france_patch, knockout_masks,
                         load_model, truth_score)


# ---------------------------------------------------------------------------
# Parameters (same as attention_knockout.py)
# ---------------------------------------------------------------------------
SOURCE_COUNTRY, SOURCE_CAPITAL = "France", "Paris"
CSV_PATH = "capitals.csv"
SITES = EARLY_SITES + LATE_SITES  # the "five-site patch": chosen at checkpoint 1 (llama_config.json)
TOP_N = 100
KO_LAYERS = cfg("ko_single_layers", list(range(layer(10), layer(26))))  # one knockout run per layer (Qwen: 10-25)
KEY_SETS = ["country", "country + is"]
READOUT_LAYER = cfg("late_readout", layer(33))  # for the summary table
ACC_MIN = 0.7
K_FOLDS = 5
BATCH = 25
SEED = 0

ORANGE, BLUE = "#f47230", "#257de0"
DIVERGING = [[0, ORANGE], [0.5, "#fbfbfb"], [1, BLUE]]  # orange = less true, blue = more true


# ---------------------------------------------------------------------------
# Model, patch, statements, masks
# ---------------------------------------------------------------------------
model = load_model(MODEL_NAME)
n_layers = model.cfg.n_layers
all_layers = list(range(n_layers))
pairs = list(pd.read_csv(CSV_PATH)[["country", "capital"]].itertuples(index=False, name=None))
patch = france_patch(model, pairs, SOURCE_COUNTRY, SOURCE_CAPITAL, PROMPT, SITES, TOP_N)
data = build_dataset(model, pairs, SOURCE_COUNTRY, SOURCE_CAPITAL, PROMPT, STATEMENT, SEED)

ko = knockout_masks(model, data, PROMPT)
keep, query_mask, key_masks = ko["keep"], ko["query_mask"], ko["key_masks"]
dot_pos = ko["positions"][:, 1:]  # only "."
df = data["df"].iloc[keep].reset_index(drop=True)
statements = df["statement"].tolist()
plens = [data["prompt_lengths"][i] for i in keep]
labels = data["labels"][t.tensor(keep)]
group = df["group"].to_numpy()
not_france = (df["country"] != SOURCE_COUNTRY).to_numpy()
rows_of = {g: t.tensor((group == g) & not_france) for g in ("true", "false", "Paris")}  # France: patch is a no-op
is_tf = t.tensor(group != "Paris")

countries = sorted(set(df["country"]))
random.Random(SEED).shuffle(countries)
fold_of = {c: i % K_FOLDS for i, c in enumerate(countries)}
fold = t.tensor([fold_of[c] for c in df["country"]])


def run(use_patch: bool, ko_layer: int | None = None, keys: str | None = None) -> t.Tensor:
    """resid_post at "." for every layer: [n_layers, n, d_model]."""
    knockout = None if ko_layer is None else ([ko_layer], query_mask, key_masks[keys])
    return extract_positions(model, statements, plens, dot_pos, all_layers, patch=patch if use_patch else None,
                             batch_size=BATCH, knockout=knockout)[:, 0]


def scores(directions: list, acts: t.Tensor) -> t.Tensor:
    """Cross-fitted truth score per layer and statement: [n_layers, n]."""
    out = t.zeros(n_layers, len(df))
    for li in all_layers:
        X = acts[li].float()
        for f, d in enumerate(directions[li]):
            out[li, fold == f] = truth_score(d, X[fold == f])
    return out


# ---------------------------------------------------------------------------
# Directions (baseline run) and the runs without knockout
# ---------------------------------------------------------------------------
print("Extracting: baseline, patched...")
base_acts = run(False)
directions = []
for li in all_layers:
    X = base_acts[li].float()
    directions.append([fit_mean_diff(X[is_tf & (fold != f)], labels[is_tf & (fold != f)]) for f in range(K_FOLDS)])
ref = {False: scores(directions, base_acts), True: scores(directions, run(True))}  # [layer, n]
del base_acts
acc = ((ref[False][:, is_tf] > 0).long() == labels[is_tf]).float().mean(-1)  # [layer]
reliable = acc >= ACC_MIN
print(f"Baseline accuracy at '.' >= {ACC_MIN} at layers {reliable.nonzero().flatten().tolist()}")


# ---------------------------------------------------------------------------
# Single-layer knockouts
# ---------------------------------------------------------------------------
delta = {}  # (keys, patched) -> [ko_layer, readout_layer, n]
share_true = {}  # (keys, patched) -> [ko_layer] share of "X is Paris" judged true at READOUT_LAYER
for k in KEY_SETS:
    for use_patch in (False, True):
        d, s = [], []
        for l in KO_LAYERS:
            sc = scores(directions, run(use_patch, l, k))
            d.append(sc - ref[use_patch])
            s.append((sc[READOUT_LAYER, rows_of["Paris"]] > 0).float().mean())
        delta[k, use_patch], share_true[k, use_patch] = t.stack(d), t.stack(s)
        print(f"  {k:13s} {'patched' if use_patch else 'no patch':8s} done")

print(f"\nΔ truth at '.' layer {READOUT_LAYER}, single-layer knockout (no-knockout reference: "
      f"'X is Paris' patched {ref[True][READOUT_LAYER, rows_of['Paris']].mean():+.2f}, "
      f"no patch {ref[False][READOUT_LAYER, rows_of['Paris']].mean():+.2f})")
table = {}
for k in KEY_SETS:
    p, u = delta[k, True][:, READOUT_LAYER], delta[k, False][:, READOUT_LAYER]
    table[f"[{k}] Paris patched"] = p[:, rows_of["Paris"]].mean(-1)
    table[f"[{k}] Paris no patch"] = u[:, rows_of["Paris"]].mean(-1)
    table[f"[{k}] patch-specific"] = table[f"[{k}] Paris patched"] - table[f"[{k}] Paris no patch"]
    table[f"[{k}] wrong no patch"] = u[:, rows_of["false"]].mean(-1)
    table[f"[{k}] share Paris true (patched)"] = share_true[k, True]
with pd.option_context("display.width", 250, "display.max_columns", 20, "display.float_format", "{:+.3f}".format):
    print(pd.DataFrame({c: v.numpy() for c, v in table.items()}, index=[f"KO L{l}" for l in KO_LAYERS]).to_string())


# ---------------------------------------------------------------------------
# Heatmaps
# ---------------------------------------------------------------------------
x_layers = list(range(KO_LAYERS[0], n_layers))
panels = [
    (f"“X is {SOURCE_CAPITAL}.”, patched", lambda k: delta[k, True][:, :, rows_of["Paris"]].mean(-1)),
    (f"“X is {SOURCE_CAPITAL}.”, no patch", lambda k: delta[k, False][:, :, rows_of["Paris"]].mean(-1)),
    ("Patch-specific (patched − no patch)",
     lambda k: delta[k, True][:, :, rows_of["Paris"]].mean(-1) - delta[k, False][:, :, rows_of["Paris"]].mean(-1)),
    ("“X is ⟨a wrong capital⟩.”, no patch", lambda k: delta[k, False][:, :, rows_of["false"]].mean(-1)),
    ("“X is ⟨its capital⟩.”, no patch", lambda k: delta[k, False][:, :, rows_of["true"]].mean(-1)),
]
Z = {(k, j): fn(k)[:, x_layers].clone() for k in KEY_SETS for j, (_, fn) in enumerate(panels)}
for z in Z.values():
    z[:, ~reliable[x_layers]] = float("nan")
lim = max(z.nan_to_num(0).abs().max().item() for z in Z.values())

fig = make_subplots(rows=len(KEY_SETS), cols=len(panels), shared_xaxes=True, shared_yaxes=True,
                    horizontal_spacing=0.02, vertical_spacing=0.1,
                    subplot_titles=[f"Keys: {k} — {title}" for k in KEY_SETS for title, _ in panels])
for r, k in enumerate(KEY_SETS, start=1):
    for c, (title, _) in enumerate(panels, start=1):
        z = Z[k, c - 1].numpy()
        fig.add_trace(go.Heatmap(
            z=z, x=x_layers, y=KO_LAYERS, zmin=-lim, zmax=lim, colorscale=DIVERGING, hoverongaps=False,
            showscale=(r == 1 and c == len(panels)), colorbar=dict(title="Δ truth"),
            text=np.where(np.isnan(z), "", np.char.mod("%+.2f", np.nan_to_num(z))),
            texttemplate="%{text}", textfont=dict(size=6),
            hovertemplate=f"Keys: {k}<br>{title}<br>knockout at layer %{{y}}, read out at layer %{{x}}: "
                          "%{z:+.3f}<extra></extra>",
        ), row=r, col=c)
        fig.add_trace(go.Scatter(  # diagonal: read-out layer = knocked-out layer (left of it: 0)
            x=[KO_LAYERS[0], KO_LAYERS[-1]], y=[KO_LAYERS[0], KO_LAYERS[-1]], mode="lines", showlegend=False,
            hoverinfo="skip", line=dict(color="#3c4043", width=1, dash="dot")), row=r, col=c)
    fig.update_yaxes(title_text="Knocked-out layer", row=r, col=1)
for c in range(1, len(panels) + 1):
    fig.update_xaxes(title_text="Read-out layer (at “.”)", dtick=5, row=len(KEY_SETS), col=c)
fig.update_yaxes(autorange="reversed", dtick=2)
fig.update_annotations(font_size=10)
fig.update_layout(
    title=("Single-layer attention knockout (capital tokens and “.” cannot attend to the keys) — Δ truth score "
           "at “.” vs the same run without knockout. Blue = judged more true. Blank = read-out layers where the "
           f"baseline truth direction has accuracy < {ACC_MIN}."),
    template="plotly_white", height=900, width=2000,
)
fig.write_html("attention_knockout_layers.html")
print("\nSaved attention_knockout_layers.html")
fig.show()
