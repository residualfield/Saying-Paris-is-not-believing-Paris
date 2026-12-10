"""Per-head attention knockout: which heads read the country for the truth judgement?

Follow-up of attention_knockout_layers.py (same statements, patch, truth direction, knockout),
at the layers where the single-layer knockout mattered (HEAD_LAYERS): one head at a time, plus
all heads of the layer together ("all"). The capital tokens and "." can no longer attend to the
keys (the country's tokens, or the country's tokens and " is") in that head only.

Δ = truth score at "." (baseline difference-of-means direction, cross-fitted by country) with
the knockout minus the same run without it, averaged per statement group, at every read-out
layer. Panels (rows = keys blocked):
  1. "X is <a wrong capital>.", no patch   (positive: the head helps make wrong statements false)
  2. "X is <its capital>.", no patch       (negative: the head helps make true statements true)
  3. "X is Paris.", patch-specific = Δ(patched) - Δ(no patch)
                                           (positive: the head works against the patch)
A dropdown picks the read-out layer. Cells whose read-out layer is before the knocked-out layer
are blank (Δ = 0 by construction), as are read-out layers where the baseline accuracy < ACC_MIN.
Qwen2.5-3B uses grouped-query attention (16 query heads, 2 key/value heads): the knockout acts
on one query head's scores, so its key/value partners are untouched.
Results are saved to attention_knockout_heads.pt.
"""

import random

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch as t

from plotly.subplots import make_subplots

from truth_utils import (build_dataset, extract_positions, fit_mean_diff, france_patch, knockout_masks,
                         load_model, truth_score)


# ---------------------------------------------------------------------------
# Parameters (same as attention_knockout_layers.py)
# ---------------------------------------------------------------------------
SOURCE_COUNTRY, SOURCE_CAPITAL = "France", "Paris"
CSV_PATH = "capitals.csv"
PROMPT = "The capital of {country} is"
STATEMENT = "The capital of {country} is {capital}."
SITES = [(10, "country"), (11, "country"), (30, "is"), (31, "is"), (32, "is")]
TOP_N = 100
HEAD_LAYERS = [10, 13, 15, 16, 17, 18, 19, 20]
KEY_SETS = ["country", "country + is"]
READOUTS = [14, 16, 18, 20, 24, 28, 33]  # dropdown
DEFAULT_READOUT = 33
N_TOP = 10                               # top heads printed per metric
ACC_MIN = 0.7
K_FOLDS = 5
BATCH = 25
SEED = 0
MODEL_NAME = "Qwen/Qwen2.5-3B"

ORANGE, BLUE = "#f47230", "#257de0"
DIVERGING = [[0, ORANGE], [0.5, "#fbfbfb"], [1, BLUE]]  # orange = less true, blue = more true


# ---------------------------------------------------------------------------
# Model, patch, statements, masks
# ---------------------------------------------------------------------------
model = load_model(MODEL_NAME)
n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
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
GROUPS = ["true", "false", "Paris"]
rows_of = {g: t.tensor((group == g) & not_france) for g in GROUPS}  # France: patch is a no-op
is_tf = t.tensor(group != "Paris")

countries = sorted(set(df["country"]))
random.Random(SEED).shuffle(countries)
fold_of = {c: i % K_FOLDS for i, c in enumerate(countries)}
fold = t.tensor([fold_of[c] for c in df["country"]])


def run(use_patch: bool, knockout=None) -> t.Tensor:
    """resid_post at "." for every layer: [n_layers, n, d_model]."""
    return extract_positions(model, statements, plens, dot_pos, all_layers, patch=patch if use_patch else None,
                             batch_size=BATCH, knockout=knockout)[:, 0]


def group_scores(directions: list, acts: t.Tensor) -> t.Tensor:
    """Mean cross-fitted truth score per layer and group: [n_layers, n_groups]."""
    sc = t.zeros(n_layers, len(df))
    for li in all_layers:
        X = acts[li].float()
        for f, d in enumerate(directions[li]):
            sc[li, fold == f] = truth_score(d, X[fold == f])
    return t.stack([sc[:, rows_of[g]].mean(-1) for g in GROUPS], dim=-1)


# ---------------------------------------------------------------------------
# Directions and references (no knockout)
# ---------------------------------------------------------------------------
print("Extracting: baseline, patched...")
base_acts = run(False)
directions, acc = [], []
for li in all_layers:
    X = base_acts[li].float()
    directions.append([fit_mean_diff(X[is_tf & (fold != f)], labels[is_tf & (fold != f)]) for f in range(K_FOLDS)])
    sc = t.zeros(len(df))
    for f, d in enumerate(directions[li]):
        sc[fold == f] = truth_score(d, X[fold == f])
    acc.append(((sc[is_tf] > 0).long() == labels[is_tf]).float().mean())
acc = t.stack(acc)
ref = {False: group_scores(directions, base_acts), True: group_scores(directions, run(True))}
del base_acts


# ---------------------------------------------------------------------------
# Knockouts: per head, and the whole layer ("all", index n_heads)
# ---------------------------------------------------------------------------
# delta[k, patched]: [n_ko_layers, n_heads + 1, n_layers (read-out), n_groups]
delta = {}
n_runs = len(KEY_SETS) * 2 * len(HEAD_LAYERS) * (n_heads + 1)
done = 0
for k in KEY_SETS:
    for use_patch in (False, True):
        d = t.zeros(len(HEAD_LAYERS), n_heads + 1, n_layers, len(GROUPS))
        for li, layer in enumerate(HEAD_LAYERS):
            for h in range(n_heads + 1):
                heads = [h] if h < n_heads else list(range(n_heads))
                knockout = ([layer], query_mask, key_masks[k], heads)
                d[li, h] = group_scores(directions, run(use_patch, knockout)) - ref[use_patch]
                done += 1
            print(f"  [{done}/{n_runs}] keys {k!r}, {'patched' if use_patch else 'no patch'}, layer {layer} done")
        delta[k, use_patch] = d
t.save({"delta": delta, "ref": ref, "acc": acc, "groups": GROUPS, "head_layers": HEAD_LAYERS, "key_sets": KEY_SETS},
       "attention_knockout_heads.pt")
print("Saved attention_knockout_heads.pt")


# ---------------------------------------------------------------------------
# Metrics, top heads
# ---------------------------------------------------------------------------
gi = {g: i for i, g in enumerate(GROUPS)}
METRICS = {
    "“X is ⟨a wrong capital⟩.”, no patch": lambda k: delta[k, False][..., gi["false"]],
    "“X is ⟨its capital⟩.”, no patch": lambda k: delta[k, False][..., gi["true"]],
    f"“X is {SOURCE_CAPITAL}.”, patch-specific": lambda k: delta[k, True][..., gi["Paris"]] - delta[k, False][..., gi["Paris"]],
}
M = {(k, m): fn(k) for k in KEY_SETS for m, fn in METRICS.items()}  # [ko_layer, head + all, readout]

for r in (18, DEFAULT_READOUT):
    print(f"\nTop {N_TOP} single heads by |Δ| at read-out layer {r} (L.H = layer.head; 'all' = whole layer):")
    for (k, m), z in M.items():
        zz = z[:, :n_heads, r]
        top = zz.abs().flatten().argsort(descending=True)[:N_TOP]
        items = [f"L{HEAD_LAYERS[i // n_heads]}.H{i % n_heads} {zz.flatten()[i]:+.2f}" for i in top.tolist()]
        alls = ", ".join(f"L{l} {z[li, n_heads, r]:+.2f}" for li, l in enumerate(HEAD_LAYERS))
        print(f"  [{k}] {m}: " + ", ".join(items) + f"\n      whole layer: {alls}"
              f"\n      sum of single heads: " + ", ".join(f"L{l} {zz[li].sum():+.2f}" for li, l in enumerate(HEAD_LAYERS)))


# ---------------------------------------------------------------------------
# Heatmaps, dropdown over the read-out layer
# ---------------------------------------------------------------------------
x_labels = [str(h) for h in range(n_heads)] + ["all"]
y_labels = [f"L{l}" for l in HEAD_LAYERS]
before = t.tensor(HEAD_LAYERS)[:, None, None] > t.arange(n_layers)[None, None, :]  # read-out before the KO
lim = max(z[:, :, READOUTS].abs().max().item() for z in M.values())

fig = make_subplots(rows=len(KEY_SETS), cols=len(METRICS), shared_xaxes=True, shared_yaxes=True,
                    horizontal_spacing=0.03, vertical_spacing=0.12,
                    subplot_titles=[f"Keys: {k} — {m}" for k in KEY_SETS for m in METRICS])
n_panels = len(KEY_SETS) * len(METRICS)
for r_out in READOUTS:
    for row, k in enumerate(KEY_SETS, start=1):
        for col, m in enumerate(METRICS, start=1):
            z = M[k, m].masked_fill(before.expand_as(M[k, m]), float("nan"))[:, :, r_out].numpy()
            if acc[r_out] < ACC_MIN:
                z[:] = np.nan
            fig.add_trace(go.Heatmap(
                z=z, x=x_labels, y=y_labels, zmin=-lim, zmax=lim, colorscale=DIVERGING, hoverongaps=False,
                visible=(r_out == DEFAULT_READOUT), showscale=(row == 1 and col == len(METRICS)),
                colorbar=dict(title="Δ truth"),
                text=np.where(np.isnan(z), "", np.char.mod("%+.2f", np.nan_to_num(z))),
                texttemplate="%{text}", textfont=dict(size=8),
                hovertemplate=f"Keys: {k}<br>{m}<br>knockout %{{y}}, head %{{x}}; read out at layer {r_out}: "
                              "%{z:+.3f}<extra></extra>",
            ), row=row, col=col)
buttons = [dict(label=f"read out at layer {r_out}", method="update",
                args=[{"visible": [i // n_panels == j for i in range(n_panels * len(READOUTS))]},
                      {"title.text": f"Per-head attention knockout — Δ truth at “.” layer {r_out}"}])
           for j, r_out in enumerate(READOUTS)]
for row in range(1, len(KEY_SETS) + 1):
    fig.update_yaxes(title_text="Knocked-out layer", row=row, col=1)
for col in range(1, len(METRICS) + 1):
    fig.update_xaxes(title_text="Head (all = whole layer)", row=len(KEY_SETS), col=col)
fig.update_yaxes(autorange="reversed")
fig.update_annotations(font_size=11)
fig.update_layout(
    title=f"Per-head attention knockout — Δ truth at “.” layer {DEFAULT_READOUT}",
    updatemenus=[dict(buttons=buttons, active=READOUTS.index(DEFAULT_READOUT), x=1.0, xanchor="right",
                      y=1.12, yanchor="top")],
    template="plotly_white", height=850, width=2000,
)
fig.write_html("attention_knockout_heads.html")
print("\nSaved attention_knockout_heads.html")
fig.show()
