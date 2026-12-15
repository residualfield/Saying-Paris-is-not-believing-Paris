"""Does a late "re-check" of the country keep "X is Paris." judged false after the France patch?

With the France patch (truth_utils.py, same sites as truth_by_token.py), the model says
"Paris" for almost every country, yet at "." in late layers "The capital of X is Paris." is
still judged false. Hypothesis: the patch hijacks the recall pathway but not the country's
identity, and late layers read the country tokens again (through attention) to check the
statement.

Test: attention knockout (Geva et al. 2023). In the layers KO_LAYERS, the capital tokens and
"." can no longer attend to the country tokens (pre-softmax score set to -inf in every head).
If the re-check needs those reads, "X is Paris." should move to the true side under
patch + knockout.

Conditions (truth direction = difference of means, fitted on the baseline run, cross-fitted
by country as in truth_by_token.py, then applied to every condition):
  - baseline / patched                      (no knockout)
  - knockout / patched + knockout           for each key set in KEY_SETS:
      "country":        the country's tokens;
      "country + is":   also " is", which carries the country too (attention to the country at
                        layers < KO_LAYERS) and which the patch overwrites only partly.
The knockout-only control matters: if blocking the country makes every statement look
"unknown" (score -> 0), "X is Paris." moving up alone means nothing; the evidence is the
patched + knockout run going above the knockout-only run, ideally past 0.

The knockout only blocks queries after " is", so the next-token prediction at " is" (Paris
after the patch) is untouched: only the judgement of the written statement can change.

Figures:
  attention_knockout.html        truth score per layer (KO window shaded), per statement group;
  attention_knockout_sweep.html  knockout from layer s to the end, score at READOUT_LAYER vs s.
"""

import os
import random

import pandas as pd
import plotly.graph_objects as go
import torch as t

from plotly.subplots import make_subplots

from common import EARLY_SITES, LATE_SITES, MODEL_NAME, N_LAYERS, PROMPT, STATEMENT, cfg, layer
from truth_utils import (build_dataset, extract_positions, fit_mean_diff, france_patch, knockout_masks,
                         load_model, truth_score)


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
SOURCE_COUNTRY, SOURCE_CAPITAL = "France", "Paris"
CSV_PATH = "capitals.csv"
SITES = EARLY_SITES + LATE_SITES  # the "five-site patch": chosen at checkpoint 1 (llama_config.json)
TOP_N = 100
KO_LAYERS = cfg("ko_range", list(range(layer(20), N_LAYERS)))  # main figure: knockout in these layers (Qwen: 20-35)
KEY_SETS = os.environ.get("KO_KEY_SETS", "country|country + is").split("|")  # Llama remake: KO_KEY_SETS="all context" for the prefix control
SWEEP_STARTS = list(range(0, layer(34), 2))  # sweep: knockout in layers [s, last] (Qwen: 0, 2, ..., 32)
READOUT_LAYER = cfg("late_readout", layer(33))  # sweep read-out (at "."), after the late sites
K_FOLDS = 5
BATCH = 25
SEED = 0
SLOTS = ["capital (last token)", "."]

BLUE, ORANGE, GREY, PURPLE, DARK = "#257de0", "#f47230", "#c4c7cc", "#7b3fc4", "#3c4043"
GROUPS = {"true": "“X is ⟨its capital⟩.”", "false": "“X is ⟨a wrong capital⟩.”", "Paris": f"“X is {SOURCE_CAPITAL}.”"}


# ---------------------------------------------------------------------------
# Model, patch, statements, token positions
# ---------------------------------------------------------------------------
model = load_model(MODEL_NAME)
n_layers = model.cfg.n_layers
pairs = list(pd.read_csv(CSV_PATH)[["country", "capital"]].itertuples(index=False, name=None))
patch = france_patch(model, pairs, SOURCE_COUNTRY, SOURCE_CAPITAL, PROMPT, SITES, TOP_N)
data = build_dataset(model, pairs, SOURCE_COUNTRY, SOURCE_CAPITAL, PROMPT, STATEMENT, SEED)

ko = knockout_masks(model, data, PROMPT)
keep, positions, query_mask = ko["keep"], ko["positions"], ko["query_mask"]
key_masks = {k: ko["key_masks"][k] for k in KEY_SETS}
df = data["df"].iloc[keep].reset_index(drop=True)
statements = df["statement"].tolist()
plens = [data["prompt_lengths"][i] for i in keep]
labels = data["labels"][t.tensor(keep)]
group = df["group"].to_numpy()
not_france = (df["country"] != SOURCE_COUNTRY).to_numpy()
rows_of = {g: t.tensor((group == g) & not_france) for g in GROUPS}  # France: the patch is a no-op
is_tf = t.tensor(group != "Paris")
ex = 0
print("Example: queries", [w for w, q in zip(model.to_str_tokens(statements[ex]), query_mask[ex]) if q],
      "| keys", {k: [model.to_str_tokens(statements[ex])[j] for j in m[ex].nonzero().flatten()]
                 for k, m in key_masks.items()})


def run(layers, slots_idx, use_patch, ko_layers=None, keys=None):
    knockout = None if ko_layers is None else (ko_layers, query_mask, key_masks[keys])
    return extract_positions(model, statements, plens, positions[:, slots_idx], layers,
                             patch=patch if use_patch else None, batch_size=BATCH, knockout=knockout)


# ---------------------------------------------------------------------------
# Truth directions (baseline, cross-fitted by country) and scores
# ---------------------------------------------------------------------------
countries = sorted(set(df["country"]))
random.Random(SEED).shuffle(countries)
fold_of = {c: i % K_FOLDS for i, c in enumerate(countries)}
fold = t.tensor([fold_of[c] for c in df["country"]])


def fit_directions(base_acts):
    """Per fold, the difference-of-means direction fitted on the other folds' true/false statements."""
    X = base_acts.float()
    return [fit_mean_diff(X[is_tf & (fold != f)], labels[is_tf & (fold != f)]) for f in range(K_FOLDS)]


def scores(directions, acts):
    """Cross-fitted truth score of every statement (each scored by its own fold's direction)."""
    X, out = acts.float(), t.zeros(len(df))
    for f, d in enumerate(directions):
        out[fold == f] = truth_score(d, X[fold == f])
    return out


all_layers = list(range(n_layers))
conditions = {"baseline": dict(use_patch=False), "patched": dict(use_patch=True)}
for k in KEY_SETS:
    conditions[f"knockout ({k})"] = dict(use_patch=False, ko_layers=KO_LAYERS, keys=k)
    conditions[f"patched + knockout ({k})"] = dict(use_patch=True, ko_layers=KO_LAYERS, keys=k)

acts = {}
for name, kw in conditions.items():
    print(f"Extracting: {name}...")
    acts[name] = run(all_layers, [0, 1], **kw)  # [layer, slot, n, d]

directions = [[fit_directions(acts["baseline"][li, si]) for si in range(len(SLOTS))] for li in all_layers]
acc = t.tensor([[((scores(directions[li][si], acts["baseline"][li, si])[is_tf] > 0).long() == labels[is_tf])
                 .float().mean() for li in all_layers] for si in range(len(SLOTS))])
score = {name: t.stack([t.stack([scores(directions[li][si], a[li, si]) for li in all_layers])
                        for si in range(len(SLOTS))]) for name, a in acts.items()}  # [slot, layer, n]
del acts


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
dot = SLOTS.index(".")
print(f"\nBaseline accuracy of the truth direction at '.': L{READOUT_LAYER} {acc[dot, READOUT_LAYER]:.2f}")
print(f"\nAt '.', layer {READOUT_LAYER} (knockout in layers {KO_LAYERS[0]}-{KO_LAYERS[-1]}): "
      "mean truth score (true mean = +0.5, false mean = -0.5) / share judged true")
table = pd.DataFrame({
    name: {GROUPS[g]: f"{s[dot, READOUT_LAYER, rows_of[g]].mean():+.2f} / "
                      f"{(s[dot, READOUT_LAYER, rows_of[g]] > 0).float().mean():.0%}" for g in GROUPS}
    for name, s in score.items()})
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(table.T.to_string())


# ---------------------------------------------------------------------------
# Figure 1: truth score per layer
# ---------------------------------------------------------------------------
STYLE = {"baseline": (DARK, "dot"), "patched": (DARK, "solid")}
for k, colour in zip(KEY_SETS, (BLUE, PURPLE)):
    STYLE[f"knockout ({k})"] = (colour, "dot")
    STYLE[f"patched + knockout ({k})"] = (colour, "solid")

metrics = [(f"Mean truth score at “.”", lambda s: s[dot].mean(-1)),
           ("Share judged true at “.” (score > 0)", lambda s: (s[dot] > 0).float().mean(-1)),
           (f"Mean truth score at the capital's last token", lambda s: s[0].mean(-1))]
fig = make_subplots(rows=len(metrics), cols=len(GROUPS), shared_xaxes=True, vertical_spacing=0.07,
                    horizontal_spacing=0.05,
                    subplot_titles=[f"{GROUPS[g]} — {m}" for m, _ in metrics for g in GROUPS])
for r, (_, fn) in enumerate(metrics, start=1):
    for c, g in enumerate(GROUPS, start=1):
        for name, s in score.items():
            colour, dash = STYLE[name]
            y = fn(s[:, :, rows_of[g]])
            fig.add_trace(go.Scatter(
                x=all_layers, y=y.numpy(), mode="lines", name=name, legendgroup=name,
                showlegend=(r == 1 and c == 1), line=dict(color=colour, dash=dash, width=2),
                hovertemplate=f"{name}<br>layer %{{x}}: %{{y:.2f}}<extra></extra>",
            ), row=r, col=c)
        ref = 0.5 if r == 2 else 0.0  # decision boundary
        fig.add_trace(go.Scatter(x=[0, n_layers - 1], y=[ref, ref], mode="lines", showlegend=False,
                                 hoverinfo="skip", line=dict(color=GREY, width=1)), row=r, col=c)
        fig.add_vrect(x0=KO_LAYERS[0] - 0.5, x1=KO_LAYERS[-1] + 0.5, fillcolor=GREY, opacity=0.18,
                      line_width=0, row=r, col=c)
for r in range(1, len(metrics) + 1):
    first = (r - 1) * len(GROUPS) + 1
    for c in range(2, len(GROUPS) + 1):
        fig.update_yaxes(matches=f"y{'' if first == 1 else first}", row=r, col=c)
fig.update_yaxes(range=[-0.02, 1.02], row=2)
for c in range(1, len(GROUPS) + 1):
    fig.update_xaxes(title_text="Layer", dtick=4, row=len(metrics), col=c)
fig.update_annotations(font_size=11)
fig.update_layout(
    title=(f"Attention knockout from the capital tokens and “.” to the country (shaded: layers "
           f"{KO_LAYERS[0]}–{KO_LAYERS[-1]}). Truth = baseline difference-of-means direction, cross-fitted; "
           f"+0.5 = true mean, −0.5 = false mean. Patch: {SOURCE_COUNTRY}'s top {TOP_N} neurons at "
           + ", ".join(f"L{l} {tok!r}" for l, tok in SITES)),
    template="plotly_white", height=950, width=1700, legend=dict(orientation="h", y=-0.07),
)
fig.write_html("attention_knockout.html")
print("\nSaved attention_knockout.html")
fig.show()


# ---------------------------------------------------------------------------
# Figure 2: sweep of the knockout start layer, read out at READOUT_LAYER
# ---------------------------------------------------------------------------
print(f"\nSweep: knockout in layers [s, {n_layers - 1}], read out at '.' layer {READOUT_LAYER}")
ro_dirs = directions[READOUT_LAYER][dot]
sweep = {}  # (keys, patched) -> [start, n]
for k in KEY_SETS:
    for use_patch in (False, True):
        out = []
        for s0 in SWEEP_STARTS:
            a = run([READOUT_LAYER], [1], use_patch, ko_layers=list(range(s0, n_layers)), keys=k)
            out.append(scores(ro_dirs, a[0, 0]))
        sweep[k, use_patch] = t.stack(out)
        p = sweep[k, use_patch][:, rows_of["Paris"]]
        print(f"  {k:13s} {'patched + KO' if use_patch else 'KO only':12s} 'X is Paris' share judged true: "
              + " ".join(f"L{s0}:{v:.0%}" for s0, v in zip(SWEEP_STARTS, (p > 0).float().mean(-1).tolist())))

fig = make_subplots(rows=2, cols=len(KEY_SETS), shared_xaxes=True, shared_yaxes="rows", vertical_spacing=0.1,
                    subplot_titles=[f"Keys blocked: {k} — {m}" for m in ("mean truth score", "share judged true")
                                    for k in KEY_SETS])
GROUP_COLOUR = {"true": BLUE, "false": GREY, "Paris": ORANGE}
for c, k in enumerate(KEY_SETS, start=1):
    for g in GROUPS:
        for use_patch in (False, True):
            s = sweep[k, use_patch][:, rows_of[g]]
            name = f"{GROUPS[g]}, {'patched + knockout' if use_patch else 'knockout only'}"
            for r, y in ((1, s.mean(-1)), (2, (s > 0).float().mean(-1))):
                fig.add_trace(go.Scatter(
                    x=SWEEP_STARTS, y=y.numpy(), mode="lines+markers", name=name, legendgroup=name,
                    showlegend=(r == 1 and c == 1), marker=dict(size=8),
                    line=dict(color=GROUP_COLOUR[g], dash="solid" if use_patch else "dot", width=2),
                    hovertemplate=f"{name}<br>knockout from layer %{{x}}: %{{y:.2f}}<extra></extra>",
                ), row=r, col=c)
            # reference: the same group with no knockout
            ref = score["patched" if use_patch else "baseline"][dot, READOUT_LAYER, rows_of[g]]
            for r, y in ((1, ref.mean()), (2, (ref > 0).float().mean())):
                fig.add_trace(go.Scatter(
                    x=[SWEEP_STARTS[0], SWEEP_STARTS[-1]], y=[y.item()] * 2, mode="lines", showlegend=False,
                    hovertemplate=f"{GROUPS[g]}, {'patched' if use_patch else 'baseline'}, no knockout: "
                                  f"{y.item():.2f}<extra></extra>",
                    line=dict(color=GROUP_COLOUR[g], width=1, dash="dash" if use_patch else "dot"), opacity=0.5,
                ), row=r, col=c)
    fig.update_xaxes(title_text=f"Knockout from layer s to {n_layers - 1}", dtick=2, row=2, col=c)
fig.update_yaxes(range=[-0.02, 1.02], row=2)
fig.update_annotations(font_size=11)
fig.update_layout(
    title=(f"Knockout start-layer sweep: truth score at “.” layer {READOUT_LAYER} (thin lines: no knockout). "
           "Solid = patched + knockout, dotted = knockout only."),
    template="plotly_white", height=800, width=1600, legend=dict(orientation="h", y=-0.12),
)
fig.write_html("attention_knockout_sweep.html")
print("Saved attention_knockout_sweep.html")
fig.show()
