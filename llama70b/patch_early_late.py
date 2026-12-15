"""Early vs late MLP patch: does one move the truth judgement and the other the output?

The France patch (truth_utils.py: France's top TOP_N neurons per site, ranked by attribution on
the logit difference) split into:
  - "early": the country token's last token, layers 10 and 11;
  - "late":  " is", layers 30, 31, 32;
  - "both":  the five sites (the patch of the truth / knockout scripts).
Hypothesis: the early patch France-ifies the country (what the truth-checking heads read) and
moves the truth judgement; the late patch writes "Paris" into the prediction and moves the
output. A double dissociation would separate a "France" and a "Paris" component.

Measured for every condition (and "none"):
  - output at " is" (one prompt per country, France excluded): share of countries whose top-1
    is Paris, median P(Paris), median P(own capital);
  - truth score at "." (baseline difference-of-means direction per layer, cross-fitted by
    country; +0.5 = true mean, -0.5 = false mean) of "X is Paris." and "X is <its capital>.",
    as Δ = patched - baseline per layer, and the share of "X is Paris." judged true.
  - additivity: Δ(early) + Δ(late) next to Δ(both).
Caveat: a patch at layer L of " is" can reach "." only from layer L+1 (attention reads the
previous layer's output), so the late patch can't move the truth score at "." before layer
31. Compare the late patch with the early one at read-out layers >= 31.
"""

import random

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch as t

from plotly.subplots import make_subplots

from common import EARLY_SITES, LATE_SITES, MODEL_NAME, N_LAYERS, PROMPT, STATEMENT, cfg, layer
from truth_utils import build_dataset, extract, fit_mean_diff, france_patch, knockout_masks, load_model, truth_score


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
SOURCE_COUNTRY, SOURCE_CAPITAL = "France", "Paris"
CSV_PATH = "capitals.csv"
EARLY, LATE = EARLY_SITES, LATE_SITES  # chosen at checkpoint 1 (llama_config.json)
TOP_N = 100
READOUTS = cfg("early_late_readouts", [layer(q) for q in (18, 24, 31, 33)] + [N_LAYERS - 1])  # summary table
ACC_MIN = 0.7  # truth curves are blank where the baseline direction's accuracy is below this (as truth_by_token.py)
K_FOLDS = 5
BATCH = 25
SEED = 0

BLUE, ORANGE, PURPLE, GREY, DARK = "#257de0", "#f47230", "#7b3fc4", "#c4c7cc", "#3c4043"
COLOURS = {"none": GREY, "early": BLUE, "late": ORANGE, "both": PURPLE}


# ---------------------------------------------------------------------------
# Model, patches, statements
# ---------------------------------------------------------------------------
model = load_model(MODEL_NAME)
n_layers = model.cfg.n_layers
all_layers = list(range(n_layers))
pairs = list(pd.read_csv(CSV_PATH)[["country", "capital"]].itertuples(index=False, name=None))
full = france_patch(model, pairs, SOURCE_COUNTRY, SOURCE_CAPITAL, PROMPT, EARLY + LATE, TOP_N)  # ranked per site
conditions = {
    "none": None,
    "early": [p for p in full if (p[0], p[1]) in EARLY],
    "late": [p for p in full if (p[0], p[1]) in LATE],
    "both": full,
}
data = build_dataset(model, pairs, SOURCE_COUNTRY, SOURCE_CAPITAL, PROMPT, STATEMENT, SEED)

keep = knockout_masks(model, data, PROMPT)["keep"]  # statements ending in a separate "." token
df = data["df"].iloc[keep].reset_index(drop=True)
statements = df["statement"].tolist()
plens = [data["prompt_lengths"][i] for i in keep]
answer_ids = data["answer_ids"][t.tensor(keep)]
labels = data["labels"][t.tensor(keep)]
group = df["group"].to_numpy()
not_france = (df["country"] != SOURCE_COUNTRY).to_numpy()
rows_of = {g: t.tensor((group == g) & not_france) for g in ("true", "false", "Paris")}  # France: patch is a no-op
is_tf = t.tensor(group != "Paris")

countries = sorted(set(df["country"]))
random.Random(SEED).shuffle(countries)
fold_of = {c: i % K_FOLDS for i, c in enumerate(countries)}
fold = t.tensor([fold_of[c] for c in df["country"]])


# ---------------------------------------------------------------------------
# Runs: resid_post at "." for every layer, probabilities at " is"
# ---------------------------------------------------------------------------
resid, probs, top1 = {}, {}, {}
for name, patch in conditions.items():
    print(f"Running: {name}...")
    resid[name], probs[name], top1[name] = extract(model, statements, plens, all_layers, answer_ids,
                                                   patch=patch, batch_size=BATCH)

directions = []
for layer in all_layers:
    X = resid["none"][layer]
    directions.append([fit_mean_diff(X[is_tf & (fold != f)], labels[is_tf & (fold != f)]) for f in range(K_FOLDS)])


def scores(r: dict) -> t.Tensor:
    """Cross-fitted truth score: [n_layers, n]."""
    out = t.zeros(n_layers, len(df))
    for layer in all_layers:
        for f, d in enumerate(directions[layer]):
            out[layer, fold == f] = truth_score(d, r[layer][fold == f])
    return out


score = {name: scores(r) for name, r in resid.items()}
del resid
delta = {name: score[name] - score["none"] for name in conditions}
acc = ((score["none"][:, is_tf] > 0).long() == labels[is_tf]).float().mean(1)  # baseline accuracy per layer
masked = (acc < ACC_MIN).numpy()
print(f"Truth curves masked at {masked.sum()} layers (baseline accuracy < {ACC_MIN}): "
      + ", ".join(str(l) for l in np.flatnonzero(masked)))


def m(y) -> np.ndarray:
    """Curve over layers with the unreliable layers blanked."""
    y = np.asarray(y, dtype=float).copy()
    y[masked] = np.nan
    return y


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
own = rows_of["true"]  # one row per country (France excluded): the output at " is" is the same for its statements
output = pd.DataFrame({
    name: {"Paris top-1": (top1[name][own] == data["paris_id"]).float().mean().item(),
           "median P(Paris)": probs[name][own, 1].median().item(),
           "median P(own capital)": probs[name][own, 0].median().item(),
           "own capital top-1": (top1[name][own] == answer_ids[own, 0]).float().mean().item()}
    for name in conditions}).T
print("\nOutput at ' is' (other countries):")
print(output.to_string(float_format="{:.3f}".format))

print("\nTruth at '.': mean Δ (patched - baseline) / share of 'X is Paris' judged true")
rows = {}
for name in ("early", "late", "both"):
    for layer in READOUTS:
        rows[(name, f"L{layer}")] = {
            "Δ 'X is Paris'": delta[name][layer, rows_of["Paris"]].mean().item(),
            "Δ 'X is its capital'": delta[name][layer, rows_of["true"]].mean().item(),
            "Δ 'X is a wrong capital'": delta[name][layer, rows_of["false"]].mean().item(),
            "'X is Paris' judged true": (score[name][layer, rows_of["Paris"]] > 0).float().mean().item(),
        }
rows_add = {f"L{layer}": (delta["early"][layer, rows_of["Paris"]].mean() + delta["late"][layer, rows_of["Paris"]].mean()).item()
            for layer in READOUTS}
print(pd.DataFrame(rows).T.to_string(float_format="{:+.3f}".format))
print("Additivity, 'X is Paris': Δ(early) + Δ(late) = " + ", ".join(f"{k} {v:+.3f}" for k, v in rows_add.items()))


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
fig = make_subplots(
    rows=2, cols=2, vertical_spacing=0.13, horizontal_spacing=0.08,
    subplot_titles=["Output at “ is” (other countries)",
                    f"Δ truth at “.”: “X is {SOURCE_CAPITAL}.” (positive = judged more true)",
                    f"Share of “X is {SOURCE_CAPITAL}.” judged true at “.”",
                    "Δ truth at “.”: “X is ⟨its capital⟩.” (negative = judged less true)"],
)
metrics = ["Paris top-1", "median P(Paris)", "median P(own capital)", "own capital top-1"]
for name in conditions:
    fig.add_trace(go.Bar(
        x=metrics, y=output.loc[name, metrics].values, name=name, legendgroup=name, marker_color=COLOURS[name],
        text=[f"{v:.2f}" for v in output.loc[name, metrics].values], textposition="outside",
        hovertemplate=f"{name}<br>%{{x}}: %{{y:.3f}}<extra></extra>",
    ), row=1, col=1)

for name in conditions:
    show = name != "none"
    for (row, col), g in (((1, 2), "Paris"), ((2, 2), "true")):
        if show:
            fig.add_trace(go.Scatter(
                x=all_layers, y=m(delta[name][:, rows_of[g]].mean(-1).numpy()), mode="lines", name=name,
                legendgroup=name, showlegend=False, line=dict(color=COLOURS[name], width=2),
                hovertemplate=f"{name}<br>layer %{{x}}: %{{y:+.3f}}<extra></extra>",
            ), row=row, col=col)
    fig.add_trace(go.Scatter(
        x=all_layers, y=m((score[name][:, rows_of["Paris"]] > 0).float().mean(-1).numpy()), mode="lines", name=name,
        legendgroup=name, showlegend=False, line=dict(color=COLOURS[name], width=2),
        hovertemplate=f"{name}<br>layer %{{x}}: %{{y:.0%}}<extra></extra>",
    ), row=2, col=1)
for (row, col), g in (((1, 2), "Paris"), ((2, 2), "true")):
    add = (delta["early"][:, rows_of[g]].mean(-1) + delta["late"][:, rows_of[g]].mean(-1)).numpy()
    fig.add_trace(go.Scatter(
        x=all_layers, y=m(add), mode="lines", name="early + late (sum)", legendgroup="sum", showlegend=(g == "Paris"),
        line=dict(color=DARK, width=1.5, dash="dot"),
        hovertemplate="Δ(early) + Δ(late)<br>layer %{x}: %{y:+.3f}<extra></extra>",
    ), row=row, col=col)
for row, col in ((1, 2), (2, 1), (2, 2)):
    for layer, _ in EARLY + LATE:  # patched layers
        fig.add_vline(x=layer, line=dict(color=COLOURS["early" if (layer, "country") in EARLY else "late"],
                                          width=1, dash="dot"), opacity=0.6, row=row, col=col)
    fig.update_xaxes(title_text="Layer", dtick=4, row=row, col=col)
fig.update_yaxes(matches="y4", row=1, col=2)  # same Δ scale for the two Δ panels
fig.update_yaxes(range=[0, 1.08], row=1, col=1)
fig.update_yaxes(range=[-0.02, 1.02], tickformat=".0%", row=2, col=1)
fig.update_annotations(font_size=12)
fig.update_layout(
    title=(f"Early vs late MLP patch — France's top {TOP_N} neurons per site. Early: "
           + ", ".join(f"L{l} {tok!r}" for l, tok in EARLY) + "; late: "
           + ", ".join(f"L{l} {tok!r}" for l, tok in LATE)
           + ". Dotted verticals = patched layers. Truth: baseline difference-of-means direction, cross-fitted; "
           f"blank where its accuracy < {ACC_MIN}."),
    template="plotly_white", height=900, width=1600, barmode="group", legend=dict(orientation="h", y=-0.08),
)
t.save({"output": output, "score": score, "delta": delta, "acc": acc, "df": df}, "patch_early_late_results.pt")
fig.write_html("patch_early_late.html")
print("\nSaved patch_early_late.html")
fig.show()
