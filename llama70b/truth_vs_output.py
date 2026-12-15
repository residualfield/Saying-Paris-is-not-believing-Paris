"""Does the model "see" that a statement is wrong while it would still output that capital?

Statements and France patch from truth_utils.py (shared with truth_by_token.py and the attention knockouts).
Two quantities per country, each measured before and after the patch:

  - truth score of a statement: projection of resid_post at its last token "." on a direction
    separating the baseline true and false statements. By default (PROBE = "mean_diff") the
    direction is the difference of the class means, the mass-mean probe of Marks & Tegmark,
    "The Geometry of Truth": nothing is fitted but two means, so it can't overfit the ~250
    statements. PROBE = "lda" uses a shrunk LDA instead. It is rescaled so the true
    mean is +0.5 and the false mean is -0.5 (on the training statements): a change of 1 =
    one full false-to-true gap, 0 = the decision boundary.
  - output: log P(token) as the next token after "The capital of X is" (first token).

Per country, two pairs of deltas (patched - baseline):
  - "X is <its capital>."  : x = delta truth,  y = delta log P(own capital)
  - "X is Paris."          : x = delta truth,  y = delta log P(Paris)
If the model's judgement follows its output, the points lie on a diagonal (both down for the
true statement, both up for the Paris one). Points where the output moves a lot but the truth
score doesn't are cases where the model would *say* Paris but still *judges* "X is Paris" false.

The direction is cross-fitted by country (K_FOLDS folds): each country's scores come from a
direction fitted without that country. The LDA option runs on the top K_LDA_PCS principal
components of the training statements with shrinkage (2048 dimensions, ~250 statements: plain
LDA would be singular).

Outputs: truth_vs_output.html (the delta plot, one column per layer) and
truth_geometry_<PROBE>.html (the truth geometry figure with the truth direction as x axis).
"""

import random

import pandas as pd
import plotly.graph_objects as go
import torch as t

from plotly.subplots import make_subplots
from torch import Tensor

from common import EARLY_SITES, LATE_SITES, MODEL_NAME, N_LAYERS, PROMPT, STATEMENT, cfg, layer
from truth_utils import (build_dataset, extract, fit_mean_diff, france_patch, get_pca_components, load_model,
                         truth_score)


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
SOURCE_COUNTRY, SOURCE_CAPITAL = "France", "Paris"
CSV_PATH = "capitals.csv"
SITES = EARLY_SITES + LATE_SITES  # the "five-site patch": chosen at checkpoint 1 (llama_config.json)
TOP_N = 100
after_patch = sorted({layer + 1 for layer, _ in SITES})   # first layer where each patch can reach "."
LAYERS = sorted(set(after_patch) | set(cfg("truth_vs_output_layers", [layer(q) for q in (10, 16, 19, 33)])))
PROBE = "mean_diff"   # "mean_diff" (difference of class means, Geometry of Truth) or "lda"
K_LDA_PCS = 50        # LDA only: runs on this many top PCs of the training statements
SHRINK = 0.1          # LDA only: within-class covariance shrinkage towards (trace / k) * I
K_FOLDS = 5           # cross-fitting folds, split by country
BATCH = 50
SEED = 0

PROBE_NAME = {"mean_diff": "difference of means", "lda": "LDA"}[PROBE]
BLUE, ORANGE, GREY, PURPLE = "#257de0", "#f47230", "#c4c7cc", "#7b3fc4"


# ---------------------------------------------------------------------------
# Truth direction: difference of means or LDA
# ---------------------------------------------------------------------------
def fit_lda(X: Tensor, y: Tensor, k_pcs: int, shrink: float) -> dict[str, Tensor]:
    """
    Two-class LDA (Fisher) direction in the top-k PC space of X, mapped back to d_model.
    Returns the mean, the unit direction w and the projected class means, so that
    truth_score(x) = ((x - mean) @ w - mid) / gap gives +0.5 / -0.5 for the true / false means.
    """
    mean = X.mean(0)
    U = get_pca_components(X, min(k_pcs, X.shape[0] - 2))
    Z = (X - mean) @ U
    m1, m0 = Z[y == 1].mean(0), Z[y == 0].mean(0)
    Zc = t.cat([Z[y == 1] - m1, Z[y == 0] - m0])
    Sw = Zc.T @ Zc / (Zc.shape[0] - 2)
    k = Sw.shape[0]
    Sw = (1 - shrink) * Sw + shrink * Sw.trace() / k * t.eye(k)
    w = U @ t.linalg.solve(Sw, m1 - m0)
    w = w / w.norm()
    s1, s0 = ((X[y == 1] - mean) @ w).mean(), ((X[y == 0] - mean) @ w).mean()
    return {"mean": mean, "w": w, "mid": (s1 + s0) / 2, "gap": s1 - s0}


def fit_direction(X: Tensor, y: Tensor) -> dict[str, Tensor]:
    return fit_mean_diff(X, y) if PROBE == "mean_diff" else fit_lda(X, y, K_LDA_PCS, SHRINK)


def spearman(a: Tensor, b: Tensor) -> float:
    ra, rb = a.argsort().argsort().float(), b.argsort().argsort().float()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return (ra @ rb / (ra.norm() * rb.norm() + 1e-12)).item()


# ---------------------------------------------------------------------------
# Model, patch, statements, activations (shared code in truth_utils.py)
# ---------------------------------------------------------------------------
model = load_model(MODEL_NAME)
pairs = list(pd.read_csv(CSV_PATH)[["country", "capital"]].itertuples(index=False, name=None))
patch = france_patch(model, pairs, SOURCE_COUNTRY, SOURCE_CAPITAL, PROMPT, SITES, TOP_N)
data = build_dataset(model, pairs, SOURCE_COUNTRY, SOURCE_CAPITAL, PROMPT, STATEMENT, SEED)
df, group, labels = data["df"], data["group"], data["labels"]
own_ids, paris_id = data["own_ids"], data["paris_id"]
is_tf = t.tensor(group != "Paris")

base, base_probs, base_top1 = extract(model, data["statements"], data["prompt_lengths"], LAYERS,
                                      data["answer_ids"], batch_size=BATCH)
patched, pat_probs, pat_top1 = extract(model, data["statements"], data["prompt_lengths"], LAYERS,
                                       data["answer_ids"], patch=patch, batch_size=BATCH)


# ---------------------------------------------------------------------------
# Cross-fitted truth scores
# ---------------------------------------------------------------------------
countries = sorted(set(df["country"]))
random.Random(SEED).shuffle(countries)
fold_of = {c: i % K_FOLDS for i, c in enumerate(countries)}
fold = t.tensor([fold_of[c] for c in df["country"]])

score_b = {layer: t.zeros(len(df)) for layer in LAYERS}
score_p = {layer: t.zeros(len(df)) for layer in LAYERS}
for layer in LAYERS:
    B, P = base[layer], patched[layer]
    for f in range(K_FOLDS):
        fit_rows = is_tf & (fold != f)
        lda = fit_direction(B[fit_rows], labels[fit_rows])
        rows = fold == f
        score_b[layer][rows] = truth_score(lda, B[rows])
        score_p[layer][rows] = truth_score(lda, P[rows])

# One row per country (France has no "X is Paris" statement and its patch is a no-op: left out).
idx = {g: {c: i for i, c in enumerate(df["country"]) if group[i] == g} for g in ("true", "Paris")}
cs = [c for c in idx["Paris"] if c in idx["true"]]
i_true, i_paris = t.tensor([idx["true"][c] for c in cs]), t.tensor([idx["Paris"][c] for c in cs])
logp = lambda p: p.clamp_min(1e-30).log()
d_logp_own = logp(pat_probs[i_true, 0]) - logp(base_probs[i_true, 0])
d_logp_paris = logp(pat_probs[i_paris, 1]) - logp(base_probs[i_paris, 1])
top1_after = pat_top1[i_true]
outcome = ["Paris" if x == paris_id else "own capital" if x == o else "other"
           for x, o in zip(top1_after.tolist(), own_ids[i_true].tolist())]
outcome_t = pd.Series(outcome)
says_not_own = t.tensor((outcome_t != "own capital").values)
says_paris = t.tensor((outcome_t == "Paris").values)
top1_text = [model.to_string(x) for x in top1_after.tolist()]
print(f"\nAfter the patch, top-1 next token for {len(cs)} countries: "
      + ", ".join(f"{k} {v}" for k, v in outcome_t.value_counts().items()))

rows_out = []
for layer in LAYERS:
    sb, sp = score_b[layer], score_p[layer]
    tf_rows = is_tf
    d_true = sp[i_true] - sb[i_true]
    d_paris = sp[i_paris] - sb[i_paris]
    rows_out.append({
        "layer": layer,
        "after a patch": "yes" if layer in after_patch else "",
        "acc base": ((sb[tf_rows] > 0).long() == labels[tf_rows]).float().mean().item(),
        "acc patched": ((sp[tf_rows] > 0).long() == labels[tf_rows]).float().mean().item(),
        "mean Δtruth 'X is own'": d_true.mean().item(),
        "mean Δtruth 'X is Paris'": d_paris.mean().item(),
        "ρ(Δtruth, ΔlogP own)": spearman(d_true, d_logp_own),
        "ρ(Δtruth, ΔlogP Paris)": spearman(d_paris, d_logp_paris),
        # Of the countries whose output is no longer their capital: own statement still judged true?
        "not own, still judged true": (sp[i_true][says_not_own] > 0).float().mean().item() if says_not_own.any() else float("nan"),
        # Of the countries that now output Paris: "X is Paris" still judged false?
        "says Paris, judged false": (sp[i_paris][says_paris] < 0).float().mean().item() if says_paris.any() else float("nan"),
    })
print(f"\nTruth score = cross-fitted {PROBE_NAME} projection (true mean +0.5, false mean -0.5; Δ of 1 = a full gap).")
print("ρ = Spearman correlation over countries. The last two columns are shares of the countries whose output changed:")
print(pd.DataFrame(rows_out).round(3).to_string(index=False))


# ---------------------------------------------------------------------------
# Figure 1: delta truth vs delta output, per layer
# ---------------------------------------------------------------------------
OUTCOME_COLOUR = {"own capital": BLUE, "Paris": PURPLE, "other": ORANGE}
fig = make_subplots(rows=2, cols=len(LAYERS), shared_yaxes="rows", horizontal_spacing=0.015, vertical_spacing=0.14,
                    subplot_titles=[f"L{layer}" + (" (after patch)" if layer in after_patch else "")
                                    for _ in range(2) for layer in LAYERS])
outcome_np = outcome_t.to_numpy()
for c, layer in enumerate(LAYERS, start=1):
    sb, sp = score_b[layer], score_p[layer]
    for r, (rows_i, dlogp, what) in enumerate(((i_true, d_logp_own, "own capital"), (i_paris, d_logp_paris, "Paris")),
                                              start=1):
        dx = (sp[rows_i] - sb[rows_i]).numpy()
        for oc, colour in OUTCOME_COLOUR.items():
            m = outcome_np == oc
            if not m.any():
                continue
            fig.add_trace(go.Scatter(
                x=dx[m], y=dlogp.numpy()[m], mode="markers", name=f"top-1 after patch: {oc}", legendgroup=oc,
                showlegend=(r == 1 and c == 1), marker=dict(color=colour, size=6, opacity=0.75),
                customdata=[(cs[i], sb[rows_i][i].item(), sp[rows_i][i].item(), top1_text[i])
                            for i in range(len(cs)) if m[i]],
                hovertemplate=("%{customdata[0]}<br>truth %{customdata[1]:+.2f} → %{customdata[2]:+.2f} (Δ %{x:+.2f})"
                               f"<br>Δ log P({what}) " "%{y:+.2f}<br>top-1 after: %{customdata[3]}<extra></extra>"),
            ), row=r, col=c)
        fig.add_vline(x=0, line=dict(color=GREY, width=1), row=r, col=c)
        fig.add_hline(y=0, line=dict(color=GREY, width=1), row=r, col=c)
        fig.update_xaxes(title_text="Δ truth", title_font=dict(size=10), row=r, col=c)
# Locked axes: Δ truth is on the same scale everywhere (1 = a full false↔true gap), so every panel
# shares one x range; y is shared along each row (same quantity across layers).
fig.update_xaxes(matches="x")
fig.update_yaxes(title_text="Δ log P(own capital)<br>after “X is”", row=1, col=1)
fig.update_yaxes(title_text="Δ log P(Paris)<br>after “X is”", row=2, col=1)
for r, name in enumerate(("Statement “X is ⟨its capital⟩.”", "Statement “X is Paris.”"), start=1):
    fig.add_annotation(text=f"<b>{name}</b>", xref="paper", yref="paper", x=-0.05, xanchor="right",
                       y=1 - (r - 0.5) / 2, textangle=-90, showarrow=False, font=dict(size=12))
fig.update_layout(
    title=(f"Judgement vs output, patched − baseline, one dot per country (patch: {SOURCE_COUNTRY}'s top {TOP_N} neurons at "
           + ", ".join(f"L{l} {t_!r}" for l, t_ in SITES) + f"). Δ truth: cross-fitted {PROBE_NAME}, 1 = a full false↔true gap."),
    template="plotly_white", height=820, width=max(1400, 240 * len(LAYERS)),
    margin=dict(l=110), legend=dict(orientation="h", y=-0.1),
)
fig.write_html("truth_vs_output.html")
print("\nSaved truth_vs_output.html")
fig.show()


# ---------------------------------------------------------------------------
# Figure 2: truth geometry with the truth direction as x axis
# ---------------------------------------------------------------------------
# Descriptive: direction fitted on all baseline true/false statements; y = top PC of what is
# left after removing that direction.
GROUPS = {"true": (BLUE, "circle", "True"), "false": (ORANGE, "circle", "False"),
          "Paris": (PURPLE, "diamond", f"“X is {SOURCE_CAPITAL}”")}
geo = make_subplots(rows=2, cols=len(LAYERS), horizontal_spacing=0.025, vertical_spacing=0.12,
                    subplot_titles=[f"L{layer}" + (" (after patch)" if layer in after_patch and r == 0 else "")
                                    for r in range(2) for layer in LAYERS])
for c, layer in enumerate(LAYERS, start=1):
    B, P = base[layer], patched[layer]
    lda = fit_direction(B[is_tf], labels[is_tf])
    w = lda["w"]
    resid = (B[is_tf] - lda["mean"]) - ((B[is_tf] - lda["mean"]) @ w)[:, None] * w[None, :]
    v = get_pca_components(resid, 1)[:, 0]
    v = v - (v @ w) * w
    v = v / v.norm()
    for r, X in enumerate((B, P), start=1):
        if r == 2:
            bx, by = truth_score(lda, B[is_tf]).numpy(), ((B[is_tf] - lda["mean"]) @ v).numpy()
            geo.add_trace(go.Scatter(x=bx, y=by, mode="markers", hoverinfo="skip", showlegend=False,
                                     marker=dict(color=GREY, size=4, opacity=0.5)), row=r, col=c)
        x, y = truth_score(lda, X).numpy(), ((X - lda["mean"]) @ v).numpy()
        for g, (colour, symbol, name) in GROUPS.items():
            m = group == g
            geo.add_trace(go.Scatter(
                x=x[m], y=y[m], mode="markers", name=name, legendgroup=g, showlegend=(r == 1 and c == 1),
                customdata=[(s, name) for s in df["statement"][m]],
                hovertemplate="<b>%{customdata[1]}</b><br>%{customdata[0]}<br>truth %{x:+.2f}<extra></extra>",
                marker=dict(color=colour, symbol=symbol, size=5 if g != "Paris" else 6, opacity=0.7),
            ), row=r, col=c)
        geo.add_vline(x=0, line=dict(color=GREY, width=1, dash="dot"), row=r, col=c)
        geo.update_xaxes(title_text=f"truth score ({PROBE_NAME})", title_font=dict(size=10), row=r, col=c)
        geo.update_yaxes(title_text="top PC ⟂ truth dir." if c == 1 else None, title_font=dict(size=10), row=r, col=c)
    geo.update_yaxes(matches=f"y{c}" if c > 1 else "y", row=2, col=c)  # same y for baseline and patched
for r, name in enumerate(("Baseline", "Patched (baseline direction)"), start=1):
    geo.add_annotation(text=f"<b>{name}</b>", xref="paper", yref="paper", x=-0.04, xanchor="right",
                       y=1 - (r - 0.5) / 2, textangle=-90, showarrow=False, font=dict(size=12))
geo.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(color=GREY, size=8),
                         name="Baseline true/false (row 2 reference)"))
# The truth score is normalised (±0.5 = class means), so one x range for every panel. The y axis
# (top PC ⟂ truth direction) is in raw residual-stream units, whose scale grows with depth, so it
# is only shared within a column.
geo.update_xaxes(matches="x")
geo.update_layout(
    title=(f"Truth geometry on the {PROBE_NAME} direction (fitted on all baseline true/false statements; +0.5 = true mean, "
           f"−0.5 = false mean), before and after patching {SOURCE_COUNTRY}'s top {TOP_N} neurons"),
    template="plotly_white", height=780, width=max(1400, 260 * len(LAYERS)),
    margin=dict(l=90), legend=dict(orientation="h", y=-0.1),
)
geo.write_html(f"truth_geometry_{PROBE}.html")
print(f"Saved truth_geometry_{PROBE}.html")
geo.show()
