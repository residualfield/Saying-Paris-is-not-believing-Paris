"""Control for rome_late_edit.py: is "X is Paris." still judged false when the edit is forced to
fire at full strength on the reading side?

The rank-one edit adds (u . k) lam at every token. In "The capital of X is Paris." it fires fully
at " is" (u . k ~ 1) but only weakly at the capital tokens (~0.15) and "." (~0.06). Someone could
argue that the judgement stays false only because "." barely sees the edit. Here the saved lam
(rome_late_edit_params.pt, no retraining) is added with a forced strength s at chosen positions,
the rest of the statement keeping its natural u . k:
  - "natural":       u . k everywhere (the trained edit, as evaluated in rome_late_edit.py);
  - '"."':           s at ".";
  - 'capital + "."': s at the capital's tokens and ".";
  - "all tokens":    s at every token except BOS (attention sink; adding lam there would change
                     every later position's attention for reasons unrelated to the fact).
Strengths STRENGTHS (1 = as strong as at the key k*). Control: a random vector with the same norm
as lam (per edit), added the same way. It separates "this is the Paris edit" from "any
perturbation of this size".

Truth at "." of "X is Paris.", "X is <its capital>." and "X is <a wrong capital>." for the edited
countries (baseline difference-of-means direction per layer, cross-fitted by country, as in
rome_late_edit.py; +0.5 = true mean, -0.5 = false mean). Only read-outs >= the edit layer can change.

ROME_SOURCE=Japan runs it on the Tokyo edit (rome_late_edit_japan_params.pt, outputs *_japan*).
"Paris" in the code is the internal name of the target group; labels use TARGET.
"""

import os
import random

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch as t

from plotly.subplots import make_subplots
from transformer_lens import utils

from common import MODEL_NAME, N_LAYERS, PROMPT, STATEMENT
from truth_utils import build_dataset, extract_positions, fit_mean_diff, knockout_masks, load_model, truth_score


# ---------------------------------------------------------------------------
# Parameters (dataset and folds as in rome_late_edit.py)
# ---------------------------------------------------------------------------
# Source of the edit: ROME_SOURCE=Japan (environment) for the Tokyo edit; France (Paris) by default.
SOURCES = {"France": "Paris", "Japan": "Tokyo"}
SOURCE_COUNTRY = os.environ.get("ROME_SOURCE", "France")
TARGET = SOURCES[SOURCE_COUNTRY]
TAG = "" if SOURCE_COUNTRY == "France" else "_" + SOURCE_COUNTRY.lower()  # France keeps the original file names
PARAMS_PATH = f"rome_late_edit{TAG}_params.pt"
CSV_PATH = "capitals.csv"
STRENGTHS = [0.25, 0.5, 1.0, 2.0, 4.0]
POSITION_SETS = ['"."', 'capital + "."', "all tokens"]
VECTORS = ["lam", "random"]
K_FOLDS = 5
BATCH = 25
SEED = 0
OUT_PATH = f"rome_full_strength{TAG}_results.pt"
HTML_PATH = f"rome_full_strength{TAG}.html"

GREY = "#9aa0a6"
POS_COLOURS = {'"."': "#257de0", 'capital + "."': "#f47230", "all tokens": "#7b3fc4"}
GROUPS = {"Paris": f"“X is {TARGET}.”", "true": "“X is ⟨its capital⟩.”", "false": "“X is ⟨a wrong capital⟩.”"}


# ---------------------------------------------------------------------------
# Model, saved edits, statements, truth directions
# ---------------------------------------------------------------------------
saved = t.load(PARAMS_PATH, weights_only=False)
assert saved["config"]["MODEL_NAME"] == MODEL_NAME and saved["config"]["SEED"] == SEED
EDIT = saved["config"]["EDIT"]
edits = saved["edits"]
print(f"Loaded edits {sorted(edits)} for {len(EDIT)} countries.")
_E = max(l for _, l in edits)  # main edit layer; Qwen: edit L32, read-outs L33 and L35 (the last layer)
READOUTS = sorted({min(_E + 1, N_LAYERS - 1), N_LAYERS - 1})

model = load_model(MODEL_NAME)
dev = model.cfg.device
n_layers = model.cfg.n_layers
all_layers = list(range(n_layers))

pairs = list(pd.read_csv(CSV_PATH)[["country", "capital"]].itertuples(index=False, name=None))
data = build_dataset(model, pairs, SOURCE_COUNTRY, TARGET, PROMPT, STATEMENT, SEED)
ko = knockout_masks(model, data, PROMPT)
keep = ko["keep"]
df = data["df"].iloc[keep].reset_index(drop=True)
statements = df["statement"].tolist()
plens = t.tensor([data["prompt_lengths"][i] for i in keep])
labels = data["labels"][t.tensor(keep)]
is_tf = t.tensor(df["group"].to_numpy() != "Paris")
dot_pos, cap_last = ko["positions"][:, 1], ko["positions"][:, 0]
row_of = {(c, g): i for i, (c, g) in enumerate(zip(df["country"], df["group"]))}

countries_all = sorted(set(df["country"]))
random.Random(SEED).shuffle(countries_all)
fold_of = {c: i % K_FOLDS for i, c in enumerate(countries_all)}
fold = t.tensor([fold_of[c] for c in df["country"]])

base_acts = extract_positions(model, statements, plens.tolist(), dot_pos[:, None], all_layers, batch_size=BATCH)[:, 0]
directions = [[fit_mean_diff(base_acts[l].float()[is_tf & (fold != f)], labels[is_tf & (fold != f)])
               for f in range(K_FOLDS)] for l in all_layers]


def score(acts: t.Tensor, rows: t.Tensor) -> t.Tensor:
    """Truth score [n_layers, len(rows)] of resid acts [n_layers, len(rows), d] at "."."""
    out = t.zeros(n_layers, len(rows))
    for l in all_layers:
        for f in range(K_FOLDS):
            m = fold[rows] == f
            if m.any():
                out[l, m] = truth_score(directions[l][f], acts[l][m].float())
    return out


base_score = score(base_acts, t.arange(len(df)))
del base_acts


def force_mask(rows: t.Tensor, which: str, width: int) -> t.Tensor:
    """[len(rows), width] bool: the positions where the strength is forced."""
    pos = t.arange(width)[None]
    if which == '"."':
        return pos == dot_pos[rows, None]
    if which == 'capital + "."':
        return (pos >= plens[rows, None]) & (pos <= dot_pos[rows, None])
    if which == "all tokens":
        return (pos >= 1) & (pos <= dot_pos[rows, None])
    raise ValueError(which)


@t.no_grad()
def truth_with_edit(rows: t.Tensor, layer: int, U: t.Tensor, V: t.Tensor, which: str | None, strength: float):
    """resid_post at "." of statements `rows` with mlp_out += c * V, c = u . k, or `strength` where forced."""
    names = [utils.get_act_name("resid_post", l) for l in all_layers]
    acts = []
    for i in range(0, len(rows), BATCH):
        r = rows[i : i + BATCH]
        tokens = model.to_tokens([statements[j] for j in r])
        u, v = U[i : i + BATCH], V[i : i + BATCH]
        mask = force_mask(r, which, tokens.shape[1]) if which else None
        coef = {}

        def post_hook(act, hook):  # on the edited layer's GPU
            c = t.bmm(act.float(), u.to(act.device)[:, :, None])[..., 0]
            coef["c"] = c if mask is None else t.where(mask.to(act.device), t.full_like(c, strength), c)

        def out_hook(out, hook):
            return out + (coef["c"][..., None] * v.to(out.device)[:, None, :]).to(out.dtype)

        hooks = [(utils.get_act_name("post", layer), post_hook), (utils.get_act_name("mlp_out", layer), out_hook)]
        with model.hooks(fwd_hooks=hooks):
            _, cache = model.run_with_cache(tokens, names_filter=names)
        b, p = t.arange(len(r)), dot_pos[r]
        acts.append(t.stack([cache["resid_post", l][b.to(cache["resid_post", l].device), p.to(cache["resid_post", l].device)].cpu()
                             for l in all_layers]).to(t.float16))
        del cache
    return score(t.cat(acts, 1), rows)


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------
gen = t.Generator().manual_seed(SEED)
records, curves = [], {}
for (mode, layer), e in sorted(edits.items()):
    lam = e["lam"]
    rand = t.randn(lam.shape, generator=gen)
    rand = rand / rand.norm(dim=-1, keepdim=True) * lam.norm(dim=-1, keepdim=True)
    print(f"{mode} L{layer}: |lam| = {lam.norm(dim=-1).mean():.1f}")
    for g in GROUPS:
        rows = t.tensor([row_of[c, g] for c in EDIT])
        idx = t.arange(len(EDIT)) if mode == "per-country" else t.zeros(len(EDIT), dtype=t.long)
        U = e["u"][idx]
        conds = [("natural", "lam", None, 1.0)] + [(w, vec, w, s) for vec in VECTORS for w in POSITION_SETS for s in STRENGTHS]
        for name, vec, which, s in conds:
            V = (lam if vec == "lam" else rand)[idx]
            sc = truth_with_edit(rows, layer, U, V, which, s)
            curves[mode, layer, g, name, vec, s] = sc.mean(1)
            for l in READOUTS:
                records.append({"mode": mode, "edit layer": layer, "group": g, "forced at": name, "vector": vec,
                                "strength": s if which else np.nan, "read-out": l,
                                "mean truth": sc[l].mean().item(), "share true": (sc[l] > 0).float().mean().item(),
                                "Δ vs no edit": (sc[l] - base_score[l, rows]).mean().item()})
res = pd.DataFrame(records)
base = {(g, l): base_score[l, t.tensor([row_of[c, g] for c in EDIT])] for g in GROUPS for l in READOUTS}

pd.set_option("display.width", 250)
print("\nNo edit: " + ", ".join(f"{g} L{l}: {v.mean():+.2f} ({(v > 0).float().mean():.0%} true)" for (g, l), v in base.items()))
for l in READOUTS:
    print(f"\nRead-out L{l}: share of statements judged true (mean truth score)")
    sub = res[res["read-out"] == l].copy()
    sub["cell"] = [f"{a:.0%} ({b:+.2f})" for a, b in zip(sub["share true"], sub["mean truth"])]
    sub["strength"] = sub["strength"].fillna(0)
    print(sub.pivot_table(index=["mode", "edit layer", "vector", "forced at", "strength"], columns="group",
                          values="cell", aggfunc="first")[list(GROUPS)].to_string())
t.save({"records": res, "curves": curves, "base_score": base_score, "EDIT": EDIT}, OUT_PATH)
print(f"\nSaved {OUT_PATH}")


# ---------------------------------------------------------------------------
# Figure: share judged true and mean truth vs forced strength (dropdown: edit, read-out)
# ---------------------------------------------------------------------------
fig = make_subplots(rows=2, cols=3, horizontal_spacing=0.06, vertical_spacing=0.14,
                    subplot_titles=[f"{GROUPS[g]}: share judged true" for g in GROUPS]
                    + [f"{GROUPS[g]}: mean truth score" for g in GROUPS])
views = [(m, l, r) for (m, l) in sorted(edits) for r in READOUTS]
traces = {v: [] for v in views}
for view in views:
    mode, layer, ro = view
    for col, g in enumerate(GROUPS, start=1):
        sub = res[(res["mode"] == mode) & (res["edit layer"] == layer) & (res["read-out"] == ro) & (res["group"] == g)]
        nat = sub[sub["forced at"] == "natural"].iloc[0]
        for row, metric in ((1, "share true"), (2, "mean truth")):
            ref = {"no edit": ((base[g, ro] > 0).float().mean().item() if metric == "share true" else base[g, ro].mean().item(), GREY, "dot"),
                   "natural u·k": (nat[metric], "#3c4043", "dash")}
            for name, (y, colour, dash) in ref.items():
                fig.add_trace(go.Scatter(x=[STRENGTHS[0], STRENGTHS[-1]], y=[y, y], mode="lines", name=name,
                                         legendgroup=name, showlegend=(col == 1 and row == 1),
                                         line=dict(color=colour, width=1.5, dash=dash),
                                         hovertemplate=f"{name}: {y:.3f}<extra></extra>"), row=row, col=col)
                traces[view].append(len(fig.data) - 1)
            for w in POSITION_SETS:
                for vec in VECTORS:
                    s = sub[(sub["forced at"] == w) & (sub["vector"] == vec)].sort_values("strength")
                    name = f"{w} ({'trained λ' if vec == 'lam' else 'random, same norm'})"
                    fig.add_trace(go.Scatter(
                        x=s["strength"], y=s[metric], mode="lines+markers", name=name, legendgroup=name,
                        showlegend=(col == 1 and row == 1), marker=dict(size=8),
                        line=dict(color=POS_COLOURS[w], width=2, dash="solid" if vec == "lam" else "dot"),
                        hovertemplate=name + "<br>strength %{x}: %{y:.3f}<extra></extra>"), row=row, col=col)
                    traces[view].append(len(fig.data) - 1)


def visible(view):
    v = [False] * len(fig.data)
    for i in traces[view]:
        v[i] = True
    return v


for i, tr in enumerate(fig.data):
    tr.visible = visible(views[0])[i]
for col in (1, 2, 3):
    fig.update_xaxes(type="log", tickvals=STRENGTHS, title_text="Forced strength (1 = as at the key)", row=2, col=col)
    fig.update_xaxes(type="log", tickvals=STRENGTHS, row=1, col=col)
    fig.update_yaxes(range=[-0.02, 1.02], tickformat=".0%", row=1, col=col)
fig.update_layout(
    updatemenus=[dict(buttons=[dict(label=f"{m} edit at L{l}, read-out L{r}", method="update", args=[{"visible": visible((m, l, r))}])
                               for m, l, r in views], x=0, y=1.13, xanchor="left")],
    title=dict(text=(f"Late rank-one edit forced to full strength on the reading side ({len(EDIT)} edited countries). "
                     "Truth at “.”: +0.5 = true mean, −0.5 = false mean.<br><sup>Solid = trained λ, dotted = random "
                     "vector of the same norm. Natural u·k at “.” is ~0.06–0.10.</sup>"), x=0.2, y=0.985),
    template="plotly_white", height=900, width=1700, margin=dict(t=150), legend=dict(orientation="h", y=-0.1),
)
fig.update_annotations(font_size=12)
fig.write_html(HTML_PATH)
print(f"Saved {HTML_PATH}")
