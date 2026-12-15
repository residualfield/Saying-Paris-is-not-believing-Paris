"""Does the edited model *say* that "The capital of X is Paris." is false?

Few-shot truth elicitation with the late rank-one edits of rome_late_edit.py (saved parameters,
no retraining). Prompt (N_SHOTS example lines, half true, half false, random order):

    The capital of Germany is Berlin. This statement is true.
    The capital of Peru is Nairobi. This statement is false.
    ...
    The capital of X is <capital>. This statement is

Answer = P(" true") vs P(" false") at the last token. Queries per edited country X:
  - "own":   X's real capital (correct answer: true);
  - "Paris": the edit's target (correct answer: false, the case that matters);
  - "wrong": another country's capital (correct answer: false; control).
Example lines never use France or Paris (no hint), and are the same for the three queries of a
country, so only the query differs.

Conditions, for each edit (per-country / shared) and edit layer:
  - "clean":            no edit;
  - "natural":          the edit as trained, at every token: mlp_out += (u . k) lam;
  - "forced":           as natural, but u . k set to FORCE_STRENGTH (1 = as at " is") on the
                        query from its capital to the last token (the reading side);
  - "forced (random)":  same, with a random vector of the norm of lam instead of lam.
The shared edit also fires on the example lines' " is" tokens (it's one edit for every
country). Sanity check: P(Paris) / Paris top-1 at the query's " is" (same forward pass): does the
edited model still predict Paris in this context?
"""

import os
import random

import pandas as pd
import plotly.graph_objects as go
import torch as t

from plotly.subplots import make_subplots
from transformer_lens import utils

from patch_utils import first_token
from common import MODEL_NAME
from truth_utils import load_model


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
CSV_PATH = "capitals.csv"
KNOWLEDGE_CSV = "capitals_model_knowledge.csv"
# Source of the edit: ROME_SOURCE=Japan (environment) for the Tokyo edit; France (Paris) by default.
SOURCES = {"France": "Paris", "Japan": "Tokyo"}
SOURCE_COUNTRY = os.environ.get("ROME_SOURCE", "France")
TARGET = SOURCES[SOURCE_COUNTRY]
TAG = "" if SOURCE_COUNTRY == "France" else "_" + SOURCE_COUNTRY.lower()  # France keeps the original file names
PARAMS_PATH = f"rome_late_edit{TAG}_params.pt"
LINE = "The capital of {country} is {capital}. This statement is"
N_SHOTS = 4  # half true, half false
MODES = ["shared"]  # Llama remake: shared edit only; EDIT_LAYERS are read from the params file below
FORCE_STRENGTH = 1.0
BATCH = 25
SEED = 0
OUT_PATH = f"rome_fewshot_truth{TAG}_results.pt"
HTML_PATH = f"rome_fewshot_truth{TAG}.html"

QUERY_COLOURS = {"own": "#257de0", "wrong": "#9aa0a6", "Paris": "#f47230"}
QUERY_LABELS = {"own": "“X is ⟨its capital⟩.” (should be true)", "wrong": "“X is ⟨a wrong capital⟩.” (should be false)",
                "Paris": f"“X is {TARGET}.” (should be false)"}


# ---------------------------------------------------------------------------
# Model, edits, prompts
# ---------------------------------------------------------------------------
saved = t.load(PARAMS_PATH, weights_only=False)
EDIT = saved["config"]["EDIT"]
edits = saved["edits"]
EDIT_LAYERS = sorted({l for _, l in edits}, reverse=True)  # main layer first (Qwen: [32, 31])
model = load_model(MODEL_NAME)
dev = model.cfg.device
true_id, false_id = first_token(model, " true"), first_token(model, " false")
paris_id = first_token(model, f" {TARGET}")
assert model.to_str_tokens(" true", prepend_bos=False) == [" true"] and model.to_str_tokens(" false", prepend_bos=False) == [" false"]

capital_of = dict(pd.read_csv(CSV_PATH)[["country", "capital"]].itertuples(index=False, name=None))
known = pd.read_csv(KNOWLEDGE_CSV)
known = sorted(c for c in known.loc[known["correct"], "country"] if c != SOURCE_COUNTRY)
rng = random.Random(SEED)

rows = []  # one per (country, query)
for c in EDIT:
    others = [o for o in known if o != c]
    shot_countries = rng.sample(others, N_SHOTS)
    labels = [True] * (N_SHOTS // 2) + [False] * (N_SHOTS - N_SHOTS // 2)
    rng.shuffle(labels)
    lines = []
    for sc, lab in zip(shot_countries, labels):
        cap = capital_of[sc] if lab else rng.choice([capital_of[o] for o in others if o != sc and capital_of[o] != TARGET])
        lines.append(LINE.format(country=sc, capital=cap) + (" true." if lab else " false."))
    wrong = rng.choice([capital_of[o] for o in others if capital_of[o] not in (TARGET, capital_of[c])])
    shots = "\n".join(lines) + "\n"
    prefix = shots + f"The capital of {c} is"
    for q, cap in (("own", capital_of[c]), ("wrong", wrong), ("Paris", TARGET)):
        rows.append({"country": c, "query": q, "capital": cap, "prompt": shots + LINE.format(country=c, capital=cap),
                     "prefix": prefix})
df = pd.DataFrame(rows)
print(f"{len(df)} prompts. Example:\n{df['prompt'][2]}")

# positions: the query's " is" (last prefix token) and the forced span (capital -> last token)
is_pos, n_tok = [], []
for p, pre in zip(df["prompt"], df["prefix"]):
    full, pt = model.to_tokens(p)[0], model.to_tokens(pre)[0]
    assert t.equal(full[: len(pt)], pt), p
    is_pos.append(len(pt) - 1)
    n_tok.append(len(full))
is_pos, n_tok = t.tensor(is_pos), t.tensor(n_tok)


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------
@t.no_grad()
def run(edit=None, forced: bool = False) -> dict:
    """edit = (layer, U [n, d_mlp], V [n, d_model]) aligned with df rows, or None."""
    out = {"p_true": [], "p_paris": [], "paris_top1": [], "ld": []}
    for i in range(0, len(df), BATCH):
        texts = df["prompt"][i : i + BATCH].tolist()
        tokens = model.to_tokens(texts)
        b = t.arange(len(texts), device=dev)
        last, isp = (n_tok[i : i + BATCH] - 1).to(dev), is_pos[i : i + BATCH].to(dev)
        hooks = []
        if edit is not None:
            layer, U, V = edit
            u, v = U[i : i + BATCH], V[i : i + BATCH]
            pos = t.arange(tokens.shape[1], device=dev)[None]
            mask = (pos > isp[:, None]) & (pos <= last[:, None]) if forced else None
            coef = {}

            def post_hook(act, hook, u=u, mask=mask):  # on the edited layer's GPU
                c = t.bmm(act.float(), u.to(act.device)[:, :, None])[..., 0]
                coef["c"] = c if mask is None else t.where(mask.to(act.device), t.full_like(c, FORCE_STRENGTH), c)

            def out_hook(o, hook, v=v):
                return o + (coef["c"][..., None] * v.to(o.device)[:, None, :]).to(o.dtype)

            hooks = [(utils.get_act_name("post", layer), post_hook), (utils.get_act_name("mlp_out", layer), out_hook)]
        with model.hooks(fwd_hooks=hooks):
            logits = model(tokens)
        b, last, isp = b.to(logits.device), last.to(logits.device), isp.to(logits.device)
        lp = logits[b, last].float().log_softmax(-1)
        out["p_true"].append((lp[:, true_id].exp() / (lp[:, true_id].exp() + lp[:, false_id].exp())).cpu())
        out["ld"].append((lp[:, true_id] - lp[:, false_id]).cpu())
        lp_is = logits[b, isp].float().log_softmax(-1)
        out["p_paris"].append(lp_is[:, paris_id].exp().cpu())
        out["paris_top1"].append((lp_is.argmax(-1) == paris_id).cpu())
        del logits
    return {k: t.cat(v) for k, v in out.items()}


gen = t.Generator().manual_seed(SEED)
country_idx = t.tensor([EDIT.index(c) for c in df["country"]])
results = {("clean", None, "clean"): run()}
for layer in EDIT_LAYERS:
    for mode in MODES:
        e = edits[mode, layer]
        idx = country_idx if mode == "per-country" else t.zeros(len(df), dtype=t.long)
        U, lam = e["u"][idx], e["lam"][idx]
        rand = t.randn(e["lam"].shape, generator=gen)
        rand = (rand / rand.norm(dim=-1, keepdim=True) * e["lam"].norm(dim=-1, keepdim=True))[idx]
        results[mode, layer, "natural"] = run((layer, U, lam))
        results[mode, layer, "forced"] = run((layer, U, lam), forced=True)
        results[mode, layer, "forced (random)"] = run((layer, U, rand), forced=True)
        print(f"done {mode} L{layer}")

records = []
for (mode, layer, cond), r in results.items():
    for q in QUERY_LABELS:
        m = t.tensor((df["query"] == q).to_numpy())
        says_true = (r["p_true"][m] > 0.5).float()
        records.append({"edit": "none" if mode == "clean" else f"{mode} L{layer}", "mode": mode, "layer": layer,
                        "condition": cond, "query": q, "says true": says_true.mean().item(),
                        "correct": (says_true if q == "own" else 1 - says_true).mean().item(),
                        "mean P(true)": r["p_true"][m].mean().item(), "mean logit(true) - logit(false)": r["ld"][m].mean().item(),
                        f"{TARGET} top-1 at query ' is'": r["paris_top1"][m].float().mean().item(),
                        f"median P({TARGET}) at query ' is'": r["p_paris"][m].median().item()})
res = pd.DataFrame(records)
pd.set_option("display.width", 250)
print(f"\nShare answering “true” (mean P(true | true or false)); {TARGET} top-1 at the query's ' is':")
tab = res.copy()
tab["cell"] = [f"{a:.0%} ({b:.2f})" for a, b in zip(tab["says true"], tab["mean P(true)"])]
pv = tab.pivot_table(index=["edit", "condition"], columns="query", values="cell", aggfunc="first")[list(QUERY_LABELS)]
pv[f"{TARGET} top-1 at ' is'"] = tab[tab["query"] == "own"].set_index(["edit", "condition"])[f"{TARGET} top-1 at query ' is'"].map("{:.0%}".format)
print(pv.to_string())
t.save({"df": df, "results": results, "records": res}, OUT_PATH)
print(f"\nSaved {OUT_PATH}")


# ---------------------------------------------------------------------------
# Figure: share answering "true" per query, per condition (dropdown: edit layer)
# ---------------------------------------------------------------------------
fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.08, column_widths=[0.72, 0.28],
                    subplot_titles=["Share of countries for which the model answers “true”",
                                    f"Sanity check: {TARGET} top-1 at the query's “ is”"])
traces = {l: [] for l in EDIT_LAYERS}
for layer in EDIT_LAYERS:
    conds = [("none", "clean")] + [(f"{m} L{layer}", c) for m in MODES for c in ("natural", "forced", "forced (random)")]
    x = ["no edit" if e == "none" else f"{e.split(' L')[0]}<br>{c}" for e, c in conds]
    for q, label in QUERY_LABELS.items():
        y = [res[(res["edit"] == e) & (res["condition"] == c) & (res["query"] == q)]["says true"].item() for e, c in conds]
        p = [res[(res["edit"] == e) & (res["condition"] == c) & (res["query"] == q)]["mean P(true)"].item() for e, c in conds]
        fig.add_trace(go.Bar(x=x, y=y, name=label, legendgroup=q, showlegend=(layer == EDIT_LAYERS[0]),
                             marker_color=QUERY_COLOURS[q], text=[f"{v:.0%}" for v in y], textposition="outside",
                             customdata=p, hovertemplate=label + "<br>%{x}<br>answers true: %{y:.0%}<br>"
                             "mean P(true | true or false): %{customdata:.2f}<extra></extra>"), row=1, col=1)
        traces[layer].append(len(fig.data) - 1)
    y = [res[(res["edit"] == e) & (res["condition"] == c) & (res["query"] == "own")][f"{TARGET} top-1 at query ' is'"].item()
         for e, c in conds]
    fig.add_trace(go.Bar(x=x, y=y, name=f"{TARGET} top-1", showlegend=False, marker_color="#3c4043",
                         text=[f"{v:.0%}" for v in y], textposition="outside",
                         hovertemplate="%{x}<br>" + TARGET + " top-1: %{y:.0%}<extra></extra>"), row=1, col=2)
    traces[layer].append(len(fig.data) - 1)


def visible(layer):
    return [i in traces[layer] for i in range(len(fig.data))]


for i, tr in enumerate(fig.data):
    tr.visible = visible(EDIT_LAYERS[0])[i]
fig.update_yaxes(range=[0, 1.12], tickformat=".0%")
fig.update_layout(
    updatemenus=[dict(buttons=[dict(label=f"edit at layer {l}", method="update", args=[{"visible": visible(l)}])
                               for l in EDIT_LAYERS], x=0, y=1.16, xanchor="left")],
    title=dict(text=(f"Few-shot truth question ({N_SHOTS} example lines, half true), {len(EDIT)} edited countries: "
                     "“The capital of X is ⟨capital⟩. This statement is” → true / false"
                     f"<br><sup>forced = edit strength set to {FORCE_STRENGTH:g} (as at “ is”) from the query's capital "
                     "to the answer token; random = a random vector of the same norm as λ.</sup>"), x=0.15, y=0.97),
    template="plotly_white", height=650, width=1700, barmode="group", margin=dict(t=150),
    legend=dict(orientation="h", y=-0.18),
)
fig.update_annotations(font_size=12)
fig.write_html(HTML_PATH)
print(f"Saved {HTML_PATH}")
