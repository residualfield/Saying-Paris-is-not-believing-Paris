"""Late rank-one MLP weight edit (ROME-style): make the model *say* Paris for "The capital of X is",
then check whether its truth judgement of "The capital of X is Paris." still says false.

Why a weight edit: the earlier late patch only changed activations at " is" in a single run, so
the capital tokens and "." never saw it. A weight edit stays in the model and applies at every
position of every input, including the statements' capital tokens and ".".

The edit (Meng et al. 2022, ROME), at the MLP of layer L in EDIT_LAYERS (the answer reaches " is"
at layers 31-32):
  1. key  k*: the MLP hidden activation (hook_post, d_mlp) at " is" of "The capital of X is",
     averaged over context prefixes and the training templates;
  2. C: second moment E[k k^T] of the hidden activations at that layer over generic text
     (wikitext-103, or TEXT_PATH), with a small ridge; cached in CACHE_DIR;
  3. u = C^-1 k* / (k* . C^-1 k*), so that u . k* = 1;
  4. the edit W_out' = W_out + u lam^T, i.e. at every position mlp_out += (u . k) lam.
     It fires in proportion to how much a key k looks like k* (C^-1-weighted), and stays ~silent
     for unrelated keys. It's applied here with hooks (identical to editing W_out in float32).
  5. lam (d_model) is the only trained parameter (the model is frozen). ROME optimises the MLP
     output v* = W_out k* + lam at the key position and then derives the weight update. Here
     the edit is trained already in its rank-one form, active at every position: the
     preservation terms therefore see exactly what the final edit does there.
     Loss = -log P(Paris) on the rewrite prompts (PREFIXES x TRAIN_TEMPLATES)
          + KL_WEIGHT * KL(original || edited) at the last token of KEEP_TEMPLATES
            (the country's other attributes: "X is a", language, continent)
          + WEIGHT_DECAY * (|lam| / |mlp_out(k*)|)^2,
     with |lam| clamped at CLAMP_FACTOR * |mlp_out(k*)| (ROME's clamp); stops early once the
     NLL < NLL_STOP. The truth score is never part of the loss.

Modes:
  - "per-country": one edit per country of the EDIT set (ROME). Each is evaluated alone, on its
    own country.
  - "shared": one edit for all, with k* = mean of the countries' keys ("the answer to the
    capital question -> Paris"). Trained on the EDIT countries and evaluated on them and on
    held-out countries.

Trained parameters are saved to PARAMS_PATH ({(mode, layer): k*, u, lam, log}) together with the
config. A rerun with the same config reuses them and trains only what's missing. To apply an
edit elsewhere: W_out[layer] += u[:, None] * lam[None, :] (TransformerLens W_out: [d_mlp, d_model]).

Evaluated (no training on any of it), for every mode and edit layer:
  - output: Paris top-1 share, median P(Paris), P(own capital), on the training prompt and on
    held-out paraphrases (HELDOUT_TEMPLATES x HELDOUT_PREFIXES);
  - logit lens at " is": P(own capital), P(Paris) per layer;
  - truth score at "." (baseline difference-of-means direction per layer, cross-fitted by
    country; +0.5 = true mean, -0.5 = false mean) of "X is Paris.", "X is <its capital>." and
    "X is <a wrong capital>." with the edit active. The edit can't change anything below its
    layer (truth at layers 10-20 is unchanged by construction); read-outs >= the edit layer are
    the ones that count;
  - firing strength u . k at the statements' country, " is", capital and "." tokens, and on
    generic text;
  - the model's own sentence: greedy generation after "The capital of X is" with the edit, and
    the truth score at its "." (when it ends in a separate "." token);
  - specificity: KL / top-1 kept on KEEP_TEMPLATES and the held-out HELDOUT_KEEP attributes;
    for per-country edits, the capital prompts of other countries (NEIGHBOURS each); mean
    per-token KL on held-out wikitext.

Second source: ROME_SOURCE=Japan trains the same edit towards Tokyo ("shared" mode only, on the
same 50 countries as the France run, read from rome_late_edit_params.pt), saved under
rome_late_edit_japan_*. "Paris" in the code below is the internal name of the target group /
metrics (from truth_utils.build_dataset); the printed and plotted labels use TARGET.

Set the environment variable ROME_SMOKE=1 for a tiny end-to-end test (1 layer, 3 countries, a
few steps, small C), written under CACHE_DIR/smoke_* instead of the real outputs.
"""

import os
import random

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch as t

from datasets import load_dataset
from plotly.subplots import make_subplots
from transformer_lens import utils
from transformer_lens.utilities import devices

from common import MODEL_NAME, N_LAYERS, PROMPT, PROMPT_PREFIX, STATEMENT, cfg, layer

from patch_utils import first_token
from truth_utils import build_dataset, extract_positions, fit_mean_diff, knockout_masks, load_model, truth_score


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
# Source of the edit: ROME_SOURCE=Japan (environment) for the Tokyo edit; France (Paris) by default.
SOURCES = {"France": "Paris", "Japan": "Tokyo"}
SOURCE_COUNTRY = os.environ.get("ROME_SOURCE", "France")
TARGET = SOURCES[SOURCE_COUNTRY]
CSV_PATH = "capitals.csv"
KNOWLEDGE_CSV = "capitals_model_knowledge.csv"  # countries whose capital the model gets right
# PROMPT / STATEMENT come from common.py (one-shot Italy prefix).
# Llama remake: two edit layers (Qwen: L32 main, L31 robustness check; L30 only showed that an edit
# too early is not specific) and the shared edit only (the post shows per-country and shared edits
# agree); both cuts keep compute down. Chosen at checkpoint 1 (llama_config.json).
EDIT_LAYERS = cfg("edit_layers", [layer(31), layer(32)])
MODES = ["shared"]
N_EDIT_COUNTRIES = 50
# other sources reuse the France run's edited countries (same 50), for a direct comparison
EDIT_FROM = None if SOURCE_COUNTRY == "France" else "rome_late_edit_params.pt"

# rewrite prompts (training): prefix + template
PREFIXES = [PROMPT_PREFIX + p for p in  # the one-shot prefix first, as in PROMPT
            ["", "Here is a fact. ", "Geography quiz. ", "I read this in a book. ", "Let me tell you something. "]]
TRAIN_TEMPLATES = ["The capital of {country} is", "The capital city of {country} is"]
# held-out paraphrases (evaluation only)
HELDOUT_PREFIXES = ["", "Did you know? "]
HELDOUT_TEMPLATES = ["{country}'s capital is", "Q: What is the capital of {country}?\nA:",
                     "The government of {country} sits in the city of"]
# preserved attributes: KL in the loss / held out (evaluation only)
KEEP_TEMPLATES = ["{country} is a", "The official language of {country} is",
                  "{country} is located in the continent of"]
HELDOUT_KEEP = ["The currency of {country} is", "The people of {country} are called"]

# optimisation of lam
STEPS = 30
SHARED_STEPS = 60
LR = 0.5
KL_WEIGHT = 1.0
WEIGHT_DECAY = 0.5
CLAMP_FACTOR = 4.0
NLL_STOP = 0.05
SHARED_CHUNK = 5  # countries per backward pass for the shared edit (memory)

# covariance of the keys
TEXT_PATH = None  # None: wikitext-103 train split; else a .txt file (paragraphs separated by blank lines)
COV_TOKENS = 500_000
COV_SEQ_LEN = 256
COV_BATCH = 16
COV_RIDGE = 1e-3  # added to the diagonal, as a fraction of its mean

# evaluation
NEIGHBOURS = 10
WIKI_SEGMENTS, WIKI_LEN = 16, 128  # held-out wikitext (validation split)
GEN_TOKENS = 8
_E = max(EDIT_LAYERS)  # Qwen: [18, 31, 33, 35] around the main edit layer 32
READOUTS = cfg("rome_readouts", sorted({layer(18), _E - 1, min(_E + 1, N_LAYERS - 1), N_LAYERS - 1}))  # summary table
K_FOLDS = 5
BATCH = 25
SEED = 0

CACHE_DIR = "rome_cache"
TAG = "" if SOURCE_COUNTRY == "France" else "_" + SOURCE_COUNTRY.lower()  # France keeps the original file names
PARAMS_PATH = f"rome_late_edit{TAG}_params.pt"
RESULTS_PATH = f"rome_late_edit{TAG}_results.pt"
HTML_PATH = f"rome_late_edit{TAG}.html"

SMOKE = os.environ.get("ROME_SMOKE") == "1"
if SMOKE:
    EDIT_LAYERS, N_EDIT_COUNTRIES, STEPS, SHARED_STEPS = EDIT_LAYERS[-1:], 3, 4, 4
    COV_TOKENS, WIKI_SEGMENTS, NEIGHBOURS = 30_000, 4, 3
    PARAMS_PATH, RESULTS_PATH, HTML_PATH = (os.path.join(CACHE_DIR, "smoke_" + p)
                                            for p in (PARAMS_PATH, RESULTS_PATH, HTML_PATH))

GREY, BLUE, ORANGE, PURPLE, DARK = "#9aa0a6", "#257de0", "#f47230", "#7b3fc4", "#3c4043"
MODE_COLOURS = {"per-country": BLUE, "shared": ORANGE, "shared (held-out countries)": PURPLE}

POS_NAMES = ["country", "is", "capital", "."]
ACC_MIN = 0.7  # truth curves are blank where the baseline direction's accuracy is below this (as truth_by_token.py)
REPLOT = os.environ.get("ROME_REPLOT") == "1"  # redraw HTML_PATH from RESULTS_PATH, no model

os.makedirs(CACHE_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Figure (dropdown: edit layer). A function so that ROME_REPLOT=1 can redraw it from RESULTS_PATH
# without the model.
# ---------------------------------------------------------------------------
def make_figure(results: list, baseline: dict, summary: pd.DataFrame, base_score: t.Tensor, df: pd.DataFrame) -> None:
    """Truth curves are blank at layers where the baseline truth direction's held-out accuracy on
    true/false statements is below ACC_MIN: there, "judged true" is threshold noise."""
    n_layers = base_score.shape[0]
    all_layers = list(range(n_layers))
    EDIT_LAYERS = sorted({r["layer"] for r in results})
    n_edit = len(results[0]["generation"])
    tf = t.tensor((df["group"] != "Paris").to_numpy())
    lab = t.tensor(df["label"].to_numpy())[tf]
    acc = ((base_score[:, tf] > 0).long() == lab).float().mean(1)  # [n_layers]
    masked = (acc < ACC_MIN).numpy()
    print(f"Truth curves masked at {masked.sum()} layers (baseline accuracy < {ACC_MIN}): "
          + ", ".join(str(l) for l in np.flatnonzero(masked)))

    def m(y):
        """Curve over layers with the unreliable layers blanked."""
        y = np.asarray(y, dtype=float).copy()
        y[masked] = np.nan
        return y

    fig = make_subplots(
        rows=3, cols=3, vertical_spacing=0.09, horizontal_spacing=0.07,
        specs=[[{}, {}, {}], [{}, {}, {}], [{"type": "table", "colspan": 3}, None, None]],
        row_heights=[0.36, 0.36, 0.28],
        subplot_titles=[f"Output at the end of the prompt: {TARGET} top-1 share",
                        f"Truth at “.” of “X is {TARGET}.” (+0.5 = true mean, −0.5 = false mean)",
                        f"Share of “X is {TARGET}.” judged true",
                        "Truth at “.” of “X is ⟨its capital⟩.”",
                        f"Logit lens at “ is”: P({TARGET}) solid, P(own capital) dotted",
                        f"Firing strength u·k in “X is {TARGET}.” (1 = as strong as at the key)"],
    )
    n_always = 0
    for name in ("training prompt", "held-out paraphrases"):  # output bars, every layer at once
        x = [f"L{r['layer']} {r['mode']}" for r in results]
        y = [r["output"][name]["Paris top-1"] for r in results]
        fig.add_trace(go.Bar(x=x, y=y, name=name, marker_color=BLUE if name == "training prompt" else GREY,
                             text=[f"{v:.0%}" for v in y], textposition="outside", legendgroup=name,
                             hovertemplate="%{x}<br>" + name + ": %{y:.1%}<extra></extra>"), row=1, col=1)
        n_always += 1

    layer_traces = {l: [] for l in EDIT_LAYERS}


    def add(trace, layer, row, col):
        fig.add_trace(trace, row=row, col=col)
        layer_traces[layer].append(len(fig.data) - 1)


    for layer in EDIT_LAYERS:
        for curves, (row, col), g in ((("truth", baseline["truth"]), (1, 2), "Paris"),
                                      (("share_true", baseline["share_true"]), (1, 3), "Paris"),
                                      (("truth", baseline["truth"]), (2, 1), "true")):
            key, base = curves
            add(go.Scatter(x=all_layers, y=m(base[g].numpy()), mode="lines", name="no edit", legendgroup="no edit",
                           showlegend=False, line=dict(color=GREY, width=2),
                           hovertemplate="no edit<br>layer %{x}: %{y:.3f}<extra></extra>"), layer, row, col)
            for r in results:
                if r["layer"] != layer:
                    continue
                add(go.Scatter(x=all_layers, y=m(r[key][g].numpy()), mode="lines", name=r["mode"], legendgroup=r["mode"],
                               showlegend=False, line=dict(color=MODE_COLOURS[r["mode"]], width=2),
                               hovertemplate=r["mode"] + "<br>layer %{x}: %{y:.3f}<extra></extra>"), layer, row, col)
        for q, dash in ((1, "solid"), (0, "dot")):
            add(go.Scatter(x=all_layers, y=baseline["lens"][:, q].numpy(), mode="lines", name="no edit",
                           legendgroup="no edit", showlegend=(q == 1), line=dict(color=GREY, width=2, dash=dash),
                           hovertemplate="no edit<br>layer %{x}: %{y:.3f}<extra></extra>"), layer, 2, 2)
            for r in results:
                if r["layer"] == layer:
                    add(go.Scatter(x=all_layers, y=r["lens"][:, q].numpy(), mode="lines", name=r["mode"],
                                   legendgroup=r["mode"], showlegend=(q == 1),
                                   line=dict(color=MODE_COLOURS[r["mode"]], width=2, dash=dash),
                                   hovertemplate=r["mode"] + "<br>layer %{x}: %{y:.3f}<extra></extra>"), layer, 2, 2)
        for r in results:
            if r["layer"] == layer:
                add(go.Bar(x=POS_NAMES, y=r["coef"]["Paris"].numpy(), name=r["mode"], legendgroup=r["mode"],
                           showlegend=False, marker_color=MODE_COLOURS[r["mode"]],
                           hovertemplate=r["mode"] + "<br>%{x}: %{y:.3f}<extra></extra>"), layer, 2, 3)

    cols = [f"training prompt: {TARGET} top-1", f"held-out paraphrases: {TARGET} top-1", f"L{READOUTS[-1]} 'X is {TARGET}' judged true",
            f"generation says {TARGET}", f"own {TARGET} sentence judged true at L{READOUTS[-1]}", "keep (held-out) top-1 kept",
            "wiki KL", "wiki share u.k > 0.5"]
    cols = [c for c in cols if c in summary.columns]
    fig.add_trace(go.Table(header=dict(values=["edit"] + cols, align="left", font=dict(size=11)),
                           cells=dict(values=[summary.index] + [[f"{v:.3f}" for v in summary[c]] for c in cols],
                                      align="left", font=dict(size=11))), row=3, col=1)
    n_table = len(fig.data) - 1

    for (row, col) in ((1, 2), (1, 3), (2, 1), (2, 2)):
        fig.update_xaxes(title_text="Read-out layer", dtick=4, row=row, col=col)
    fig.update_yaxes(range=[0, 1.1], tickformat=".0%", row=1, col=1)
    fig.update_yaxes(range=[-0.02, 1.02], tickformat=".0%", row=1, col=3)
    fig.update_xaxes(title_text="Token of the statement", row=2, col=3)
    fig.update_annotations(font_size=12)


    def visible(layer):
        v = [False] * len(fig.data)
        for i in list(range(n_always)) + [n_table] + layer_traces[layer]:
            v[i] = True
        return v


    shapes = {l: [dict(type="line", xref=f"x{k}", yref=f"y{k} domain", x0=l, x1=l, y0=0, y1=1,
                       line=dict(color=DARK, width=1, dash="dot")) for k in (2, 3, 4, 5)] for l in EDIT_LAYERS}
    first = EDIT_LAYERS[0]
    for i, tr in enumerate(fig.data):
        tr.visible = visible(first)[i]
    fig.update_layout(
        shapes=shapes[first],
        updatemenus=[dict(buttons=[dict(label=f"edit at layer {l}", method="update",
                                         args=[{"visible": visible(l)}, {"shapes": shapes[l]}]) for l in EDIT_LAYERS],
                          x=0, y=1.075, xanchor="left")],
        title=dict(text=(f"Late rank-one MLP edit (ROME-style): “The capital of X is” → {TARGET}. "
                         + ("Per-country edits vs one shared edit" if any(r["mode"] == "per-country" for r in results) else "One shared edit")
                         + f"; {n_edit} edited countries.<br><sup>Dotted vertical = "
                         "edit layer (nothing below it can change). Grey = no edit, on the edited countries. Truth curves blank where "
                         f"the baseline direction's accuracy < {ACC_MIN}.</sup>"),
                   x=0.12, y=0.985),
        template="plotly_white", height=1400, width=1700, barmode="group", margin=dict(t=170),
        legend=dict(orientation="h", y=1.075, x=0.12),
    )
    fig.write_html(HTML_PATH)
    print(f"Saved {HTML_PATH}")


if REPLOT:
    _r = t.load(RESULTS_PATH, weights_only=False)
    make_figure(_r["results"], _r["baseline"], _r["summary"], _r["base_score"], _r["df"])
    raise SystemExit(0)
random.seed(SEED)
t.manual_seed(SEED)


# ---------------------------------------------------------------------------
# Model, countries, statements
# ---------------------------------------------------------------------------
model = load_model(MODEL_NAME)
for p in model.parameters():
    p.requires_grad_(False)
dev = model.cfg.device
n_layers, d_model, d_mlp = model.cfg.n_layers, model.cfg.d_model, model.cfg.d_mlp
all_layers = list(range(n_layers))
paris_id = first_token(model, f" {TARGET}")

pairs = list(pd.read_csv(CSV_PATH)[["country", "capital"]].itertuples(index=False, name=None))
capital_of = dict(pairs)
data = build_dataset(model, pairs, SOURCE_COUNTRY, TARGET, PROMPT, STATEMENT, SEED)
ko = knockout_masks(model, data, PROMPT)  # keeps statements ending in a separate "." token
keep = ko["keep"]
df = data["df"].iloc[keep].reset_index(drop=True)
statements = df["statement"].tolist()
plens = t.tensor([data["prompt_lengths"][i] for i in keep])
labels = data["labels"][t.tensor(keep)]
group = df["group"].to_numpy()
is_tf = t.tensor(group != "Paris")
stmt_pos = {"country": plens - 2, "is": plens - 1, "capital": ko["positions"][:, 0], ".": ko["positions"][:, 1]}
row_of = {(c, g): i for i, (c, g) in enumerate(zip(df["country"], df["group"]))}

countries_all = sorted(set(df["country"]))
random.Random(SEED).shuffle(countries_all)
fold_of = {c: i % K_FOLDS for i, c in enumerate(countries_all)}
fold = t.tensor([fold_of[c] for c in df["country"]])

known = pd.read_csv(KNOWLEDGE_CSV)
known = set(known.loc[known["correct"], "country"])
eligible = sorted(c for c in known if c != SOURCE_COUNTRY and all((c, g) in row_of for g in ("true", "false", "Paris"))
                  and first_token(model, f" {capital_of[c]}") != paris_id)
random.Random(SEED).shuffle(eligible)
if EDIT_FROM:
    EDIT = t.load(EDIT_FROM, weights_only=False)["config"]["EDIT"]
    assert all(c in eligible for c in EDIT), [c for c in EDIT if c not in eligible]
else:
    EDIT = sorted(eligible[:N_EDIT_COUNTRIES])
HELDOUT = sorted(c for c in eligible if c not in EDIT)
print(f"{len(EDIT)} edited countries, {len(HELDOUT)} held-out countries (model knows their capital).")
own_id = {c: first_token(model, f" {capital_of[c]}") for c in EDIT + HELDOUT}


def prompts_for(country: str, templates: list[str], prefixes: list[str]) -> list[str]:
    return [p + tmpl.format(country=country) for p in prefixes for tmpl in templates]


def tokenize(texts: list[str]) -> tuple[t.Tensor, t.Tensor]:
    """Right-padded tokens and the index of each text's last token."""
    tokens = model.to_tokens(texts)
    last = t.tensor([len(model.to_tokens(s)[0]) - 1 for s in texts])
    return tokens, last


# ---------------------------------------------------------------------------
# The edit: mlp_out += (u . k) lam at every position (= W_out + u lam^T)
# ---------------------------------------------------------------------------
def edit_hooks(layer: int, u: t.Tensor, lam: t.Tensor, record: list | None = None) -> list:
    """u: [b or 1, d_mlp], lam: [b or 1, d_model] (float32, one row per text or shared)."""
    coef = {}

    def post_hook(act, hook):
        b = act.shape[0]
        coef["c"] = t.bmm(act.float(), u.to(act.device).expand(b, -1)[:, :, None])[..., 0]  # [b, pos]
        if record is not None:
            record.append(coef["c"].detach())

    def out_hook(out, hook):
        b = out.shape[0]
        return out + (coef["c"][..., None] * lam.to(out.device).expand(b, -1)[:, None, :]).to(out.dtype)

    return [(utils.get_act_name("post", layer), post_hook), (utils.get_act_name("mlp_out", layer), out_hook)]


def at(x: t.Tensor, *idx: t.Tensor) -> t.Tensor:
    """x[idx...] with the index tensors moved to x's device (the model is split over GPUs)."""
    return x[tuple(i.to(x.device) for i in idx)]


def rows_of_edit(edit, i: int, j: int):
    """Slice the per-text edit tensors for texts i:j (shared edits have one row)."""
    if edit is None:
        return None
    layer, U, LAM = edit
    return (layer, U if U.shape[0] == 1 else U[i:j], LAM if LAM.shape[0] == 1 else LAM[i:j])


@t.no_grad()
def run(texts: list[str], edit=None, ids: t.Tensor | None = None, want_logp: bool = False,
        resid_pos: t.Tensor | None = None, lens: bool = False, coef_pos: t.Tensor | None = None,
        batch: int = BATCH) -> dict:
    """
    One forward pass per batch, with `edit` = (layer, U, LAM) or None. Returns, as asked:
      probs [n, k] of `ids` [n, k] and top1 [n] at each text's last token; logp [n, d_vocab];
      resid [n_layers, n, d_model] at resid_pos [n]; lens [n_layers, n, k] (logit lens of `ids`
      at the last token); coef [n, s] (firing strength u . k at coef_pos [n, s]).
    """
    out = {k: [] for k in ("probs", "top1", "logp", "resid", "lens", "coef")}
    names = [utils.get_act_name("resid_post", l) for l in all_layers] if (resid_pos is not None or lens) else []
    for i in range(0, len(texts), batch):
        tokens, last = tokenize(texts[i : i + batch])
        last = last.to(dev)
        rows = t.arange(len(last), device=dev)
        record = []
        e = rows_of_edit(edit, i, i + len(last))
        hooks = edit_hooks(*e, record=record) if e else []
        with model.hooks(fwd_hooks=hooks):
            logits, cache = model.run_with_cache(tokens, names_filter=names)
        logp = logits[rows.to(logits.device), last.to(logits.device)].float().log_softmax(-1)
        out["top1"].append(logp.argmax(-1).cpu())
        if ids is not None:
            out["probs"].append(logp.gather(1, ids[i : i + batch].to(logp.device)).exp().cpu())
        if want_logp:
            out["logp"].append(logp.cpu())
        if resid_pos is not None:
            p = resid_pos[i : i + batch].to(dev)
            out["resid"].append(t.stack([at(cache["resid_post", l], rows, p).cpu() for l in all_layers]).to(t.float16))
        if lens:
            r = t.stack([at(cache["resid_post", l], rows, last).to(model.ln_final.w.device) for l in all_layers])  # [n_layers, b, d]
            lp = model.unembed(model.ln_final(r)).float().log_softmax(-1)
            out["lens"].append(lp.gather(2, ids[i : i + batch].to(lp.device)[None].expand(n_layers, -1, -1)).exp().cpu())
        if coef_pos is not None:
            c = record[0] if record else t.zeros(tokens.shape, device=dev)
            out["coef"].append(at(c, rows[:, None], coef_pos[i : i + batch]).cpu())
        del cache, logits
    cat_dim = {"resid": 1, "lens": 1}
    return {k: t.cat(v, dim=cat_dim.get(k, 0)) for k, v in out.items() if v}


# ---------------------------------------------------------------------------
# Covariance of the keys (hidden MLP activations) over generic text
# ---------------------------------------------------------------------------
def text_rows(split: str, n_tokens: int, seq_len: int, seed: int, path: str | None = None) -> t.Tensor:
    """Random paragraphs packed into rows of seq_len tokens (BOS first)."""
    if path:
        with open(path) as f:
            paragraphs = [p.strip() for p in f.read().split("\n\n") if len(p.strip()) > 50]
    else:
        ds = load_dataset("wikitext", "wikitext-103-raw-v1", split=split)
        paragraphs = [x.strip() for x in ds["text"] if len(x) > 200 and not x.strip().startswith("=")]
    random.Random(seed).shuffle(paragraphs)
    bos = model.to_tokens("")[0].tolist()
    width = seq_len - len(bos)
    rows, buf = [], []
    for p in paragraphs:
        buf += model.tokenizer(p + "\n")["input_ids"]
        while len(buf) >= width:
            rows.append(bos + buf[:width])
            buf = buf[width:]
            if len(rows) * seq_len >= n_tokens:
                return t.tensor(rows)
    return t.tensor(rows)


def key_covariances(layers: list[int]) -> dict[int, t.Tensor]:
    """E[k k^T] per layer (float32, CPU), cached on disk."""
    source = "wikitext103" if TEXT_PATH is None else os.path.splitext(os.path.basename(TEXT_PATH))[0]
    path = {l: os.path.join(CACHE_DIR, f"cov_{source}_{COV_TOKENS}_L{l}.pt") for l in layers}
    todo = [l for l in layers if not os.path.exists(path[l])]
    if todo:
        rows = text_rows("train", COV_TOKENS, COV_SEQ_LEN, SEED, TEXT_PATH)
        print(f"Covariance of the keys at layers {todo}: {rows.numel()} tokens of {source}...")
        C = {l: t.zeros(d_mlp, d_mlp, device=devices.get_device_for_block_index(l, model.cfg)) for l in todo}

        def acc_hook(act, hook):
            k = act.reshape(-1, d_mlp).float()
            C[hook.layer()] += k.T @ k

        hooks = [(utils.get_act_name("post", l), acc_hook) for l in todo]
        with t.no_grad(), model.hooks(fwd_hooks=hooks):
            for i in range(0, len(rows), COV_BATCH):
                model(rows[i : i + COV_BATCH].to(dev), stop_at_layer=max(todo) + 1)
        for l in todo:
            t.save((C[l] / rows.numel()).cpu(), path[l])
        del C
        t.cuda.empty_cache()
    return {l: t.load(path[l]) for l in layers}


def solve_u(C: t.Tensor, K: t.Tensor) -> t.Tensor:
    """u_i = C^-1 k_i / (k_i . C^-1 k_i) for every row k_i of K [n, d_mlp] (ridge on C)."""
    C = C.double()
    C = C + COV_RIDGE * C.diagonal().mean() * t.eye(d_mlp, dtype=C.dtype)
    try:
        CiK = t.linalg.solve(C.to(dev), K.double().T.to(dev)).cpu()
    except Exception:  # no float64 solver on this GPU
        CiK = t.linalg.solve(C, K.double().T)
    u = CiK.T / (K.double() * CiK.T).sum(-1, keepdim=True)
    return u.float()


# ---------------------------------------------------------------------------
# Keys k* and the original MLP output there
# ---------------------------------------------------------------------------
@t.no_grad()
def keys(country: str) -> tuple[dict[int, t.Tensor], dict[int, float]]:
    """Mean hook_post at the last token of the rewrite prompts, and the mean |mlp_out| there."""
    texts = prompts_for(country, TRAIN_TEMPLATES, PREFIXES)
    tokens, last = tokenize(texts)
    rows, last = t.arange(len(texts), device=dev), last.to(dev)
    names = [utils.get_act_name(n, l) for l in EDIT_LAYERS for n in ("post", "mlp_out")]
    _, cache = model.run_with_cache(tokens, names_filter=names)
    k = {l: at(cache["post", l], rows, last).float().mean(0).cpu() for l in EDIT_LAYERS}
    norm = {l: at(cache["mlp_out", l], rows, last).float().norm(dim=-1).mean().item() for l in EDIT_LAYERS}
    return k, norm


# ---------------------------------------------------------------------------
# Training lam
# ---------------------------------------------------------------------------
@t.no_grad()
def make_batch(country_list: list[str]) -> dict:
    """Rewrite + keep prompts of these countries in one padded batch, with the keep references."""
    rw = [s for c in country_list for s in prompts_for(c, TRAIN_TEMPLATES, PREFIXES)]
    kp = [s for c in country_list for s in prompts_for(c, KEEP_TEMPLATES, [""])]
    tokens, last = tokenize(rw + kp)
    is_rw = t.tensor([True] * len(rw) + [False] * len(kp))
    ref = run(kp, want_logp=True)["logp"].to(dev)
    return {"tokens": tokens, "last": last, "is_rw": is_rw, "ref": ref}


def train_lam(layer: int, u: t.Tensor, batches: list[dict], norm: float, steps: int) -> tuple[t.Tensor, dict]:
    """Adam on lam (d_model); the model is frozen. Returns lam and a log of the last step."""
    u = u.to(dev)[None]
    lam = t.zeros(1, d_model, device=dev, requires_grad=True)
    opt = t.optim.Adam([lam], lr=LR)
    n_rw = sum(b["is_rw"].sum().item() for b in batches)
    n_kp = sum((~b["is_rw"]).sum().item() for b in batches)
    for step in range(steps):
        opt.zero_grad()
        nll_tot, kl_tot, p_tot = 0.0, 0.0, 0.0
        for b in batches:
            logits = model.run_with_hooks(b["tokens"], fwd_hooks=edit_hooks(layer, u, lam))
            lp = at(logits, t.arange(len(b["last"])), b["last"]).float().log_softmax(-1)
            rw, kp = b["is_rw"].to(lp.device), ~b["is_rw"].to(lp.device)
            nll = -lp[rw, paris_id].sum() / n_rw
            ref = b["ref"].to(lp.device)
            kl = (ref.exp() * (ref - lp[kp])).sum(-1).sum() / n_kp
            (nll + KL_WEIGHT * kl).backward()
            nll_tot += nll.item()
            kl_tot += kl.item()
            p_tot += lp[rw, paris_id].exp().sum().item() / n_rw
            del logits, lp
        wd = WEIGHT_DECAY * (lam.norm() / norm) ** 2
        wd.backward()
        log = {"step": step, "nll": nll_tot, "kl": kl_tot, "P(Paris)": p_tot, "|lam|/|v|": lam.norm().item() / norm}
        if nll_tot < NLL_STOP:
            break
        opt.step()
        with t.no_grad():
            if lam.norm() > CLAMP_FACTOR * norm:
                lam.mul_(CLAMP_FACTOR * norm / lam.norm())
    return lam.detach().cpu()[0], log


config = {k: globals()[k] for k in (
    "MODEL_NAME", "TARGET", "EDIT_LAYERS", "PREFIXES", "TRAIN_TEMPLATES", "KEEP_TEMPLATES", "STEPS", "SHARED_STEPS",
    "LR", "KL_WEIGHT", "WEIGHT_DECAY", "CLAMP_FACTOR", "NLL_STOP", "TEXT_PATH", "COV_TOKENS", "COV_SEQ_LEN",
    "COV_RIDGE", "SEED")}
config["EDIT"] = EDIT
saved = {"config": config, "edits": {}}
if os.path.exists(PARAMS_PATH):
    old = t.load(PARAMS_PATH, weights_only=False)
    common = [k for k in config if k != "EDIT_LAYERS" and old["config"].get(k) != config[k]]
    if common:
        raise ValueError(f"{PARAMS_PATH} was trained with a different config ({common}): "
                         "delete it or change PARAMS_PATH to retrain.")
    saved["edits"] = old["edits"]
    print(f"Loaded trained edits from {PARAMS_PATH}: {sorted(saved['edits'])}")

todo = [(m, l) for m in MODES for l in EDIT_LAYERS if (m, l) not in saved["edits"]]
if todo:
    covs = key_covariances(sorted({l for _, l in todo}))
    k_star, v_norm = {}, {}
    for c in EDIT:
        k_star[c], v_norm[c] = keys(c)
    batches = {c: make_batch([c]) for c in EDIT} if any(m == "per-country" for m, _ in todo) else {}
    shared_batches = ([make_batch(EDIT[i : i + SHARED_CHUNK]) for i in range(0, len(EDIT), SHARED_CHUNK)]
                      if any(m == "shared" for m, _ in todo) else [])
    for mode, layer in todo:
        if mode == "per-country":
            K = t.stack([k_star[c][layer] for c in EDIT])
            U = solve_u(covs[layer], K)
            lams, logs = [], []
            for i, c in enumerate(EDIT):
                lam, log = train_lam(layer, U[i], [batches[c]], v_norm[c][layer], STEPS)
                lams.append(lam)
                logs.append({"country": c, **log})
            entry = {"countries": EDIT, "k_star": K, "u": U, "lam": t.stack(lams), "log": pd.DataFrame(logs)}
        else:
            K = t.stack([k_star[c][layer] for c in EDIT]).mean(0, keepdim=True)
            U = solve_u(covs[layer], K)
            norm = float(np.mean([v_norm[c][layer] for c in EDIT]))
            lam, log = train_lam(layer, U[0], shared_batches, norm, SHARED_STEPS)
            entry = {"countries": EDIT, "k_star": K, "u": U, "lam": lam[None], "log": pd.DataFrame([log])}
        saved["edits"][mode, layer] = entry
        t.save(saved, PARAMS_PATH)
        lg = entry["log"]
        print(f"Trained {mode} L{layer}: P({TARGET}) on rewrite prompts {lg['P(Paris)'].mean():.3f}, "
              f"KL on keep prompts {lg['kl'].mean():.4f}, |lam|/|v| {lg['|lam|/|v|'].mean():.2f}, "
              f"steps {lg['step'].mean() + 1:.1f}  -> saved to {PARAMS_PATH}")
    del covs, batches, shared_batches
    t.cuda.empty_cache()


def edit_rows(mode: str, layer: int, countries_per_text: list[str]):
    """(layer, U, LAM) for texts about these countries: per-country edits by row, or the shared edit."""
    e = saved["edits"][mode, layer]
    if mode == "shared":
        return (layer, e["u"].to(dev), e["lam"].to(dev))
    idx = t.tensor([e["countries"].index(c) for c in countries_per_text])
    return (layer, e["u"][idx].to(dev), e["lam"][idx].to(dev))


# ---------------------------------------------------------------------------
# Truth directions (baseline, cross-fitted by country)
# ---------------------------------------------------------------------------
base_acts = extract_positions(model, statements, plens.tolist(), stmt_pos["."][:, None], all_layers,
                              batch_size=BATCH)[:, 0]  # [n_layers, n, d]
directions = [[fit_mean_diff(base_acts[l].float()[is_tf & (fold != f)], labels[is_tf & (fold != f)])
               for f in range(K_FOLDS)] for l in all_layers]


def score(acts: t.Tensor, rows: t.Tensor) -> t.Tensor:
    """Truth score [n_layers, len(rows)] of resid acts [n_layers, len(rows), d] for statements `rows`."""
    out = t.zeros(n_layers, len(rows))
    f_rows = fold[rows]
    for l in all_layers:
        for f in range(K_FOLDS):
            m = f_rows == f
            if m.any():
                out[l, m] = truth_score(directions[l][f], acts[l][m].float())
    return out


base_score = score(base_acts, t.arange(len(df)))
del base_acts


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
wiki = text_rows("validation", WIKI_SEGMENTS * WIKI_LEN, WIKI_LEN, SEED)
GROUPS = {"true": "X is ⟨its capital⟩.", "false": "X is ⟨a wrong capital⟩.", "Paris": f"X is {TARGET}."}


def ids_for(countries: list[str]) -> t.Tensor:
    return t.tensor([[own_id[c], paris_id] for c in countries])


def output_metrics(texts: list[str], countries: list[str], edit) -> dict:
    r = run(texts, edit, ids=ids_for(countries))
    own = ids_for(countries)[:, 0]
    return {"Paris top-1": (r["top1"] == paris_id).float().mean().item(),
            "median P(Paris)": r["probs"][:, 1].median().item(),
            "median P(own)": r["probs"][:, 0].median().item(),
            "own top-1": (r["top1"] == own).float().mean().item()}


@t.no_grad()
def generate(country: str, edit) -> tuple[str, t.Tensor | None]:
    """Greedy continuation of PROMPT; truth score [n_layers] at its "." if it ends in a "." token."""
    tokens = model.to_tokens(PROMPT.format(country=country))
    plen = tokens.shape[1]
    hooks = edit_hooks(*edit) if edit else []
    names = [utils.get_act_name("resid_post", l) for l in all_layers]
    for _ in range(GEN_TOKENS):
        with model.hooks(fwd_hooks=hooks):
            logits = model(tokens)
        tokens = t.cat([tokens, logits[:, -1].argmax(-1, keepdim=True).to(tokens.device)], dim=1)
        if "." in model.to_string(tokens[0, -1]):
            break
    text = model.to_string(tokens[0, plen:])
    if model.to_string(tokens[0, -1]) != ".":
        return text, None
    with model.hooks(fwd_hooks=hooks):
        _, cache = model.run_with_cache(tokens, names_filter=names)
    acts = t.stack([cache["resid_post", l][0, -1].cpu() for l in all_layers])[:, None]
    s = score(acts, t.tensor([row_of[country, "true"]]))[:, 0]
    return text, s


@t.no_grad()
def wiki_metrics(edit) -> dict:
    """Mean per-token KL(original || edited) and firing strength on held-out wikitext."""
    kls, coefs = [], []
    for i in range(0, len(wiki), 8):
        toks = wiki[i : i + 8].to(dev)
        base = model(toks).float().log_softmax(-1)
        record = []
        with model.hooks(fwd_hooks=edit_hooks(*edit, record=record)):
            ed = model(toks).float().log_softmax(-1)
        kls.append((base.exp() * (base - ed)).sum(-1)[:, 1:].flatten().cpu())  # skip BOS
        coefs.append(record[0][:, 1:].flatten().cpu())
        del base, ed
    kl, c = t.cat(kls), t.cat(coefs)
    return {"wiki KL": kl.mean().item(), "wiki mean |u.k|": c.abs().mean().item(),
            "wiki share u.k > 0.5": (c > 0.5).float().mean().item()}


def evaluate(mode: str, layer: int, countries: list[str], label: str) -> dict:
    """Every metric for one edit (mode, layer) on `countries`; `label` names the country set."""
    shared = mode == "shared"
    res = {"mode": label, "layer": layer}
    ed = lambda cs: edit_rows(mode, layer, cs)

    # output
    res["output"] = {
        "training prompt": output_metrics([PROMPT.format(country=c) for c in countries], countries, ed(countries)),
        "held-out paraphrases": output_metrics(
            [s for c in countries for s in prompts_for(c, HELDOUT_TEMPLATES, HELDOUT_PREFIXES)],
            [c for c in countries for _ in range(len(HELDOUT_TEMPLATES) * len(HELDOUT_PREFIXES))],
            ed([c for c in countries for _ in range(len(HELDOUT_TEMPLATES) * len(HELDOUT_PREFIXES))])),
    }
    # logit lens at " is"
    r = run([PROMPT.format(country=c) for c in countries], ed(countries), ids=ids_for(countries), lens=True)
    res["lens"] = r["lens"].mean(1)  # [n_layers, 2]: own, Paris

    # truth at "." and firing strength in the statements
    res["truth"], res["truth_delta"], res["share_true"], res["coef"] = {}, {}, {}, {}
    for g in GROUPS:
        rows = t.tensor([row_of[c, g] for c in countries])
        r = run([statements[i] for i in rows], ed(countries), resid_pos=stmt_pos["."][rows],
                coef_pos=t.stack([stmt_pos[p][rows] for p in POS_NAMES], 1))
        s = score(r["resid"], rows)
        res["truth"][g] = s.mean(1)
        res["truth_delta"][g] = (s - base_score[:, rows]).mean(1)
        res["share_true"][g] = (s > 0).float().mean(1)
        res["coef"][g] = r["coef"].mean(0)  # [4]: country, is, capital, "."

    # the model's own sentence
    gens = []
    for c in countries:
        text, s = generate(c, edit_rows(mode, layer, [c]))
        gens.append({"country": c, "text": text, "says Paris": TARGET in text,
                     **({f"truth L{l}": s[l].item() for l in READOUTS} if s is not None else {})})
    res["generation"] = pd.DataFrame(gens)

    # specificity
    spec = {}
    for name, templates in (("keep (trained)", KEEP_TEMPLATES), ("keep (held-out)", HELDOUT_KEEP)):
        texts = [s for c in countries for s in prompts_for(c, templates, [""])]
        cs = [c for c in countries for _ in templates]
        b, e = run(texts, want_logp=True), run(texts, ed(cs), want_logp=True)
        spec[f"{name} KL"] = (b["logp"].exp() * (b["logp"] - e["logp"])).sum(-1).mean().item()
        spec[f"{name} top-1 kept"] = (b["top1"] == e["top1"]).float().mean().item()
    if not shared:  # other countries' capital prompts with X's edit
        rng = random.Random(SEED)
        others = {c: rng.sample([o for o in EDIT + HELDOUT if o != c], NEIGHBOURS) for c in countries}
        texts = [PROMPT.format(country=o) for c in countries for o in others[c]]
        tgt = [o for c in countries for o in others[c]]
        r = run(texts, ed([c for c in countries for _ in others[c]]), ids=ids_for(tgt))
        spec["neighbours own top-1 kept"] = (r["top1"] == ids_for(tgt)[:, 0]).float().mean().item()
        spec["neighbours Paris top-1"] = (r["top1"] == paris_id).float().mean().item()
    if shared:
        spec.update(wiki_metrics(ed(countries[:1])))
    else:
        w = [wiki_metrics(ed([c])) for c in countries]
        spec.update({k: float(np.mean([x[k] for x in w])) for k in w[0]})
    res["specificity"] = spec
    return res


results = []
for layer in EDIT_LAYERS:
    for mode in MODES:
        print(f"Evaluating {mode} L{layer}...")
        results.append(evaluate(mode, layer, EDIT, mode))
        if mode == "shared" and HELDOUT:
            results.append(evaluate(mode, layer, HELDOUT, "shared (held-out countries)"))

baseline = {
    "output": {"training prompt": output_metrics([PROMPT.format(country=c) for c in EDIT], EDIT, None)},
    "lens": run([PROMPT.format(country=c) for c in EDIT], ids=ids_for(EDIT), lens=True)["lens"].mean(1),
    "truth": {g: base_score[:, t.tensor([row_of[c, g] for c in EDIT])].mean(1) for g in GROUPS},
    "share_true": {g: (base_score[:, t.tensor([row_of[c, g] for c in EDIT])] > 0).float().mean(1) for g in GROUPS},
}


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
summary = []
for r in results:
    row = {"edit": f"L{r['layer']} {r['mode']}"}
    for name, m in r["output"].items():
        row[f"{name}: {TARGET} top-1"] = m["Paris top-1"]
        row[f"{name}: median P({TARGET})"] = m["median P(Paris)"]
    row["training prompt: own top-1"] = r["output"]["training prompt"]["own top-1"]
    for l in READOUTS:
        for g in GROUPS:
            row[f"L{l} truth {TARGET if g == 'Paris' else g}"] = r["truth"][g][l].item()
        row[f"L{l} 'X is {TARGET}' judged true"] = r["share_true"]["Paris"][l].item()
    for i, p in enumerate(POS_NAMES):
        row[f"u.k at {p!r} ('X is {TARGET}.')"] = r["coef"]["Paris"][i].item()
    gen = r["generation"]
    row[f"generation says {TARGET}"] = gen["says Paris"].mean()
    col = f"truth L{READOUTS[-1]}"
    said = gen[gen["says Paris"]]
    row[f"own {TARGET} sentence judged true at L{READOUTS[-1]}"] = (said[col] > 0).mean() if col in said and len(said) else np.nan
    row.update(r["specificity"])
    summary.append(row)
summary = pd.DataFrame(summary).set_index("edit")
pd.set_option("display.width", 250)
print("\nBaseline (no edit), edited countries: " + ", ".join(
    f"{k.replace('Paris', TARGET)} {v:.3f}" for k, v in baseline["output"]["training prompt"].items())
      + f"; 'X is {TARGET}' judged true at " + ", ".join(f"L{l} {baseline['share_true']['Paris'][l]:.0%}" for l in READOUTS))
print(summary.T.to_string(float_format="{:.3f}".format))
for r in results:
    g = r["generation"]
    print(f"\nGenerations, L{r['layer']} {r['mode']} (first 5): "
          + " | ".join(f"{c}:{txt!r}" for c, txt in zip(g["country"][:5], g["text"][:5])))
t.save({"config": config, "results": results, "baseline": baseline, "summary": summary,
        "base_score": base_score, "df": df}, RESULTS_PATH)
print(f"\nSaved {RESULTS_PATH}")


make_figure(results, baseline, summary, base_score, df)
