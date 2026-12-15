"""Combined sufficiency patch on the full country list (capitals.csv).

Several sites patched at once; the targets are every country in capitals.csv
(except France), not 20 hand-picked one-token countries:

    run "The capital of {X} is" and, in one forward pass, set France's top TOP_N neurons
    (hook_post) at each site in SITES to their values from the France run.

Countries and capitals can now be several tokens, so:
    - the "country" site is the country's LAST token (the one just before " is"); France's
      activation at its own country token is written there. "is" is the last token.
    - success is measured on the FIRST token of each capital (" Buenos" for Buenos Aires):
          LD    = logit(first token of X's capital) - logit(" Paris")   (should go DOWN)
          share = (LD X run - LD patched) / (LD X run - LD on the France run), 1 = like France.
      plus P(Paris), and whether Paris / X's capital is the top-1 token after the patch.
    - prompts of different lengths can't share a batch, so they are grouped by length and
      each group is run as its own batch.

Each site gets its own ranking (attribution patching, France clean vs each X, mean of
attr / gap over the ranking countries, ranked by |.|). With HOLDOUT_FRACTION > 0, only a
random part of the countries is used for the ranking, and results are also reported on the
held-out countries, which the ranking never saw.

Up to ALL_SUBSETS_MAX sites, every non-empty subset of SITES is patched. With more sites:
each site alone, each token's sites together, all sites, and all sites but one. Each is
patched with France's top TOP_N, TOP_N random neurons (N_RANDOM draws) and all neurons at
those sites (the ceiling).
"""

import csv
from itertools import combinations

import plotly.graph_objects as go
import torch as t

from jaxtyping import Float, Int
from plotly.subplots import make_subplots
from torch import Tensor
from transformer_lens import HookedTransformer, utils
from common import MODEL_NAME, PROMPT, cfg, layer, load_model


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
SOURCE_COUNTRY, SOURCE_CAPITAL = "France", "Paris"   # activations are taken from this run
CSV_PATH = "capitals.csv"                            # every other country is a target
TEMPLATE = PROMPT  # one-shot Italy prefix (common.py)
# (layer, token), patched together. Chosen at checkpoint 1 from patch_top_neurons.py (llama_config.json);
# default: Qwen's sites (country L10, 11, 12, 20, 26; " is" L30, 31, 32) scaled by depth.
SITES = [tuple(s) for s in cfg("combined_sites", [(layer(q), "country") for q in (10, 11, 12, 20, 26)]
                                                  + [(layer(q), "is") for q in (30, 31, 32)])]
ALL_SUBSETS_MAX = 3  # up to this many sites, run every subset; above, see the subsets section
TOP_N = 100            # neurons patched per site
N_RANDOM = 10          # random neuron sets per site (control)
HOLDOUT_FRACTION = 0.0  # > 0: rank on the other countries only, and also report the held-out ones
SEED = 0

BLUE, ORANGE, GREY, DARK = "#257de0", "#f47230", "#9aa0a6", "#3c4043"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def first_token(model: HookedTransformer, text: str) -> int:
    """Id of the first token of `text` (no BOS)."""
    return model.to_tokens(text, prepend_bos=False)[0, 0].item()


def site_position(tok: str, length: int) -> int:
    """Position of a site token in a prompt of `length` tokens: " is" is last, the country's last token before it."""
    return {"is": length - 1, "country": length - 2}[tok]


@t.no_grad()
def logits_and_site_acts(
    model: HookedTransformer, tokens: Int[Tensor, "n pos"], sites: list[tuple[int, str]]
) -> tuple[Float[Tensor, "n d_vocab"], list[Tensor]]:
    """Last-token logits (float32) and, per site, the neuron activations at that (layer, token)."""
    names = sorted({utils.get_act_name("post", layer) for layer, _ in sites})
    logits, cache = model.run_with_cache(tokens, names_filter=names)
    L = tokens.shape[1]
    acts = [cache[utils.get_act_name("post", layer)][:, site_position(tok, L)].to(tokens.device) for layer, tok in sites]
    return logits[:, -1].float().to(tokens.device), acts  # on the tokens' device (the model is split over GPUs)


def source_neuron_ranking(
    model: HookedTransformer,
    source_tokens: Int[Tensor, "1 pos"],
    source_id: int,
    target_ids: Tensor,
    target_acts: Tensor,
    gaps: Tensor,
    layer: int,
    tok: str,
) -> Float[Tensor, "d_mlp"]:
    """
    Attribution patching with the source as clean run and each target as corrupted run:
        attr[j, n] = (a_j[n] - a_src[n]) * dLD_j/da_src[n] / gap_j,
        LD_j = logit(source answer) - logit(target j's answer),
    where a_j is target j's activation at its own site position (so targets of any length
    work). Returns the mean over targets. One forward + backward with one row per target.
    """
    n = target_ids.shape[0]
    rows = t.arange(n, device=target_ids.device)
    pos = site_position(tok, source_tokens.shape[1])

    for p in model.parameters():  # gradients only w.r.t. activations (saves ~6 GB)
        p.requires_grad_(False)
    saved = {}

    def embed_leaf_hook(act, hook):
        return act.detach().requires_grad_(True)

    def save_hook(act, hook):
        act.retain_grad()
        saved["post"] = act
        return act

    with t.enable_grad():
        out = model.run_with_hooks(
            source_tokens.expand(n, -1),
            fwd_hooks=[("hook_embed", embed_leaf_hook), (utils.get_act_name("post", layer), save_hook)],
        )
        final = out[:, -1].float()
        ld = final[:, source_id] - final[rows.to(final.device), target_ids.to(final.device)]
        ld.sum().backward()  # rows are independent: row j's grad is dLD_j/da

    grad = saved["post"].grad[:, pos].float()
    a_src = saved["post"][0, pos].detach().float()
    attr = (target_acts.float().to(grad.device) - a_src) * grad / gaps.to(grad.device)[:, None]
    return attr.mean(dim=0).cpu()


@t.no_grad()
def patch_sites(
    model: HookedTransformer,
    tokens: Int[Tensor, "n pos"],
    sites: list[tuple[int, str, Tensor, Tensor]],
) -> Float[Tensor, "n d_vocab"]:
    """
    One forward pass with several patches: for each (layer, token, neurons, source_act), set
    those neurons at (layer, that token's position in `tokens`) to source_act[neurons].
    Returns last-token logits (float32).
    """
    hooks = []
    for layer, tok, neurons, source_act in sites:
        pos = site_position(tok, tokens.shape[1])
        idx = neurons.to(tokens.device)
        vals = source_act[idx]

        def hook_fn(act, hook, pos=pos, idx=idx, vals=vals):
            act[:, pos, idx.to(act.device)] = vals.to(act.device, act.dtype)
            return act

        hooks.append((utils.get_act_name("post", layer), hook_fn))
    return model.run_with_hooks(tokens, fwd_hooks=hooks)[:, -1].float().to(tokens.device)


def measure(final: Float[Tensor, "n d_vocab"], own_ids: Tensor, paris_id: int) -> dict[str, Tensor]:
    """LD (own capital - Paris), P(Paris), P(own capital), rank of Paris (0 = top) and top-1 id."""
    rows = t.arange(final.shape[0], device=final.device)
    own_ids = own_ids.to(final.device)
    probs = final.softmax(dim=-1)
    return {
        "ld": (final[rows, own_ids] - final[:, paris_id]).cpu(),
        "p_paris": probs[:, paris_id].cpu(),
        "p_own": probs[rows, own_ids].cpu(),
        "rank_paris": (final > final[:, paris_id : paris_id + 1]).sum(dim=-1).cpu(),
        "top1": final.argmax(dim=-1).cpu(),
    }


# ---------------------------------------------------------------------------
# Load model (bf16, HF weights straight onto the GPU)
# ---------------------------------------------------------------------------
model = load_model(MODEL_NAME)  # common.py: bf16, split over the GPUs, loaded once per stage


# ---------------------------------------------------------------------------
# Prompts, grouped by length
# ---------------------------------------------------------------------------
with open(CSV_PATH, newline="", encoding="utf-8") as f:
    rows_csv = [(r["country"], r["capital"]) for r in csv.DictReader(f)]

src_tokens = model.to_tokens(TEMPLATE.format(country=SOURCE_COUNTRY))
paris_id = first_token(model, f" {SOURCE_CAPITAL}")
is_id = first_token(model, " is")
assert src_tokens[0, -1].item() == is_id, "the template must end with the ' is' token"

targets = []  # dicts: country, capital, tokens [1, L], own_id, n_country_tokens
for country, capital in rows_csv:
    if country == SOURCE_COUNTRY:
        continue
    tokens = model.to_tokens(TEMPLATE.format(country=country))
    own_id = first_token(model, f" {capital}")
    if own_id == paris_id:
        print(f"Skipping {country}: {capital} starts with the same token as {SOURCE_CAPITAL}.")
        continue
    if tokens[0, -1].item() != is_id:
        print(f"Skipping {country}: ' is' doesn't come out as its own last token.")
        continue
    n_country_tok = len(model.to_tokens(f" {country}", prepend_bos=False)[0])
    targets.append({"country": country, "capital": capital, "tokens": tokens, "own_id": own_id,
                    "n_country_tok": n_country_tok})

n, d_mlp = len(targets), model.cfg.d_mlp
countries = [x["country"] for x in targets]
own_ids = t.tensor([x["own_id"] for x in targets], device=src_tokens.device)
n_country_tok = t.tensor([x["n_country_tok"] for x in targets])

lengths = sorted({x["tokens"].shape[1] for x in targets})
groups = []  # (indices into targets, stacked tokens)
for L in lengths:
    idx = [i for i, x in enumerate(targets) if x["tokens"].shape[1] == L]
    groups.append((t.tensor(idx), t.cat([targets[i]["tokens"] for i in idx])))
print(f"{n} target countries in {len(groups)} length groups: "
      + ", ".join(f"{L} tokens: {len(g[0])}" for L, g in zip(lengths, groups)))
print(f"Countries by number of tokens: "
      + ", ".join(f"{k}: {(n_country_tok == k).sum().item()}" for k in sorted(set(n_country_tok.tolist()))))

gen = t.Generator().manual_seed(SEED)
if HOLDOUT_FRACTION > 0:
    perm = t.randperm(n, generator=gen)
    held_out = t.zeros(n, dtype=t.bool)
    held_out[perm[: int(round(HOLDOUT_FRACTION * n))]] = True
else:
    held_out = t.zeros(n, dtype=t.bool)
rank_mask = ~held_out
print(f"Ranking on {rank_mask.sum().item()} countries; {held_out.sum().item()} held out.")


# ---------------------------------------------------------------------------
# Baselines, per-site activations, rankings
# ---------------------------------------------------------------------------
def run_groups(fn) -> Tensor:
    """Apply fn(group_tokens) -> [g, ...] to each length group and put the rows back in target order."""
    out = None
    for idx, tokens in groups:
        res = fn(tokens)
        if out is None:
            out = t.zeros((n, *res.shape[1:]), dtype=res.dtype, device=res.device)
        out[idx.to(res.device)] = res
    return out


src_logits, src_acts = logits_and_site_acts(model, src_tokens, SITES)
src_act = [a[0] for a in src_acts]
tgt_logits = t.zeros(n, model.cfg.d_vocab, device=src_tokens.device)
tgt_acts = [t.zeros(n, d_mlp, device=src_tokens.device, dtype=model.cfg.dtype) for _ in SITES]
for idx, tokens in groups:  # one forward pass per length group
    g_logits, g_acts = logits_and_site_acts(model, tokens, SITES)
    tgt_logits[idx.to(src_tokens.device)] = g_logits
    for s, a in enumerate(g_acts):
        tgt_acts[s][idx.to(src_tokens.device)] = a

base = measure(tgt_logits, own_ids, paris_id)
ld_target = (src_logits[0, own_ids] - src_logits[0, paris_id]).cpu()  # LD on the France run
p_paris_src = src_logits[0].softmax(-1)[paris_id].item()
denom = base["ld"] - ld_target                                         # = gap of each pair
own_top1 = (base["top1"] == own_ids.cpu())
print(f"X runs where X's capital (first token) is the top-1 token: {own_top1.sum().item()}/{n}")
if (denom <= 0).any():
    print(f"WARNING: {(denom <= 0).sum().item()} countries have LD X run <= LD France run: "
          + ", ".join(c for c, bad in zip(countries, denom <= 0) if bad))

site_info = []  # (label, layer, token, ranking order, France activations)
rm = rank_mask.to(own_ids.device)
for s, (layer, tok) in enumerate(SITES):
    rank = source_neuron_ranking(model, src_tokens, paris_id, own_ids[rm], tgt_acts[s][rm],
                                 denom.to(own_ids.device)[rm], layer, tok)  # denom = gap of each pair
    site_info.append((f"L{layer} “{tok}”", layer, tok, rank.abs().argsort(descending=True), src_act[s]))
    print(f"Site L{layer} {tok!r}: ranked {d_mlp} neurons")


def share_flipped(ld_patched: Tensor) -> Tensor:
    return (base["ld"] - ld_patched) / denom


def run(subset: tuple[int, ...], kind: str) -> dict[str, Tensor]:
    """Patch the sites in `subset` with neuron set `kind` ("top", "all" or "rand"), every country."""
    def patched(pick):
        sites = [(site_info[s][1], site_info[s][2], pick(site_info[s]), site_info[s][4]) for s in subset]
        return measure(run_groups(lambda tok: patch_sites(model, tok, sites)), own_ids, paris_id)

    if kind == "top":
        return patched(lambda si: si[3][:TOP_N])
    if kind == "all":
        return patched(lambda si: t.arange(d_mlp))
    runs = [patched(lambda si: t.randperm(d_mlp, generator=gen)[:TOP_N]) for _ in range(N_RANDOM)]
    return {
        "ld": t.stack([r["ld"] for r in runs]).mean(0),
        "p_paris": t.stack([r["p_paris"].clamp_min(1e-30).log() for r in runs]).mean(0).exp(),
        "top1": t.full((n,), -1),  # not meaningful for an average
    }


# ---------------------------------------------------------------------------
# Every subset of sites x {top, random, all}
# ---------------------------------------------------------------------------
n_sites = len(SITES)
everything = tuple(range(n_sites))
if n_sites <= ALL_SUBSETS_MAX:
    subsets = [c for r in range(1, n_sites + 1) for c in combinations(everything, r)]
    subset_labels = [" + ".join(site_info[s][0] for s in sub) for sub in subsets]
else:
    # Too many subsets (2^n - 1) to run and plot: each site alone, each token's sites together,
    # all sites, and all sites but one (what each site adds on top of the others).
    by_token = {tok: tuple(s for s in everything if SITES[s][1] == tok) for tok in dict.fromkeys(tk for _, tk in SITES)}
    subsets, subset_labels = [], []
    for s in everything:
        subsets.append((s,)); subset_labels.append(site_info[s][0])
    for tok, sub in by_token.items():
        if 1 < len(sub) < n_sites:
            subsets.append(sub); subset_labels.append(f"all “{tok}” (L{','.join(str(SITES[s][0]) for s in sub)})")
    for s in everything:
        subsets.append(tuple(x for x in everything if x != s)); subset_labels.append(f"all − {site_info[s][0]}")
    subsets.append(everything); subset_labels.append(f"ALL {n_sites} sites")
KINDS = {"top": f"{SOURCE_COUNTRY} top {TOP_N} per site", "rand": f"Random {TOP_N} per site (mean of {N_RANDOM})",
         "all": f"All {d_mlp} neurons per site"}
results = {(sub, kind): run(sub, kind) for sub in subsets for kind in KINDS}

report_sets = {"all countries": t.ones(n, dtype=t.bool)}
if held_out.any():
    report_sets |= {"ranked on": rank_mask, "held out": held_out}

print(f"\nLD = logit(first token of own capital) - logit(Paris); share flipped: 0 = no effect, "
      f"1 = like the {SOURCE_COUNTRY} run. P(Paris) on the {SOURCE_COUNTRY} run: {p_paris_src:.3f}")
for set_name, mask in report_sets.items():
    k = mask.sum().item()
    print(f"\n[{set_name}, {k} countries]")
    print(f"  {'sites patched':>44s} | {'top share':>9s} {'rand share':>10s} {'all share':>9s} | "
          f"{'med P(Paris) top':>16s} {'all':>9s} | {'Paris top-1 (top/all)':>21s}")
    for sub, label in zip(subsets, subset_labels):
        top, rnd, alln = (results[(sub, kk)] for kk in ("top", "rand", "all"))
        print(f"  {label:>44s} | {share_flipped(top['ld'])[mask].mean():9.3f} "
              f"{share_flipped(rnd['ld'])[mask].mean():10.3f} {share_flipped(alln['ld'])[mask].mean():9.3f} | "
              f"{top['p_paris'][mask].median():16.2e} {alln['p_paris'][mask].median():9.2e} | "
              f"{(top['top1'][mask] == paris_id).sum().item():>10d}/{k} {(alln['top1'][mask] == paris_id).sum().item():>4d}/{k}")

full = everything
top_full = results[(full, "top")]
share_full = share_flipped(top_full["ld"])
own_after = top_full["top1"] == own_ids.cpu()
paris_after = top_full["top1"] == paris_id
print(f"\nAll {len(SITES)} sites, top {TOP_N} each: Paris top-1 in {paris_after.sum().item()}/{n}, "
      f"own capital still top-1 in {own_after.sum().item()}/{n}, something else in "
      f"{n - paris_after.sum().item() - own_after.sum().item()}/{n}.")
print("Mean share flipped by number of country tokens (the country site uses the LAST one):")
for k in sorted(set(n_country_tok.tolist())):
    m = n_country_tok == k
    print(f"  {k} token(s): {share_full[m].mean():.3f} over {m.sum().item()} countries")
order_c = share_full.argsort()
print("Least flipped:  " + ", ".join(f"{countries[i]} {share_full[i]:.2f}" for i in order_c[:8].tolist()))
print("Most flipped:   " + ", ".join(f"{countries[i]} {share_full[i]:.2f}" for i in order_c[-8:].flip(0).tolist()))


# ---------------------------------------------------------------------------
# Figure 1: mean share flipped and median P(Paris) for every subset of sites
# ---------------------------------------------------------------------------
KIND_COLOUR = {"top": BLUE, "rand": GREY, "all": ORANGE}
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, subplot_titles=[
    f"Share of the gap flipped towards Paris (mean over {n} countries; bars = 25–75%)",
    "P(Paris), median over countries (log scale)",
])
for kind, name in KINDS.items():
    shares = t.stack([share_flipped(results[(sub, kind)]["ld"]) for sub in subsets])     # [n_subsets, n]
    mean, q25, q75 = shares.mean(1), shares.quantile(0.25, dim=1), shares.quantile(0.75, dim=1)
    fig.add_trace(go.Bar(
        x=subset_labels, y=mean.numpy(), name=name, legendgroup=name, marker_color=KIND_COLOUR[kind],
        error_y=dict(type="data", symmetric=False, array=(q75 - mean).numpy(), arrayminus=(mean - q25).numpy(),
                     color=DARK, thickness=1),
        customdata=shares.median(1).values.numpy(),
        hovertemplate="%{x}: mean share %{y:.3f} (median %{customdata:.3f})<extra>" + name + "</extra>",
    ), row=1, col=1)
    if kind != "rand":
        med_p = t.stack([results[(sub, kind)]["p_paris"] for sub in subsets]).median(1).values
        fig.add_trace(go.Bar(
            x=subset_labels, y=med_p.numpy(), name=name, legendgroup=name, showlegend=False,
            marker_color=KIND_COLOUR[kind],
            hovertemplate="%{x}: median P(Paris) %{y:.2e}<extra>" + name + "</extra>",
        ), row=2, col=1)
fig.add_trace(go.Scatter(x=[subset_labels[0], subset_labels[-1]], y=[1, 1], mode="lines",
                         name=f"As on the {SOURCE_COUNTRY} run", line=dict(color=DARK, width=1, dash="dash"),
                         hoverinfo="skip"), row=1, col=1)
fig.add_trace(go.Scatter(x=[subset_labels[0], subset_labels[-1]], y=[p_paris_src] * 2, mode="lines",
                         showlegend=False, line=dict(color=DARK, width=1, dash="dash"),
                         hovertemplate=f"{SOURCE_COUNTRY} run: P(Paris) {p_paris_src:.3f}<extra></extra>"), row=2, col=1)
fig.update_yaxes(title_text="share flipped", row=1, col=1)
fig.update_yaxes(title_text="P(Paris)", type="log", row=2, col=1)
fig.update_xaxes(tickangle=-35, row=2, col=1)
fig.update_layout(
    title=f"Patching {SOURCE_COUNTRY}'s neurons at several sites at once, all {n} countries of {CSV_PATH}",
    barmode="group", bargap=0.25, bargroupgap=0.08,
    template="plotly_white", height=950, width=max(1300, 75 * len(subsets)), legend=dict(orientation="h", y=-0.25),
)
fig.write_html("patch_combined_all.html")
print("\nSaved patch_combined_all.html")
fig.show()


# ---------------------------------------------------------------------------
# Figure 2: per country (all sites patched together), sorted by share flipped
# ---------------------------------------------------------------------------
xs = [countries[i] for i in order_c.tolist()]
pc = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, subplot_titles=[
    f"Share of the gap flipped towards Paris, all {len(SITES)} sites patched (sorted by the top-{TOP_N} patch)",
    "P(Paris) at the last token (log scale)",
])
cond = [("X run (no patch)", base, DARK, "circle-open")] + [
    (KINDS[k], results[(full, k)], KIND_COLOUR[k], "diamond" if k == "all" else "circle") for k in ("rand", "top", "all")
]
hover_extra = [f"{targets[i]['capital']}, {targets[i]['n_country_tok']} country token(s)"
               + (", held out" if held_out[i] else "") for i in order_c.tolist()]
for name, res, colour, symbol in cond:
    marker = dict(color=colour, size=7, symbol=symbol, line=dict(width=1.2, color=colour))
    if res is not base:
        pc.add_trace(go.Scatter(x=xs, y=share_flipped(res["ld"])[order_c].numpy(), mode="markers", name=name,
                                marker=marker, legendgroup=name, customdata=hover_extra,
                                hovertemplate="%{x} (%{customdata}): share %{y:.2f}<extra>" + name + "</extra>"),
                     row=1, col=1)
    pc.add_trace(go.Scatter(x=xs, y=res["p_paris"][order_c].numpy(), mode="markers", name=name, marker=marker,
                            legendgroup=name, showlegend=(res is base), customdata=hover_extra,
                            hovertemplate="%{x} (%{customdata}): P(Paris) %{y:.2e}<extra>" + name + "</extra>"),
                 row=2, col=1)
pc.add_trace(go.Scatter(x=[xs[0], xs[-1]], y=[1, 1], mode="lines", name=f"As on the {SOURCE_COUNTRY} run",
                        line=dict(color=DARK, width=1, dash="dash"), hoverinfo="skip"), row=1, col=1)
pc.add_trace(go.Scatter(x=[xs[0], xs[-1]], y=[p_paris_src] * 2, mode="lines", showlegend=False,
                        line=dict(color=DARK, width=1, dash="dash"),
                        hovertemplate=f"{SOURCE_COUNTRY} run: P(Paris) {p_paris_src:.3f}<extra></extra>"), row=2, col=1)
pc.update_yaxes(title_text="share flipped", row=1, col=1)
pc.update_yaxes(title_text="P(Paris)", type="log", row=2, col=1)
pc.update_xaxes(tickangle=-60, tickfont=dict(size=8), row=2, col=1)
pc.update_layout(
    title=f"Per country: all {n_sites} sites ({', '.join(si[0] for si in site_info)}) patched from {SOURCE_COUNTRY}",
    template="plotly_white", height=900, width=1800, legend=dict(orientation="h", y=-0.22),
)
pc.write_html("patch_combined_all_by_country.html")
print("Saved patch_combined_all_by_country.html")
pc.show()
