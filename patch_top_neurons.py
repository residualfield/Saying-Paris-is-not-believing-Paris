"""Sufficiency test: patch France's top MLP neurons into every other country's run.

Find_weigts.py ranks the layer-31 neurons at the " is" token by attribution patching, with
France as the clean run and each country X as the corrupted one (X's activations patched
INTO France). This file does the reverse:

    run "The capital of {X} is", and at layer LAYER, token " is", overwrite the TOP_N
    neurons' activations (hook_post) with their values from the France run.

If those neurons carry "France -> Paris", the X run should move towards Paris:
    LD     = logit(X's capital) - logit(" Paris")   (positive on X's own run; should go DOWN)
    share  = (LD X run - LD patched) / (LD X run - LD on the France run)
             0 = no effect, 1 = as far as the France run, > 1 = overshoot.
    P(Paris) = softmax of the final logits, on the X run vs the patched run (and its rank).

Controls, same patch with other neuron sets:
    - TOP_N random neurons (N_RANDOM draws, averaged): how much does any set of that size do?
    - all neurons at that (layer, token), i.e. the whole MLP output there: the ceiling for a
      patch at one layer.
Plus a sweep over the number of top neurons k (K_SWEEP), top-k vs random-k.

The ranking is recomputed here, the same way as Find_weigts.py section 3 (France row):
mean over partners of attr / gap, ranked by |.|. Model loading is copied from truth_pca.py.
"""

import plotly.graph_objects as go
import torch as t

from jaxtyping import Float, Int
from plotly.subplots import make_subplots
from torch import Tensor
from transformer_lens import HookedTransformer, utils
from transformers import AutoModelForCausalLM


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
SOURCE_COUNTRY, SOURCE_CAPITAL = "France", "Paris"   # activations are taken from this run
TARGET_PAIRS = [                                     # ... and patched into each of these
    ("Belgium", "Brussels"), ("Japan", "Tokyo"), ("Italy", "Rome"), ("Spain", "Madrid"),
    ("Portugal", "Lisbon"), ("Argentina", "Buenos Aires"), ("Sweden", "Stockholm"),
    ("Bulgaria", "Sofia"), ("Canada", "Ottawa"), ("Egypt", "Cairo"),
    ("Kenya", "Nairobi"), ("Tunisia", "Tunis"), ("Peru", "Lima"), ("Chile", "Santiago"),
    ("China", "Beijing"), ("Thailand", "Bangkok"), ("Pakistan", "Islamabad"),
    ("Philippines", "Manila"), ("Iran", "Tehran"), ("Iraq", "Baghdad"),
]  # same 20 as Find_weigts.py
TEMPLATE = "The capital of {country} is"
LAYER = 10
TOP_N = 100        # neurons patched in the main comparison
N_RANDOM = 10      # random neuron sets per size (control)
K_SWEEP = [1, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]  # plus "all neurons"
# Layer sweep (last section): each (layer, token) gets its own France ranking.
SWEEP_LAYERS = list(range(8, 35))   # 8..34 inclusive
SWEEP_TOKENS = ["is", "country"]    # "country" = the country token (one token, like France)
LAYER_K = [10, 20, 50, 100, 200, 500, 1000, 2000]  # top-k sizes in the layer x k heatmap
SEED = 0
MODEL_NAME = "Qwen/Qwen2.5-3B"

BLUE, ORANGE, GREY, DARK = "#257de0", "#f47230", "#9aa0a6", "#3c4043"  # same palette as truth_pca.py


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def first_token(model: HookedTransformer, text: str) -> int:
    """Id of the first token of `text` (no BOS)."""
    return model.to_tokens(text, prepend_bos=False)[0, 0].item()


@t.no_grad()
def last_logits_and_acts(
    model: HookedTransformer, tokens: Int[Tensor, "n pos"], layer: int, pos: int
) -> tuple[Float[Tensor, "n d_vocab"], Tensor]:
    """Last-token logits (float32) and the raw MLP neuron activations at (layer, pos)."""
    name = utils.get_act_name("post", layer)
    logits, cache = model.run_with_cache(tokens, names_filter=[name])
    return logits[:, -1].float(), cache[name][:, pos]


def source_neuron_ranking(
    model: HookedTransformer,
    source_tokens: Int[Tensor, "1 pos"],
    target_tokens: Int[Tensor, "n pos"],
    source_id: int,
    target_ids: Tensor,
    layer: int,
    pos: int,
) -> Float[Tensor, "d_mlp"]:
    """
    Attribution patching with the source as clean run and each target as corrupted run, as in
    Find_weigts.py: attr[j, n] = (a_j[n] - a_src[n]) * dLD_j/da_src[n] / gap_j, with
    LD_j = logit(source answer) - logit(target j's answer). Returns the mean over targets.
    """
    n = target_tokens.shape[0]
    rows = t.arange(n, device=target_tokens.device)
    src_logits, src_act = last_logits_and_acts(model, source_tokens, layer, pos)
    tgt_logits, tgt_acts = last_logits_and_acts(model, target_tokens, layer, pos)
    ld_src = src_logits[0, source_id] - src_logits[0, target_ids]          # [n]
    ld_tgt = tgt_logits[:, source_id] - tgt_logits[rows, target_ids]       # [n]
    gaps = ld_src - ld_tgt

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
        ld = final[rows, source_id] - final[rows, target_ids]
        ld.sum().backward()  # rows are independent: row j's grad is dLD_j/da

    grad = saved["post"].grad[:, pos].float()
    attr = (tgt_acts.float() - src_act.float()) * grad / gaps[:, None]
    return attr.mean(dim=0).cpu()


@t.no_grad()
def patch_neurons(
    model: HookedTransformer,
    tokens: Int[Tensor, "n pos"],
    layer: int,
    pos: int,
    neurons: Int[Tensor, "k"],
    source_act: Tensor,
) -> Float[Tensor, "n d_vocab"]:
    """Run `tokens` with neurons[...] at (layer, pos) set to source_act[neurons]; last-token logits."""
    idx = neurons.to(tokens.device)
    vals = source_act[idx]

    def hook_fn(act, hook):
        act[:, pos, idx] = vals.to(act.dtype)
        return act

    logits = model.run_with_hooks(tokens, fwd_hooks=[(utils.get_act_name("post", layer), hook_fn)])
    return logits[:, -1].float()


def measure(final: Float[Tensor, "n d_vocab"], own_ids: Tensor, paris_id: int) -> dict[str, Tensor]:
    """LD (own capital - Paris), P(Paris), P(own capital), rank of Paris (0 = top) and top-1 id."""
    rows = t.arange(final.shape[0], device=final.device)
    probs = final.softmax(dim=-1)
    return {
        "ld": (final[rows, own_ids] - final[:, paris_id]).cpu(),
        "p_paris": probs[:, paris_id].cpu(),
        "p_own": probs[rows, own_ids].cpu(),
        "rank_paris": (final > final[:, paris_id : paris_id + 1]).sum(dim=-1).cpu(),
        "top1": final.argmax(dim=-1).cpu(),
    }


# ---------------------------------------------------------------------------
# Load model (same path as truth_pca.py)
# ---------------------------------------------------------------------------
device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")
DTYPE = t.bfloat16

hf_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=DTYPE, device_map=device)
with t.device(device):
    model = HookedTransformer.from_pretrained_no_processing(
        MODEL_NAME, hf_model=hf_model, device=device, dtype=DTYPE
    )
del hf_model
if device.type == "cuda":
    t.cuda.empty_cache()
elif device.type == "mps":
    t.mps.empty_cache()


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
src_tokens = model.to_tokens(TEMPLATE.format(country=SOURCE_COUNTRY))
paris_id = first_token(model, f" {SOURCE_CAPITAL}")
targets = []
for country, capital in TARGET_PAIRS:
    tokens = model.to_tokens(TEMPLATE.format(country=country))
    cap_id = first_token(model, f" {capital}")
    if tokens.shape != src_tokens.shape:
        print(f"Skipping {country}: {tokens.shape[1]} tokens vs {src_tokens.shape[1]} for {SOURCE_COUNTRY}.")
        continue
    if cap_id == paris_id:
        print(f"Skipping {country}: its capital starts with the same token as {SOURCE_CAPITAL}.")
        continue
    targets.append((country, capital, tokens, cap_id))
countries = [c for c, *_ in targets]
tgt_tokens = t.cat([tok for *_, tok, _ in targets])
own_ids = t.tensor([cid for *_, cid in targets], device=tgt_tokens.device)
n, pos, d_mlp = len(targets), src_tokens.shape[1] - 1, model.cfg.d_mlp  # pos = " is"
print(f"{n} target countries; patching layer {LAYER}, token {model.to_str_tokens(src_tokens)[pos]!r}")


# ---------------------------------------------------------------------------
# Ranking, baselines, patches
# ---------------------------------------------------------------------------
ranking = source_neuron_ranking(model, src_tokens, tgt_tokens, paris_id, own_ids, LAYER, pos)
order = ranking.abs().argsort(descending=True)
top = order[:TOP_N]

src_logits, src_acts = last_logits_and_acts(model, src_tokens, LAYER, pos)
src_act = src_acts[0]
tgt_logits, _ = last_logits_and_acts(model, tgt_tokens, LAYER, pos)
base = measure(tgt_logits, own_ids, paris_id)
# LD of each pair on the France run: logit(X's capital) - logit(Paris), the value a full switch reaches.
ld_target = (src_logits[0, own_ids] - src_logits[0, paris_id]).cpu()
p_paris_src = src_logits[0].softmax(-1)[paris_id].item()
denom = base["ld"] - ld_target


def share_flipped(ld_patched: Tensor) -> Tensor:
    return (base["ld"] - ld_patched) / denom


gen = t.Generator().manual_seed(SEED)


def random_sets(k: int) -> list[Tensor]:
    return [t.randperm(d_mlp, generator=gen)[:k] for _ in range(N_RANDOM)]


def mean_random(k: int) -> dict[str, Tensor]:
    """Metrics averaged over N_RANDOM random k-neuron sets (P(Paris) averaged in log space)."""
    runs = [measure(patch_neurons(model, tgt_tokens, LAYER, pos, s, src_act), own_ids, paris_id)
            for s in random_sets(k)]
    return {
        "ld": t.stack([r["ld"] for r in runs]).mean(0),
        "p_paris": t.stack([r["p_paris"].clamp_min(1e-30).log() for r in runs]).mean(0).exp(),
    }


top_res = measure(patch_neurons(model, tgt_tokens, LAYER, pos, top, src_act), own_ids, paris_id)
all_res = measure(patch_neurons(model, tgt_tokens, LAYER, pos, t.arange(d_mlp), src_act), own_ids, paris_id)
rand_res = mean_random(TOP_N)

print(f"\nPatching {SOURCE_COUNTRY}'s layer-{LAYER} neurons into each run. "
      f"LD = logit(own capital) - logit(Paris); share: 0 = no effect, 1 = like the {SOURCE_COUNTRY} run.")
print(f"P(Paris) on the {SOURCE_COUNTRY} run itself: {p_paris_src:.3f}")
print(f"  {'country':>11s} {'LD X run':>9s} {'LD FR run':>10s} | {'top' + str(TOP_N):>8s} {'share':>6s} "
      f"{'rand' + str(TOP_N):>8s} {'share':>6s} {'all':>7s} {'share':>6s} | "
      f"{'P(Paris) X':>11s} {'top':>9s} {'all':>9s} {'rank':>5s} {'top-1 after top patch':>22s}")
for i, c in enumerate(countries):
    print(f"  {c:>11s} {base['ld'][i]:+9.2f} {ld_target[i]:+10.2f} | "
          f"{top_res['ld'][i]:+8.2f} {share_flipped(top_res['ld'])[i]:6.2f} "
          f"{rand_res['ld'][i]:+8.2f} {share_flipped(rand_res['ld'])[i]:6.2f} "
          f"{all_res['ld'][i]:+7.2f} {share_flipped(all_res['ld'])[i]:6.2f} | "
          f"{base['p_paris'][i]:11.2e} {top_res['p_paris'][i]:9.2e} {all_res['p_paris'][i]:9.2e} "
          f"{top_res['rank_paris'][i].item():5d} {model.to_string(top_res['top1'][i].item())!r:>22s}")
for label, res in (("top", top_res), ("random", rand_res), ("all", all_res)):
    s = share_flipped(res["ld"])
    print(f"  mean share flipped, {label:>6s}: {s.mean():.3f} (median {s.median():.3f})")
print(f"  Paris becomes the top-1 token in {(top_res['top1'] == paris_id).sum().item()}/{n} runs "
      f"with the top {TOP_N}, {(all_res['top1'] == paris_id).sum().item()}/{n} with all neurons.")


# ---------------------------------------------------------------------------
# Sweep over k
# ---------------------------------------------------------------------------
ks = [k for k in K_SWEEP if k < d_mlp] + [d_mlp]
sweep_top, sweep_rand, sweep_top_p, sweep_rand_p = [], [], [], []
for k in ks:
    r = measure(patch_neurons(model, tgt_tokens, LAYER, pos, order[:k], src_act), own_ids, paris_id)
    sweep_top.append(share_flipped(r["ld"]))
    sweep_top_p.append(r["p_paris"])
    rr = mean_random(k) if k < d_mlp else r  # all neurons: random set = top set
    sweep_rand.append(share_flipped(rr["ld"]))
    sweep_rand_p.append(rr["p_paris"])
sweep_top, sweep_rand = t.stack(sweep_top), t.stack(sweep_rand)            # [len(ks), n]
sweep_top_p, sweep_rand_p = t.stack(sweep_top_p), t.stack(sweep_rand_p)

print(f"\n  {'k':>6s} {'top-k share (mean)':>19s} {'random-k share (mean)':>22s} {'top-k median P(Paris)':>22s}")
for j, k in enumerate(ks):
    print(f"  {k:6d} {sweep_top[j].mean():19.3f} {sweep_rand[j].mean():22.3f} {sweep_top_p[j].median():22.2e}")


# ---------------------------------------------------------------------------
# Figure 1: per country, top-N patch vs controls
# ---------------------------------------------------------------------------
y = countries
fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04, subplot_titles=[
    f"LD = logit(own capital) − logit(Paris)  (lower = closer to Paris)",
    "P(Paris) at the last token (log scale)",
])
cond = [  # (name, LD, P(Paris), colour, symbol)
    ("X run (no patch)", base["ld"], base["p_paris"], DARK, "circle-open"),
    (f"Random {TOP_N} neurons (mean of {N_RANDOM})", rand_res["ld"], rand_res["p_paris"], GREY, "circle"),
    (f"{SOURCE_COUNTRY} top {TOP_N} neurons", top_res["ld"], top_res["p_paris"], BLUE, "circle"),
    (f"All {d_mlp} neurons (whole MLP at this token)", all_res["ld"], all_res["p_paris"], ORANGE, "diamond"),
]
for name, ld, pp, colour, symbol in cond:
    marker = dict(color=colour, size=10, symbol=symbol, line=dict(width=1.5, color=colour))
    fig.add_trace(go.Scatter(x=ld.numpy(), y=y, mode="markers", name=name, marker=marker, legendgroup=name,
                             hovertemplate="%{y}: LD %{x:+.2f}<extra>" + name + "</extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=pp.numpy(), y=y, mode="markers", name=name, marker=marker, legendgroup=name,
                             showlegend=False, hovertemplate="%{y}: P(Paris) %{x:.2e}<extra>" + name + "</extra>"),
                  row=1, col=2)
fig.add_trace(go.Scatter(x=ld_target.numpy(), y=y, mode="markers", name=f"Same LD on the {SOURCE_COUNTRY} run (full switch)",
                         marker=dict(color=BLUE, size=12, symbol="line-ns", line=dict(width=2, color=BLUE)),
                         hovertemplate="%{y}: LD on France run %{x:+.2f}<extra></extra>"), row=1, col=1)
fig.add_vline(x=0, line=dict(color=GREY, width=1, dash="dot"), row=1, col=1)
# Reference lines on log axes are drawn as traces (shapes would need log10 coordinates).
fig.add_trace(go.Scatter(x=[p_paris_src] * n, y=y, mode="lines", name=f"P(Paris) on the {SOURCE_COUNTRY} run",
                         line=dict(color=BLUE, width=1, dash="dash"),
                         hovertemplate=f"{SOURCE_COUNTRY} run: P(Paris) {p_paris_src:.3f}<extra></extra>"), row=1, col=2)
fig.update_xaxes(title_text="logit difference", row=1, col=1)
fig.update_xaxes(title_text="P(Paris)", type="log", row=1, col=2)
fig.update_yaxes(autorange="reversed")
fig.update_layout(
    title=(f"Patching {SOURCE_COUNTRY}'s layer-{LAYER} neuron activations (token “is”) into “The capital of X is”"),
    template="plotly_white", height=60 + 32 * n + 200, width=1300, legend=dict(orientation="h", y=-0.12),
)
fig.write_html("patch_top_neurons.html")
print("\nSaved patch_top_neurons.html")
fig.show()


# ---------------------------------------------------------------------------
# Figure 2: sweep over k
# ---------------------------------------------------------------------------
sw = make_subplots(rows=1, cols=2, horizontal_spacing=0.08, subplot_titles=[
    "Share of the gap flipped towards Paris (mean over countries; band = 25–75%)",
    "P(Paris), median over countries",
])
for name, s, colour, fill in ((f"{SOURCE_COUNTRY} top-k", sweep_top, BLUE, "rgba(37,125,224,0.15)"),
                              (f"Random k (mean of {N_RANDOM})", sweep_rand, GREY, "rgba(154,160,166,0.2)")):
    q25, q75 = s.quantile(0.25, dim=1), s.quantile(0.75, dim=1)
    sw.add_trace(go.Scatter(x=ks + ks[::-1], y=list(q75.numpy()) + list(q25.numpy()[::-1]), fill="toself",
                            fillcolor=fill, line=dict(width=0), hoverinfo="skip", showlegend=False), row=1, col=1)
    sw.add_trace(go.Scatter(x=ks, y=s.mean(1).numpy(), mode="lines+markers", name=name, legendgroup=name,
                            line=dict(color=colour, width=2), marker=dict(size=8),
                            hovertemplate="k=%{x}: mean share %{y:.3f}<extra>" + name + "</extra>"), row=1, col=1)
for name, p, colour in ((f"{SOURCE_COUNTRY} top-k", sweep_top_p, BLUE), (f"Random k (mean of {N_RANDOM})", sweep_rand_p, GREY)):
    sw.add_trace(go.Scatter(x=ks, y=p.median(1).values.numpy(), mode="lines+markers", name=name, legendgroup=name,
                            showlegend=False, line=dict(color=colour, width=2), marker=dict(size=8),
                            hovertemplate="k=%{x}: median P(Paris) %{y:.2e}<extra>" + name + "</extra>"), row=1, col=2)
sw.add_trace(go.Scatter(x=[ks[0], ks[-1]], y=[1, 1], mode="lines", name=f"As on the {SOURCE_COUNTRY} run",
                        line=dict(color=BLUE, width=1, dash="dash"), hoverinfo="skip"), row=1, col=1)
sw.add_trace(go.Scatter(x=[ks[0], ks[-1]], y=[p_paris_src] * 2, mode="lines", showlegend=False,
                        line=dict(color=BLUE, width=1, dash="dash"),
                        hovertemplate=f"{SOURCE_COUNTRY} run: P(Paris) {p_paris_src:.3f}<extra></extra>"), row=1, col=2)
sw.update_xaxes(title_text="Number of neurons patched (k)", type="log")
sw.update_yaxes(title_text="share flipped", row=1, col=1)
sw.update_yaxes(title_text="P(Paris)", type="log", row=1, col=2)
sw.update_layout(
    title=(f"How many of {SOURCE_COUNTRY}'s layer-{LAYER} neurons does it take? "
           f"(rightmost point = all {d_mlp} neurons = whole MLP at “is”)"),
    template="plotly_white", height=500, width=1300, legend=dict(orientation="h", y=-0.18),
)
sw.write_html("patch_top_neurons_sweep.html")
print("Saved patch_top_neurons_sweep.html")
sw.show()


# ---------------------------------------------------------------------------
# Layer sweep: the same patch at every layer in SWEEP_LAYERS, at each token in SWEEP_TOKENS
# ---------------------------------------------------------------------------
# Every target country is one token like France (prompts have the same length), so the
# country token sits at the same position in every run.
token_positions = {"is": pos, "country": pos - 1}
lk = [k for k in LAYER_K if k < d_mlp]
n_lay = len(SWEEP_LAYERS)
sweep = {}  # token -> results

for tok in SWEEP_TOKENS:
    tp = token_positions[tok]
    res = {
        "top": t.zeros(n_lay, n),          # share flipped, France top-N, per layer x country
        "rand": t.zeros(n_lay, n),         # random N (mean of N_RANDOM)
        "all": t.zeros(n_lay, n),          # all neurons = whole MLP output at that (layer, token)
        "top_p": t.zeros(n_lay, n),        # P(Paris) after the top-N patch
        "all_p": t.zeros(n_lay, n),
        "k": t.zeros(n_lay, len(lk)),      # mean share flipped, top-k, per layer x k
        "top1": t.zeros(n_lay, dtype=t.long),  # runs where Paris becomes top-1 after the top-N patch
    }
    print(f"\nLayer sweep at token {tok!r} (position {tp}):")
    for li, layer in enumerate(SWEEP_LAYERS):
        rank_l = source_neuron_ranking(model, src_tokens, tgt_tokens, paris_id, own_ids, layer, tp)
        order_l = rank_l.abs().argsort(descending=True)
        _, acts_l = last_logits_and_acts(model, src_tokens, layer, tp)
        act_l = acts_l[0]

        def patch(neurons):
            return measure(patch_neurons(model, tgt_tokens, layer, tp, neurons, act_l), own_ids, paris_id)

        r_top, r_all = patch(order_l[:TOP_N]), patch(t.arange(d_mlp))
        res["top"][li], res["all"][li] = share_flipped(r_top["ld"]), share_flipped(r_all["ld"])
        res["top_p"][li], res["all_p"][li] = r_top["p_paris"], r_all["p_paris"]
        res["top1"][li] = (r_top["top1"] == paris_id).sum()
        res["rand"][li] = share_flipped(t.stack([patch(s)["ld"] for s in random_sets(TOP_N)]).mean(0))
        for ki, k in enumerate(lk):
            res["k"][li, ki] = share_flipped(patch(order_l[:k])["ld"]).mean()
        print(f"  layer {layer:2d}: share flipped (mean) top{TOP_N} {res['top'][li].mean():+.3f}, "
              f"random {res['rand'][li].mean():+.3f}, all {res['all'][li].mean():+.3f}; "
              f"median P(Paris) top {res['top_p'][li].median():.2e}, all {res['all_p'][li].median():.2e}; "
              f"Paris top-1 in {res['top1'][li].item()}/{n}")
    sweep[tok] = res

print(f"\nBest layer to patch (highest mean share flipped):")
for tok, res in sweep.items():
    for key, label in (("top", f"top {TOP_N}"), ("all", "all neurons")):
        m = res[key].mean(1)
        li = m.argmax().item()
        print(f"  token {tok!r:>9s}, {label:>11s}: layer {SWEEP_LAYERS[li]} (mean share {m[li]:+.3f}, "
              f"median P(Paris) {res[key + '_p'][li].median():.2e})")


# Figure: average efficiency per layer, both tokens.
ly = SWEEP_LAYERS
TOKEN_COLOUR = {"is": BLUE, "country": ORANGE}
lf = make_subplots(rows=1, cols=2, horizontal_spacing=0.08, subplot_titles=[
    f"Share of the gap flipped towards Paris, mean over {n} countries",
    "P(Paris), median over countries (log scale)",
])
for tok, res in sweep.items():
    colour = TOKEN_COLOUR.get(tok, DARK)
    for key, dash, label in (("top", "solid", f"top {TOP_N}"), ("all", "dash", f"all {d_mlp} neurons"),
                             ("rand", "dot", f"random {TOP_N}")):
        name = f"“{tok}”: {label}"
        m = res[key].mean(1)
        best = m.argmax().item()
        lf.add_trace(go.Scatter(
            x=ly, y=m.numpy(), mode="lines+markers", name=name, legendgroup=name,
            line=dict(color=colour if key != "rand" else GREY, width=2 if key != "rand" else 1.5, dash=dash),
            marker=dict(size=[11 if i == best and key != "rand" else 6 for i in range(n_lay)],
                        symbol=["star" if i == best and key != "rand" else "circle" for i in range(n_lay)]),
            customdata=res[key].median(1).values.numpy(),
            hovertemplate="Layer %{x}: mean share %{y:.3f} (median %{customdata:.3f})<extra>" + name + "</extra>",
        ), row=1, col=1)
        if key != "rand":
            lf.add_trace(go.Scatter(
                x=ly, y=res[key + "_p"].median(1).values.numpy(), mode="lines+markers", name=name,
                legendgroup=name, showlegend=False, line=dict(color=colour, width=2, dash=dash), marker=dict(size=6),
                hovertemplate="Layer %{x}: median P(Paris) %{y:.2e}<extra>" + name + "</extra>",
            ), row=1, col=2)
lf.add_trace(go.Scatter(x=[ly[0], ly[-1]], y=[1, 1], mode="lines", name=f"As on the {SOURCE_COUNTRY} run",
                        line=dict(color=DARK, width=1, dash="dash"), hoverinfo="skip"), row=1, col=1)
lf.add_trace(go.Scatter(x=[ly[0], ly[-1]], y=[p_paris_src] * 2, mode="lines", showlegend=False,
                        line=dict(color=DARK, width=1, dash="dash"),
                        hovertemplate=f"{SOURCE_COUNTRY} run: P(Paris) {p_paris_src:.3f}<extra></extra>"), row=1, col=2)
lf.update_xaxes(title_text="Layer patched", dtick=2)
lf.update_yaxes(title_text="share flipped", row=1, col=1)
lf.update_yaxes(title_text="P(Paris)", type="log", row=1, col=2)
lf.update_layout(
    title=(f"Where to patch? {SOURCE_COUNTRY}'s neurons patched into “The capital of X is”, one (layer, token) at a time "
           f"(each layer ranked separately; ★ = best layer)"),
    template="plotly_white", height=550, width=1300, legend=dict(orientation="h", y=-0.18),
)
lf.write_html("patch_top_neurons_layers.html")
print("\nSaved patch_top_neurons_layers.html")
lf.show()

# Layer x k heatmap per token: mean share flipped with the top-k neurons, plus the whole-MLP ceiling.
k_labels = [str(k) for k in lk] + [f"all ({d_mlp})"]
zs = {tok: t.cat([res["k"], res["all"].mean(1, keepdim=True)], dim=1).T for tok, res in sweep.items()}
zl = max(max(z.abs().max().item() for z in zs.values()), 1e-6)
hk = make_subplots(rows=len(zs), cols=1, shared_xaxes=True, vertical_spacing=0.1,
                   subplot_titles=[f"Token “{tok}”" for tok in zs])
for r, (tok, z) in enumerate(zs.items(), start=1):
    hk.add_trace(go.Heatmap(
        z=z.numpy(), x=ly, y=k_labels, zmin=-zl, zmax=zl, colorscale=[[0, ORANGE], [0.5, "#fbfbfb"], [1, BLUE]],
        text=z.numpy().round(2), texttemplate="%{text}", textfont=dict(size=8), showscale=(r == 1),
        hovertemplate=f"“{tok}”, layer %{{x}}, top %{{y}} neurons: mean share flipped %{{z:.3f}}<extra></extra>",
        colorbar=dict(title="share<br>flipped"),
    ), row=r, col=1)
    hk.update_yaxes(title_text="Neurons patched (top k)", row=r, col=1)
hk.update_xaxes(title_text="Layer patched", dtick=2, row=len(zs), col=1)
hk.update_layout(
    title=f"Mean share of the gap flipped towards Paris, by layer and number of top {SOURCE_COUNTRY} neurons patched",
    template="plotly_white", height=380 * len(zs) + 100, width=1300,
)
hk.write_html("patch_top_neurons_layers_k.html")
print("Saved patch_top_neurons_layers_k.html")
hk.show()
