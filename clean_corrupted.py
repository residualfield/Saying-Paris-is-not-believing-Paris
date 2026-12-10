"""Activation patching: where in the residual stream does the capital get decided?

For each country (the *destination* prompt, e.g. "The capital of Japan is") we pick a
*source* country (e.g. "The capital of France is"). Then, for one (layer, position,
component) at a time, we overwrite the destination's activation with the source's and
measure the normalised logit difference at " is", with
LD = logit(source capital) - logit(destination capital):
    (LD patched - LD dest run) / (LD src run - LD dest run)
0 = no effect (still " Tokyo"), 1 = as if the prompt were about France (" Paris").

Plots (position x layer):
  - clean_corrupted_resid_stages.html: normalised logit difference when the residual
    stream is patched before attention (resid_pre), between attention and MLP
    (resid_mid) and after the MLP (resid_post), plus the attention step (mid - pre) and
    the MLP step (post - mid): how much each sub-layer adds to the transplanted state.
  - clean_corrupted_attn_mlp.html: only one sub-layer's output (attn_out or mlp_out)
    patched, normalised logit difference.
  - clean_corrupted_dla.html: direct logit attribution of each layer's attention and
    MLP output at " is" on the clean run (own capital - paired source capital).

Pairing rules:
  - source and destination countries have the same number of tokens, so every
    position lines up (countries alone in their token-length group are dropped);
  - their capitals have different first tokens, so the two outcomes are distinguishable.
Like layer_finder.py, a capital counts as predicted when the top-1 token is the first
token of " {capital}".

Positions swept: the country's first token, its last token (the same position for
single-token countries), and " is". BOS / "The" / " capital" / " of" are identical in
both prompts, and attention is causal, so their residuals are identical too: patching
them is a no-op and they are skipped.

Model loading is copied from truth_pca.py (bf16, built straight on the GPU).
"""

import random
from functools import partial

import pandas as pd
import plotly.graph_objects as go
import torch as t

from jaxtyping import Float, Int
from plotly.subplots import make_subplots
from torch import Tensor
from transformer_lens import HookedTransformer, utils
from transformer_lens.hook_points import HookPoint
from transformers import AutoModelForCausalLM


MODEL_NAME = "Qwen/Qwen2.5-3B"
DATA = "capitals.csv"
BATCH = 50
SEED = 0
TEMPLATE = "The capital of {country} is"
SLOT_LABELS = ["country (first tok)", "country (last tok)", "is"]


def first_token_id(model: HookedTransformer, text: str) -> int:
    return model.to_tokens(text, prepend_bos=False)[0, 0].item()


def make_pairs(model: HookedTransformer, capitals: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """
    Give each destination country a source country with the same token length and a
    capital with a different first token. Returns one row per (destination, source) pair.
    """
    rng = random.Random(seed)
    rows = []
    for country, capital in capitals[["country", "capital"]].values:
        rows.append({
            "country": country,
            "capital": capital,
            "n_tok": len(model.to_tokens(f" {country}", prepend_bos=False)[0]),
            "answer_id": first_token_id(model, f" {capital}"),
        })
    df = pd.DataFrame(rows)

    pairs, dropped = [], []
    for _, group in df.groupby("n_tok"):
        group = group.sample(frac=1, random_state=rng.randrange(2**31)).reset_index(drop=True)
        for i, dest in group.iterrows():
            # Walk the shuffled group from the next element on; take the first valid source.
            candidates = [group.iloc[(i + k) % len(group)] for k in range(1, len(group))]
            src = next((c for c in candidates if c["answer_id"] != dest["answer_id"]), None)
            if src is None:
                dropped.append(dest["country"])
                continue
            pairs.append({
                "dest_country": dest["country"], "dest_capital": dest["capital"], "dest_id": dest["answer_id"],
                "src_country": src["country"], "src_capital": src["capital"], "src_id": src["answer_id"],
                "n_tok": dest["n_tok"],
            })
    if dropped:
        print(f"No valid source for {len(dropped)} countries (alone in their token-length group): "
              + ", ".join(dropped))
    return pd.DataFrame(pairs)


def patch_resid_hook(
    resid: Float[Tensor, "batch seq d_model"],
    hook: HookPoint,
    source: Float[Tensor, "batch d_model"],
    positions: Int[Tensor, "batch"],
) -> Float[Tensor, "batch seq d_model"]:
    """Overwrite one position per prompt (it can differ between prompts) with the source vector."""
    resid[t.arange(resid.shape[0], device=resid.device), positions] = source
    return resid


# What gets patched. resid_pre = before attention, resid_mid = after attention / before the
# MLP, resid_post ("resid") = after the MLP. attn / mlp = just that sub-layer's output.
COMPONENTS = {
    "resid_pre": "resid_pre",
    "resid_mid": "resid_mid",
    "resid": "resid_post",
    "attn": "attn_out",
    "mlp": "mlp_out",
}


def patching_sweep(
    model: HookedTransformer,
    pairs: pd.DataFrame,
    batch_size: int = 25,
) -> tuple[dict[str, dict[str, Float[Tensor, "n_slots n_layers"]]], dict, dict[str, Tensor]]:
    """
    For every component (resid_post, attn_out, mlp_out) x slot x layer, patch the source
    activation into the destination run (one position, one layer, one component at a time).

    Returns results[component] = {
        "src_pct":  % pairs whose top-1 is the source capital,
        "dest_pct": % pairs whose top-1 is still the destination capital,
        "ld_norm":  normalised logit difference, LD = logit(src cap) - logit(dest cap):
                    (mean LD patched - mean LD dest run) / (mean LD src run - mean LD dest run);
                    0 = no effect, 1 = as if the prompt were the source prompt.
    }
    the unpatched baselines, and direct logit attribution on the clean destination run:
    dla["attn"|"mlp"][layer] = mean contribution of that sub-layer's output at " is" to
    logit(own capital) - logit(paired source capital), through the final RMSNorm with the
    scale frozen from the clean run; dla["embed"] is the token embedding's contribution.
    """
    n_layers, n_slots = model.cfg.n_layers, len(SLOT_LABELS)
    names = {c: [utils.get_act_name(h, layer) for layer in range(n_layers)] for c, h in COMPONENTS.items()}
    all_names = [n for ns in names.values() for n in ns]
    stats = {c: {k: t.zeros(n_slots, n_layers) for k in ("src", "dest", "ld")} for c in COMPONENTS}
    dla_names = ([utils.get_act_name("attn_out", l) for l in range(n_layers)]
                 + [utils.get_act_name("mlp_out", l) for l in range(n_layers)]
                 + [utils.get_act_name("resid_pre", 0), "ln_final.hook_scale"])
    dla_sums = {"attn": t.zeros(n_layers), "mlp": t.zeros(n_layers), "embed": t.zeros(1)}
    base = {"dest_prompt_gives_dest": 0, "src_prompt_gives_src": 0, "ld_dest_run": 0.0, "ld_src_run": 0.0}

    dest_prompts = [TEMPLATE.format(country=c) for c in pairs["dest_country"]]
    src_prompts = [TEMPLATE.format(country=c) for c in pairs["src_country"]]

    for i in range(0, len(pairs), batch_size):
        d_batch, s_batch = dest_prompts[i : i + batch_size], src_prompts[i : i + batch_size]
        d_tokens, s_tokens = model.to_tokens(d_batch), model.to_tokens(s_batch)
        dev = d_tokens.device
        b_idx = t.arange(len(d_batch), device=dev)

        # Paired prompts have the same length, so positions are shared within a pair.
        lengths = t.tensor([len(model.to_tokens(p)[0]) for p in d_batch], device=dev)
        n_tok = t.tensor(pairs["n_tok"].values[i : i + batch_size], device=dev)
        last = lengths - 1
        slot_pos = [last - n_tok, last - 1, last]  # country first tok, country last tok, " is"

        dest_ids = t.tensor(pairs["dest_id"].values[i : i + batch_size], device=dev)
        src_ids = t.tensor(pairs["src_id"].values[i : i + batch_size], device=dev)

        def read_out(logits):
            """Top-1 prediction and logit difference at the last position, per prompt."""
            final = logits[b_idx, last].float()
            ld = final[b_idx, src_ids] - final[b_idx, dest_ids]
            return final.argmax(-1), ld

        with t.no_grad():
            src_logits, src_cache = model.run_with_cache(s_tokens, names_filter=all_names)
            pred, ld = read_out(src_logits)
            base["src_prompt_gives_src"] += (pred == src_ids).sum().item()
            base["ld_src_run"] += ld.sum().item()
            del src_logits
            d_logits, d_cache = model.run_with_cache(d_tokens, names_filter=dla_names)
            pred, ld = read_out(d_logits)
            base["dest_prompt_gives_dest"] += (pred == dest_ids).sum().item()
            base["ld_dest_run"] += ld.sum().item()
            del d_logits

            # Direct logit attribution at " is", towards own capital minus the source capital.
            scale = d_cache["ln_final.hook_scale"][b_idx, last].float()            # [batch, 1]
            direction = (model.W_U[:, dest_ids] - model.W_U[:, src_ids]).T.float()  # [batch, d_model]
            w_ln = model.ln_final.w.float()

            def dla(x):  # x: [batch, seq, d_model] -> summed contribution over the batch
                return ((x[b_idx, last].float() / scale) * w_ln * direction).sum().item()

            for layer in range(n_layers):
                dla_sums["attn"][layer] += dla(d_cache["attn_out", layer])
                dla_sums["mlp"][layer] += dla(d_cache["mlp_out", layer])
            dla_sums["embed"] += dla(d_cache["resid_pre", 0])
            del d_cache

            for comp in COMPONENTS:
                for s, pos in enumerate(slot_pos):
                    for layer in range(n_layers):
                        name = names[comp][layer]
                        source = src_cache[name][b_idx, pos]  # [batch, d_model]
                        hook = partial(patch_resid_hook, source=source, positions=pos)
                        pred, ld = read_out(model.run_with_hooks(d_tokens, fwd_hooks=[(name, hook)]))
                        stats[comp]["src"][s, layer] += (pred == src_ids).sum().item()
                        stats[comp]["dest"][s, layer] += (pred == dest_ids).sum().item()
                        stats[comp]["ld"][s, layer] += ld.sum().item()
        del src_cache

    n = len(pairs)
    ld_dest, ld_src = base["ld_dest_run"] / n, base["ld_src_run"] / n
    results = {
        comp: {
            "src_pct": st["src"] / n * 100,
            "dest_pct": st["dest"] / n * 100,
            "ld_norm": (st["ld"] / n - ld_dest) / (ld_src - ld_dest),
        }
        for comp, st in stats.items()
    }
    baseline = {
        "dest_prompt_gives_dest": base["dest_prompt_gives_dest"] / n,
        "src_prompt_gives_src": base["src_prompt_gives_src"] / n,
        "ld_dest_run": ld_dest,
        "ld_src_run": ld_src,
    }
    dla_means = {k: v / n for k, v in dla_sums.items()}
    return results, baseline, dla_means


# ---------------------------------------------------------------------------
# Load model (same path as truth_pca.py)
# ---------------------------------------------------------------------------
device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")
DTYPE = t.bfloat16  # half the memory of the float32 default; 3B params = ~6 GB instead of ~12 GB

hf_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=DTYPE, device_map=device)
with t.device(device):  # build TransformerLens' own copy directly on the GPU, not in RAM first
    model = HookedTransformer.from_pretrained_no_processing(
        MODEL_NAME, hf_model=hf_model, device=device, dtype=DTYPE
    )
del hf_model
if device.type == "cuda":
    t.cuda.empty_cache()
elif device.type == "mps":
    t.mps.empty_cache()


# ---------------------------------------------------------------------------
# Pairs, sweep, report
# ---------------------------------------------------------------------------
pairs = make_pairs(model, pd.read_csv(DATA), seed=SEED)
print(f"{len(pairs)} destination/source pairs, e.g.:")
for _, r in pairs.head(4).iterrows():
    print(f"  dest {r['dest_country']} ({r['dest_capital']})  <-  src {r['src_country']} ({r['src_capital']})")

results, baseline, dla_means = patching_sweep(model, pairs, batch_size=BATCH)
src_pct, dest_pct = results["resid"]["src_pct"], results["resid"]["dest_pct"]
layers = list(range(model.cfg.n_layers))

print(f"\nUnpatched baselines: destination prompt -> own capital {baseline['dest_prompt_gives_dest']:.1%}, "
      f"source prompt -> own capital {baseline['src_prompt_gives_src']:.1%}")
print(f"Mean logit diff (src cap - dest cap): dest run {baseline['ld_dest_run']:.2f}, "
      f"src run {baseline['ld_src_run']:.2f}")
print("\nPer slot: first layer where the patched-in (source) capital wins >= 50%, "
      "and last layer where it does:")
for label, row in zip(SLOT_LABELS, src_pct):
    above = [l for l, v in zip(layers, row.tolist()) if v >= 50]
    span = f"layers {above[0]}-{above[-1]}" if above else "never"
    print(f"  {label:>20s}: {span} (max {row.max():.1f}% at layer {row.argmax().item()})")

ld = {comp: r["ld_norm"] for comp, r in results.items()}
attn_step = ld["resid_mid"] - ld["resid_pre"]   # what attention adds to the transplanted state
mlp_step = ld["resid"] - ld["resid_mid"]        # what the MLP adds to the transplanted state

print("\nNormalised logit diff (0 = no effect, 1 = full switch to source capital).")
print("Largest MLP steps (patch after MLP - patch before MLP), per position:")
for label, row in zip(SLOT_LABELS, mlp_step):
    top = row.topk(3)
    print(f"  {label:>20s}: " + ", ".join(f"L{l} {v:+.2f}" for v, l in zip(top.values.tolist(), top.indices.tolist())))
print("Largest single-component patches (attn_out / mlp_out), per position:")
for comp in ("attn", "mlp"):
    for label, row in zip(SLOT_LABELS, ld[comp]):
        top = row.topk(3)
        print(f"  {comp:>4s} @ {label:>20s}: " + ", ".join(f"L{l} {v:.2f}" for v, l in zip(top.values.tolist(), top.indices.tolist())))

dla_total = dla_means["attn"].sum() + dla_means["mlp"].sum() + dla_means["embed"].sum()
print(f"\nDirect logit attribution at ' is' (own capital - source capital, clean destination run):")
print(f"  sum of attn + MLP + embedding = {dla_total:.2f}; actual logit diff = {-baseline['ld_dest_run']:.2f} "
      "(should match up to bf16 rounding)")
for comp in ("attn", "mlp"):
    top = dla_means[comp].topk(5)
    print(f"  top {comp:>4s} layers: " + ", ".join(f"L{l} {v:+.2f}" for v, l in zip(top.values.tolist(), top.indices.tolist())))

pairs.to_csv("clean_corrupted_pairs.csv", index=False)
print("Saved pairs to clean_corrupted_pairs.csv")


BLUE, ORANGE = "#257de0", "#f47230"  # same palette as truth_pca.py


# ---------------------------------------------------------------------------
# Logit-difference heatmaps
# ---------------------------------------------------------------------------
DIVERGING = [[0, ORANGE], [0.5, "#fbfbfb"], [1, BLUE]]  # orange < 0 < blue


def ld_heatmaps(panels: list[tuple[str, Tensor]], title: str, out_html: str, lim: float | None = None):
    """Stack of slot x layer heatmaps of normalised logit diff, on one shared diverging scale."""
    if lim is None:  # symmetric range fitted to the data, so small effects stay visible
        lim = max(max(z.abs().max().item() for _, z in panels), 0.05)
    f = make_subplots(rows=len(panels), cols=1, shared_xaxes=True, vertical_spacing=0.25 / len(panels),
                      subplot_titles=[name for name, _ in panels])
    for r, (name, z) in enumerate(panels, start=1):
        f.add_trace(go.Heatmap(
            z=z.numpy(), x=layers, y=SLOT_LABELS, zmin=-lim, zmax=lim, colorscale=DIVERGING,
            text=z.numpy().round(2), texttemplate="%{text}", textfont=dict(size=8),
            hovertemplate="Patch at %{y}, layer %{x}: %{z:.3f}<extra></extra>",
            colorbar=dict(title="norm. LD"), showscale=(r == 1),
        ), row=r, col=1)
        f.update_yaxes(autorange="reversed", row=r, col=1)
    f.update_xaxes(title_text="Layer", dtick=2, row=len(panels), col=1)
    f.update_layout(title=title, template="plotly_white", height=230 * len(panels) + 120, width=1300)
    f.write_html(out_html)
    print(f"Saved {out_html}")
    f.show()


# Residual stream patched at three points of each layer, and the steps between them.
ld_heatmaps(
    [
        ("resid_pre patched (before attention): normalised logit diff", ld["resid_pre"]),
        ("resid_mid patched (after attention, before MLP)", ld["resid_mid"]),
        ("resid_post patched (after MLP)", ld["resid"]),
        ("Attention step: resid_mid - resid_pre", attn_step),
        ("MLP step: resid_post - resid_mid", mlp_step),
    ],
    title=f"Where in each layer does the transplanted state carry the capital? ({len(pairs)} pairs; "
          "1 = full switch to source capital)",
    out_html="clean_corrupted_resid_stages.html",
    lim=1.0,  # all on the same 0-1 meaning; steps are differences of these
)

# Only one sub-layer's output patched.
ld_heatmaps(
    [
        ("attn_out patched (only that layer's attention output): normalised logit diff", ld["attn"]),
        ("mlp_out patched (only that layer's MLP output): normalised logit diff", ld["mlp"]),
    ],
    title=f"Single-component patching ({len(pairs)} pairs; 1 = full switch to source capital)",
    out_html="clean_corrupted_attn_mlp.html",
)


# ---------------------------------------------------------------------------
# Direct logit attribution plot
# ---------------------------------------------------------------------------
dla_fig = go.Figure()
for comp, color, dash, name in [("attn", ORANGE, "dash", "Attention output"), ("mlp", BLUE, "solid", "MLP output")]:
    dla_fig.add_trace(go.Scatter(
        x=layers, y=dla_means[comp].tolist(), mode="lines+markers", name=name,
        line=dict(color=color, width=2, dash=dash), marker=dict(size=7),
        hovertemplate="Layer %{x}: %{y:+.2f} logits<extra>%{fullData.name}</extra>",
    ))
dla_fig.add_hline(y=0, line=dict(color="gray", width=1, dash="dot"))
dla_fig.update_layout(
    title=f"Direct logit attribution at “ is”: logit(own capital) − logit(other capital), clean run "
          f"(mean over {len(pairs)} pairs; embedding term {dla_means['embed'].item():+.2f})",
    xaxis=dict(title="Layer", dtick=2),
    yaxis=dict(title="Mean direct contribution (logits)"),
    template="plotly_white", height=500, width=1100, hovermode="x unified",
)
dla_fig.write_html("clean_corrupted_dla.html")
print("Saved clean_corrupted_dla.html")
dla_fig.show()
