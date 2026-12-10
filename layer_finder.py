"""Logit lens: from which layer does the model's top guess become the right capital?

Uses the template of capitals_sanity_checks.py, cut just before the answer:
    "The capital of {country} is"  ->  should predict " {capital}"
For every layer and every token position (template slot), the residual stream (resid_post) is passed through the
final norm and the unembedding, and we record the % of prompts whose top-1 token is
the correct capital: a line plot for the " is" token, and a slot x layer heatmap.

Capitals can span several tokens (" Buenos Aires"), so a prompt counts as correct when
the top-1 token is the *first* token of " {capital}".

Model loading is copied from truth_pca.py (bf16, built straight on the GPU) to keep
RAM usage down.
"""

import pandas as pd
import plotly.graph_objects as go
import torch as t

from jaxtyping import Float, Int
from torch import Tensor
from transformer_lens import HookedTransformer, utils
from transformers import AutoModelForCausalLM


MODEL_NAME = "Qwen/Qwen2.5-3B"
DATA = "capitals.csv"  # made by fetch_capitals.py
BATCH = 50
TEMPLATE = "The capital of {country} is"


def first_token_id(model: HookedTransformer, text: str) -> int:
    """Id of the first token of `text` (no BOS)."""
    return model.to_tokens(text, prepend_bos=False)[0, 0].item()


def slot_positions(model: HookedTransformer, country: str) -> tuple[list[str], list[int]] | None:
    """
    Map the template's slots to token positions for one prompt, so prompts whose country
    spans a different number of tokens can be aligned. Returns (slot labels, positions),
    or None if the full prompt doesn't tokenize as prefix + country + " is".
    """
    prefix = TEMPLATE.split(" {country}")[0]                       # "The capital of"
    prefix_strs = model.to_str_tokens(prefix)                       # includes BOS if the model prepends it
    n_country = len(model.to_tokens(f" {country}", prepend_bos=False)[0])
    full_len = len(model.to_tokens(TEMPLATE.format(country=country))[0])
    if full_len != len(prefix_strs) + n_country + 1:
        return None
    labels = [repr(s_)[1:-1] for s_ in prefix_strs] + ["country (first tok)", "country (last tok)", "is"]
    p = len(prefix_strs)
    positions = list(range(p)) + [p, p + n_country - 1, full_len - 1]
    return labels, positions


def logit_lens_all_positions(
    prompts: list[str],
    positions: Int[Tensor, "n n_slots"],
    answer_ids: Int[Tensor, "n"],
    model: HookedTransformer,
    batch_size: int = 25,
) -> tuple[Float[Tensor, "n_slots n_layers"], Int[Tensor, "n_layers n"]]:
    """
    Logit lens on every residual-stream vector (resid_post, every layer x every slot).
    Returns the fraction of prompts whose top-1 token is the answer, shape [n_slots, n_layers],
    and the top-1 token id at the last slot (" is") per layer per prompt, for inspection.
    """
    n_layers, n_slots = model.cfg.n_layers, positions.shape[1]
    layer_names = [utils.get_act_name("resid_post", layer) for layer in range(n_layers)]
    correct = t.zeros(n_slots, n_layers)
    top1_last = t.zeros(n_layers, len(prompts), dtype=t.long)

    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        tokens = model.to_tokens(batch)  # right-padded; slot positions are valid for every prompt
        pos = positions[i : i + batch_size].to(tokens.device)          # [batch, n_slots]
        batch_idx = t.arange(len(batch), device=tokens.device)[:, None]
        targets = answer_ids[i : i + batch_size].to(tokens.device)[:, None]

        with t.no_grad():
            _, cache = model.run_with_cache(tokens, names_filter=layer_names)
            for layer in range(n_layers):
                resid = cache["resid_post", layer][batch_idx, pos]                # [batch, n_slots, d_model]
                pred = model.unembed(model.ln_final(resid)).argmax(dim=-1)       # [batch, n_slots]
                correct[:, layer] += (pred == targets).sum(dim=0).float().cpu()
                top1_last[layer, i : i + len(batch)] = pred[:, -1].cpu()
        del cache

    return correct / len(prompts), top1_last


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
# Prompts and answers (first token of the capital)
# ---------------------------------------------------------------------------
pairs = pd.read_csv(DATA)[["country", "capital"]].reset_index(drop=True)
pairs["answer_id"] = [first_token_id(model, f" {cap}") for cap in pairs["capital"]]
n_multi = sum(len(model.to_tokens(f" {cap}", prepend_bos=False)[0]) > 1 for cap in pairs["capital"])
print(f"{len(pairs)} prompts; {n_multi} capitals are multi-token and are scored on their first token.")

slots = [slot_positions(model, c) for c in pairs["country"]]
n_bad = sum(sl is None for sl in slots)
if n_bad:
    print(f"Skipping {n_bad} prompts whose tokenization doesn't split as prefix + country + ' is'.")
pairs = pairs[[sl is not None for sl in slots]].reset_index(drop=True)
slots = [sl for sl in slots if sl is not None]
slot_labels = slots[0][0]

prompts = [TEMPLATE.format(country=c) for c in pairs["country"]]
answer_ids = t.tensor(pairs["answer_id"].values, dtype=t.long)
positions = t.tensor([pos for _, pos in slots], dtype=t.long)  # [n, n_slots]


# ---------------------------------------------------------------------------
# Logit lens
# ---------------------------------------------------------------------------
heat, top1 = logit_lens_all_positions(prompts, positions, answer_ids, model, batch_size=BATCH)
heat_pct = heat * 100                    # [n_slots, n_layers]
acc_pct = heat_pct[-1].tolist()          # the " is" slot: the position that predicts the capital
layers = list(range(model.cfg.n_layers))

print("\nBest layer per slot (logit lens, top-1 = right capital):")
for label, row in zip(slot_labels, heat_pct):
    print(f"  {label:>20s}: max {row.max():5.1f}% at layer {row.argmax().item()}")

print("\nLayer | top-1 = right capital at ' is'")
for layer, a in zip(layers, acc_pct):
    print(f"{layer:5d} | {a:5.1f}%")

first_50 = next((l for l, a in zip(layers, acc_pct) if a >= 50), None)
print(f"\nFinal layer accuracy: {acc_pct[-1]:.1f}%")
print(f"First layer reaching 50%: {first_50}")

# A few examples of what the lens predicts along the way.
show_layers = sorted({layers[len(layers) // 2], first_50 if first_50 is not None else layers[-2], layers[-1]})
print("\nExample top-1 guesses at layers " + ", ".join(map(str, show_layers)) + ":")
for j in range(min(8, len(prompts))):
    guesses = " | ".join(f"L{l}: {model.to_string(top1[l, j].item())!r}" for l in show_layers)
    print(f"  {prompts[j]!r} (answer {pairs['capital'][j]!r}): {guesses}")


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
BLUE = "#257de0"  # same palette as truth_pca.py
fig = go.Figure(go.Scatter(
    x=layers, y=acc_pct, mode="lines+markers",
    line=dict(color=BLUE, width=2), marker=dict(size=7),
    name="Top-1 = right capital",
    hovertemplate="Layer %{x}: %{y:.1f}%<extra></extra>",
))
fig.update_layout(
    title=f"Logit lens: when does the right capital become the top guess? "
          f"({len(prompts)} prompts, “{TEMPLATE.format(country='…')}”)",
    xaxis=dict(title="Layer", dtick=2),
    yaxis=dict(title="% prompts where the right capital is the top-1 token", range=[0, 102]),
    template="plotly_white", height=500, width=1000,
)
OUT_HTML = "layer_finder.html"
fig.write_html(OUT_HTML)
print(f"\nSaved plot to {OUT_HTML}")
fig.show()

# Heatmap: every slot x every layer.
heat_fig = go.Figure(go.Heatmap(
    z=heat_pct.numpy(), x=layers, y=slot_labels,
    zmin=0, zmax=100,
    colorscale=[[0, "#f4f8fd"], [1, BLUE]],  # single-hue sequential: light = 0%, blue = 100%
    colorbar=dict(title="% right"),
    text=heat_pct.round().int().numpy(), texttemplate="%{text}", textfont=dict(size=9),
    hovertemplate="Slot %{y}, layer %{x}: %{z:.1f}% top-1 = right capital<extra></extra>",
))
heat_fig.update_layout(
    title=f"Logit lens on every residual vector: % prompts whose top-1 token is the right capital "
          f"({len(prompts)} prompts)",
    xaxis=dict(title="Layer", dtick=2),
    yaxis=dict(title="Token (template slot)", autorange="reversed"),
    template="plotly_white", height=450, width=1300,
)
HEAT_HTML = "layer_finder_heatmap.html"
heat_fig.write_html(HEAT_HTML)
print(f"Saved heatmap to {HEAT_HTML}")
heat_fig.show()
