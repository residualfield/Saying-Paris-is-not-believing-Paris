"""Clean/corrupted MLP patching for one fact pair, then attribution patching on neurons.

Clean:     "The capital of France is"  -> " Paris"
Corrupted: "The capital of {X} is"     -> " {capital of X}", for each X in CORRUPT_PAIRS
Metric:    LD = logit(" Paris") - logit(first token of X's capital) at the last token (" is").

Every analysis is run per pair, then averaged over pairs after normalising by the pair's
gap (LD clean - LD corrupted), so pairs with a bigger logit gap don't dominate.

1. mlp_patching_sweep: for each layer and each token position, the corrupted (Germany)
   MLP output (mlp_out) is patched into the clean (France) run, one (layer, position) at a
   time. Everything else, including attention outputs and the residual stream going into
   the MLP, stays from the France run. A large drop in LD means that MLP, at that token,
   writes information the model needs to say Paris rather than Berlin.
   Patching mlp_out is equivalent to patching the MLP's neuron activations (hook_post):
   mlp_out = hook_post @ W_out + b_out is the same linear map in both runs.
   Normalised score (hover): (LD patched - LD corrupted) / (LD clean - LD corrupted),
   1 = unaffected (still Paris), 0 = as if the prompt were about Germany.
   BOS / "The" / " capital" / " of" are identical in both prompts and attention is causal,
   so patching them changes nothing; they are kept so every token appears.

2. attribution_patching: first-order Taylor estimate of patching each single MLP neuron
   (hook_post) at chosen (layer, token) targets:
       attr[n] = (a_corrupt[n] - a_clean[n]) * dLD/da[n]   (gradient on the clean run)
   One forward + one backward pass for all neurons and all targets. Checked against
   (a) the real whole-MLP patch from the sweep (sum of attributions should match it) and
   (b) real single-neuron patches for the top-K neurons.

Model loading is copied from truth_pca.py (bf16, built straight on the GPU).
"""

import plotly.graph_objects as go
import torch as t

from jaxtyping import Float, Int
from plotly.subplots import make_subplots
from torch import Tensor
from transformer_lens import HookedTransformer, utils
from transformer_lens.hook_points import HookPoint
from transformers import AutoModelForCausalLM


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
CLEAN_COUNTRY, CLEAN_CAPITAL = "France", "Paris"
# Each one is patched into the France run in turn. Multi-token capitals are scored on their
# first token (" Buenos" for Buenos Aires), like in layer_finder.py.
CORRUPT_PAIRS = [
    ("Belgium", "Brussels"), ("Japan", "Tokyo"), ("Italy", "Rome"), ("Spain", "Madrid"),
    ("Portugal", "Lisbon"), ("Argentina", "Buenos Aires"), ("Sweden", "Stockholm"),
    ("Bulgaria", "Sofia"), ("Canada", "Ottawa"), ("Egypt", "Cairo"),
    # Added for regional diversity; country and capital are each a single token.
    ("Kenya", "Nairobi"), ("Tunisia", "Tunis"),                            # Africa
    ("Peru", "Lima"), ("Chile", "Santiago"),                               # South America
    ("China", "Beijing"), ("Thailand", "Bangkok"), ("Pakistan", "Islamabad"),
    ("Philippines", "Manila"), ("Iran", "Tehran"), ("Iraq", "Baghdad"),    # Asia
]
TEMPLATE = "The capital of {country} is"
HOOK = "mlp_out"  # sweep: only the MLP's output; "resid_post" would patch the whole residual stream
# Attribution-patching targets: (layer, token), token = "is" (last token) or "country"
# (the country's last token).
ATTR_TARGETS = [(31, "is")]  # (8, "country") set aside for now; add it back here to include it
TOP_CUM = 1500  # neurons shown in the cumulative-share plot
TOP_K = 100  # neurons per target to list and to check with real single-neuron patches
MODEL_NAME = "Qwen/Qwen2.5-3B"

BLUE, ORANGE = "#257de0", "#f47230"  # same palette as truth_pca.py
DIVERGING = [[0, ORANGE], [0.5, "#fbfbfb"], [1, BLUE]]  # orange = towards Berlin, blue = Paris


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def first_token(model: HookedTransformer, text: str) -> int:
    """Id of the first token of `text` (no BOS)."""
    return model.to_tokens(text, prepend_bos=False)[0, 0].item()


def logit_diff(logits: Float[Tensor, "batch pos d_vocab"], good_id: int, bad_id: int) -> Float[Tensor, "batch"]:
    """logit(good) - logit(bad) at the last position."""
    final = logits[:, -1].float()
    return final[:, good_id] - final[:, bad_id]


def patch_diagonal_hook(
    act: Float[Tensor, "n_pos pos d"],
    hook: HookPoint,
    source: Float[Tensor, "pos d"],
) -> Float[Tensor, "n_pos pos d"]:
    """Batch row p gets the source activation at position p only (one patch per row)."""
    p = t.arange(act.shape[0], device=act.device)
    act[p, p] = source[p]
    return act


# ---------------------------------------------------------------------------
# 1. Layer x token patching sweep
# ---------------------------------------------------------------------------
@t.no_grad()
def mlp_patching_sweep(
    model: HookedTransformer,
    clean_tokens: Int[Tensor, "1 pos"],
    corrupt_tokens: Int[Tensor, "1 pos"],
    good_id: int,
    bad_id: int,
    hook: str = "mlp_out",
) -> tuple[Float[Tensor, "pos n_layers"], float, float]:
    """
    Patch the corrupted activation at `hook` into the clean run, for every layer x position.
    Each layer is one forward pass with one copy of the clean prompt per position.
    Returns (LD per position x layer, LD clean, LD corrupted).
    """
    assert clean_tokens.shape == corrupt_tokens.shape, (
        "Clean and corrupted prompts must have the same number of tokens so positions line up: "
        f"{model.to_str_tokens(clean_tokens)} vs {model.to_str_tokens(corrupt_tokens)}"
    )
    n_layers, n_pos = model.cfg.n_layers, clean_tokens.shape[1]
    names = [utils.get_act_name(hook, layer) for layer in range(n_layers)]

    ld_clean = logit_diff(model(clean_tokens), good_id, bad_id).item()
    corrupt_logits, corrupt_cache = model.run_with_cache(corrupt_tokens, names_filter=names)
    ld_corrupt = logit_diff(corrupt_logits, good_id, bad_id).item()

    ld_patched = t.zeros(n_pos, n_layers)
    batch = clean_tokens.expand(n_pos, -1)  # one copy of the clean prompt per position to patch
    for layer in range(n_layers):
        source = corrupt_cache[names[layer]][0]  # [pos, d]
        fn = lambda act, hook, source=source: patch_diagonal_hook(act, hook, source)
        logits = model.run_with_hooks(batch, fwd_hooks=[(names[layer], fn)])
        ld_patched[:, layer] = logit_diff(logits, good_id, bad_id).cpu()
        del logits
    return ld_patched, ld_clean, ld_corrupt


def plot_patching_heatmap(
    ld_patched: Float[Tensor, "pos n_layers"],
    ld_clean: float,
    ld_corrupt: float,
    pos_labels: list[str],
    hook: str,
    clean_prompt: str,
    corrupt_prompt: str,
    good: str,
    bad: str,
) -> go.Figure:
    """Diverging heatmap of the raw LD; hover also shows the normalised score."""
    ld_norm = (ld_patched - ld_corrupt) / (ld_clean - ld_corrupt)
    lim = max(abs(ld_clean), abs(ld_corrupt), ld_patched.abs().max().item())
    fig = go.Figure(go.Heatmap(
        z=ld_patched.numpy(), x=list(range(ld_patched.shape[1])), y=pos_labels,
        zmin=-lim, zmax=lim, colorscale=DIVERGING, customdata=ld_norm.numpy(),
        text=ld_patched.numpy().round(1), texttemplate="%{text}", textfont=dict(size=8),
        hovertemplate=("Patch %{y}, layer %{x}<br>LD %{z:+.2f}<br>"
                       f"normalised %{{customdata:.2f}} (1 = still {good}, 0 = {bad})<extra></extra>"),
        colorbar=dict(title=f"logit({good})<br>− logit({bad})"),
    ))
    fig.update_layout(
        title=(f"Patching {hook} from “{corrupt_prompt}” into “{clean_prompt}” "
               f"(clean LD {ld_clean:+.2f}, corrupted LD {ld_corrupt:+.2f})"),
        xaxis=dict(title="Layer", dtick=2),
        yaxis=dict(title="Patched token", autorange="reversed"),
        template="plotly_white", height=420, width=1300,
    )
    return fig


# ---------------------------------------------------------------------------
# 2. Attribution patching on MLP neurons
# ---------------------------------------------------------------------------
def attribution_patching(
    model: HookedTransformer,
    clean_tokens: Int[Tensor, "1 pos"],
    corrupt_tokens: Int[Tensor, "1 pos"],
    good_id: int,
    bad_id: int,
    targets: list[tuple[int, int]],
) -> dict[tuple[int, int], dict[str, Tensor]]:
    """
    First-order estimate of patching each MLP neuron (hook_post) at each (layer, position)
    target from the corrupted run into the clean run:
        attr[n] = (a_corrupt[n] - a_clean[n]) * dLD/da[n]
    with the gradient of LD taken on the clean run. Returns, per target, the attribution,
    the activation difference and the gradient (each [d_mlp], float32, on CPU).
    """
    names = sorted({utils.get_act_name("post", layer) for layer, _ in targets})

    with t.no_grad():
        _, corrupt_cache = model.run_with_cache(corrupt_tokens, names_filter=names)

    # Gradients only w.r.t. activations: weights are frozen so backward doesn't allocate
    # a gradient for every parameter (~6 GB in bf16).
    for p in model.parameters():
        p.requires_grad_(False)

    saved: dict[str, Tensor] = {}

    def embed_leaf_hook(act, hook):
        # Make the embeddings a leaf that requires grad, so every later activation is
        # part of the autograd graph.
        return act.detach().requires_grad_(True)

    def save_hook(act, hook):
        act.retain_grad()
        saved[hook.name] = act
        return act

    with t.enable_grad():
        logits = model.run_with_hooks(
            clean_tokens,
            fwd_hooks=[("hook_embed", embed_leaf_hook)] + [(n, save_hook) for n in names],
        )
        ld = logit_diff(logits, good_id, bad_id)[0]
        ld.backward()

    out = {}
    for layer, pos in targets:
        name = utils.get_act_name("post", layer)
        a_clean = saved[name][0, pos].detach().float()
        grad = saved[name].grad[0, pos].float()
        delta = corrupt_cache[name][0, pos].float() - a_clean
        out[(layer, pos)] = {"attr": (delta * grad).cpu(), "delta": delta.cpu(), "grad": grad.cpu()}
    del saved, logits, corrupt_cache
    return out


@t.no_grad()
def patch_single_neurons(
    model: HookedTransformer,
    clean_tokens: Int[Tensor, "1 pos"],
    corrupt_tokens: Int[Tensor, "1 pos"],
    good_id: int,
    bad_id: int,
    layer: int,
    pos: int,
    neurons: list[int],
) -> Float[Tensor, "k"]:
    """Real effect on LD of patching each listed neuron alone (one batch row per neuron)."""
    name = utils.get_act_name("post", layer)
    _, corrupt_cache = model.run_with_cache(corrupt_tokens, names_filter=[name])
    corrupt_vals = corrupt_cache[name][0, pos, neurons]  # [k]
    idx = t.tensor(neurons, device=corrupt_vals.device)
    rows = t.arange(len(neurons), device=corrupt_vals.device)

    def hook_fn(act, hook):
        act[rows, pos, idx] = corrupt_vals
        return act

    ld_clean = logit_diff(model(clean_tokens), good_id, bad_id)[0]
    logits = model.run_with_hooks(clean_tokens.expand(len(neurons), -1), fwd_hooks=[(name, hook_fn)])
    return (logit_diff(logits, good_id, bad_id) - ld_clean).cpu()


# ---------------------------------------------------------------------------
# 3. Attribution patching for every ordered pair of countries
# ---------------------------------------------------------------------------
@t.no_grad()
def final_logits_and_acts(
    model: HookedTransformer, tokens: Int[Tensor, "n pos"], layer: int, pos: int
) -> tuple[Float[Tensor, "n d_vocab"], Float[Tensor, "n d_mlp"]]:
    """Last-token logits and the MLP neuron activations (hook_post) at `layer`, `pos`, for each prompt."""
    name = utils.get_act_name("post", layer)
    logits, cache = model.run_with_cache(tokens, names_filter=[name])
    return logits[:, -1].float(), cache[name][:, pos].float()


def attribution_all_pairs(
    model: HookedTransformer,
    tokens: Int[Tensor, "n pos"],
    answer_ids: list[int],
    layer: int,
    pos: int,
) -> tuple[Float[Tensor, "n n d_mlp"], Float[Tensor, "n n"]]:
    """
    Attribution patching for every ordered pair (clean i, corrupted j), i != j, at one
    (layer, position), all prompts the same length:
        attr[i, j, n] = (a_j[n] - a_i[n]) * dLD_ij/da_i[n],  LD_ij = logit(ans_i) - logit(ans_j)
    with the gradient on clean run i. Returns attr / gap[i, j] (diagonal 0) and the gaps
    gap[i, j] = LD_ij on run i - LD_ij on run j.

    For each clean country, the partners are the rows of one batch (rows don't interact),
    so all its pairs take one forward + backward pass.
    """
    n = tokens.shape[0]
    ans = t.tensor(answer_ids, device=tokens.device)
    logits, acts = final_logits_and_acts(model, tokens, layer, pos)   # [n, d_vocab], [n, d_mlp]
    own = logits[t.arange(n), ans]                                      # logit of own capital, per run
    cross = logits[:, ans]                                              # cross[k, j] = run k's logit for ans_j
    ld_on_clean = own[:, None] - cross                                  # [i, j]: LD_ij on run i
    ld_on_corrupt = cross.T - own[None, :]                              # [i, j]: LD_ij on run j
    gaps = ld_on_clean - ld_on_corrupt

    for p in model.parameters():
        p.requires_grad_(False)
    name = utils.get_act_name("post", layer)
    attr = t.zeros(n, n, model.cfg.d_mlp)

    for i in range(n):
        partners = [j for j in range(n) if j != i]
        saved = {}

        def embed_leaf_hook(act, hook):
            return act.detach().requires_grad_(True)

        def save_hook(act, hook):
            act.retain_grad()
            saved["post"] = act
            return act

        with t.enable_grad():
            out = model.run_with_hooks(
                tokens[i : i + 1].expand(len(partners), -1),
                fwd_hooks=[("hook_embed", embed_leaf_hook), (name, save_hook)],
            )
            final = out[:, -1].float()
            rows = t.arange(len(partners), device=final.device)
            ld = final[rows, ans[i]] - final[rows, ans[partners]]  # one LD per row
            ld.sum().backward()  # rows are independent, so row r's grad is d LD_r / d act_r

        grad = saved["post"].grad[:, pos].float()                       # [n-1, d_mlp]
        delta = acts[partners] - acts[i]                                # [n-1, d_mlp]
        attr[i, partners] = (delta * grad / gaps[i, partners, None]).cpu()
        del saved, out
    return attr, gaps.cpu()


def top_set(score: Float[Tensor, "d_mlp"], k: int) -> list[int]:
    """Indices of the k neurons with the largest |score|."""
    return score.abs().argsort(descending=True)[:k].tolist()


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
# Prompts and answers
# ---------------------------------------------------------------------------
clean_prompt = TEMPLATE.format(country=CLEAN_COUNTRY)
clean_tokens = model.to_tokens(clean_prompt)
good_id = first_token(model, f" {CLEAN_CAPITAL}")

pairs = []
for country, capital in CORRUPT_PAIRS:
    tokens = model.to_tokens(TEMPLATE.format(country=country))
    bad_id = first_token(model, f" {capital}")
    if tokens.shape != clean_tokens.shape:
        print(f"Skipping {country}: {tokens.shape[1]} tokens vs {clean_tokens.shape[1]} for {CLEAN_COUNTRY}.")
        continue
    if bad_id == good_id:
        print(f"Skipping {country}: its capital starts with the same token as {CLEAN_CAPITAL}.")
        continue
    pairs.append({"country": country, "capital": capital, "tokens": tokens, "bad_id": bad_id,
                  "bad_str": model.to_string(bad_id)})
countries = [p["country"] for p in pairs]
n_pairs, n_layers, n_pos = len(pairs), model.cfg.n_layers, clean_tokens.shape[1]

str_tokens = model.to_str_tokens(clean_tokens)
pos_labels = [tok if i != n_pos - 2 else f"{tok} / X" for i, tok in enumerate(str_tokens)]
print(f"{n_pairs} pairs vs {CLEAN_COUNTRY}; positions: {pos_labels}")


# ---------------------------------------------------------------------------
# 1. Sweep, per pair
# ---------------------------------------------------------------------------
effect = t.zeros(n_pairs, n_pos, n_layers)  # share of the Paris-vs-X gap removed by the patch
gaps = []
print(f"\nBaselines, LD = logit({CLEAN_CAPITAL!r}) - logit(X's capital):")
for i, p in enumerate(pairs):
    ld_patched, ld_clean, ld_corrupt = mlp_patching_sweep(
        model, clean_tokens, p["tokens"], good_id, p["bad_id"], hook=HOOK
    )
    p.update(ld_patched=ld_patched, ld_clean=ld_clean, ld_corrupt=ld_corrupt)
    gap = ld_clean - ld_corrupt
    gaps.append(gap)
    effect[i] = (ld_clean - ld_patched) / gap  # 0 = no effect, 1 = as if the prompt were about X
    warn = "  <- WARNING: a baseline doesn't prefer its own capital" if ld_clean <= 0 or ld_corrupt >= 0 else ""
    print(f"  {p['country']:>10s} ({p['bad_str']!r}): clean {ld_clean:+.2f}, corrupted {ld_corrupt:+.2f}{warn}")

mean_effect = effect.mean(dim=0)
print(f"\nLargest mean effects (patching {HOOK} from X into {CLEAN_COUNTRY}; 1 = full switch):")
for idx in mean_effect.flatten().argsort(descending=True)[:10].tolist():
    pos, layer = divmod(idx, n_layers)
    vals = effect[:, pos, layer]
    print(f"  layer {layer:2d}, token {pos_labels[pos]!r}: mean {vals.mean():.2f} "
          f"(min {vals.min():.2f}, max {vals.max():.2f})")

SEQ_ORANGE = [[0, "#fbfbfb"], [1, ORANGE]]
layers = list(range(n_layers))

mean_fig = go.Figure(go.Heatmap(
    z=mean_effect.numpy(), x=layers, y=pos_labels, zmin=min(0.0, mean_effect.min().item()), zmax=1,
    colorscale=SEQ_ORANGE, text=mean_effect.numpy().round(2), texttemplate="%{text}", textfont=dict(size=8),
    hovertemplate="Patch %{y}, layer %{x}: mean share removed %{z:.3f}<extra></extra>",
    colorbar=dict(title="share of gap<br>removed"),
))
mean_fig.update_layout(
    title=(f"Patching {HOOK} from “{TEMPLATE.format(country='X')}” into “{clean_prompt}”: "
           f"share of the logit({CLEAN_CAPITAL}) − logit(X's capital) gap removed, mean over {n_pairs} countries"),
    xaxis=dict(title="Layer", dtick=2), yaxis=dict(title="Patched token", autorange="reversed"),
    template="plotly_white", height=420, width=1300,
)
mean_fig.write_html(f"find_weights_{HOOK}_mean.html")
print(f"Saved find_weights_{HOOK}_mean.html")
mean_fig.show()

# Small multiples: one heatmap per country, only the rows that can change (country, " is").
rows_shown = [n_pos - 2, n_pos - 1]
grid = make_subplots(rows=(n_pairs + 1) // 2, cols=2, shared_xaxes=True, vertical_spacing=0.04,
                     horizontal_spacing=0.06, subplot_titles=[f"{p['country']} ({p['bad_str'].strip()})" for p in pairs])
for i, p in enumerate(pairs):
    z = effect[i][rows_shown]
    grid.add_trace(go.Heatmap(
        z=z.numpy(), x=layers, y=["country", "is"], zmin=0, zmax=1, colorscale=SEQ_ORANGE,
        showscale=(i == 0), colorbar=dict(title="share<br>removed"),
        hovertemplate=f"{p['country']}: patch %{{y}}, layer %{{x}}: %{{z:.2f}}<extra></extra>",
    ), row=i // 2 + 1, col=i % 2 + 1)
for c in (1, 2):
    grid.update_xaxes(title_text="Layer", row=(n_pairs + 1) // 2, col=c)
grid.update_yaxes(autorange="reversed")
grid.update_layout(title=f"Per-country patching of {HOOK} into the {CLEAN_COUNTRY} run (share of gap removed)",
                   template="plotly_white", height=170 * ((n_pairs + 1) // 2) + 120, width=1300)
grid.write_html(f"find_weights_{HOOK}_by_country.html")
print(f"Saved find_weights_{HOOK}_by_country.html")
grid.show()


# ---------------------------------------------------------------------------
# 2. Attribution patching on neurons, per pair
# ---------------------------------------------------------------------------
token_pos = {"is": n_pos - 1, "country": n_pos - 2}  # country = its last token
targets = [(layer, token_pos[tok]) for layer, tok in ATTR_TARGETS]
d_mlp = model.cfg.d_mlp

# attr_norm[target][i, n] = estimated change in LD from patching neuron n, divided by pair i's gap.
# Negative = the neuron (in the France run) supports Paris over X's capital.
attr_norm = {tg: t.zeros(n_pairs, d_mlp) for tg in targets}
for i, p in enumerate(pairs):
    out = attribution_patching(model, clean_tokens, p["tokens"], good_id, p["bad_id"], targets)
    for tg in targets:
        attr_norm[tg][i] = out[tg]["attr"] / gaps[i]

# Output-weight direction "Paris minus the other capitals" (mean over pairs).
bad_ids = t.tensor([p["bad_id"] for p in pairs], device=model.W_U.device)
unembed_dir = (model.W_U[:, good_id] - model.W_U[:, bad_ids].mean(dim=1)).float()

scatter = make_subplots(rows=len(targets), cols=1, vertical_spacing=0.3 / len(targets), subplot_titles=[
    f"Layer {layer}, token {pos_labels[pos]!r}" for layer, pos in targets
])
by_country = make_subplots(rows=1, cols=len(targets), horizontal_spacing=0.12, subplot_titles=[
    f"Layer {layer}, token {pos_labels[pos]!r}" for layer, pos in targets
])
for r, ((layer, pos), (_, tok)) in enumerate(zip(targets, ATTR_TARGETS), start=1):
    A = attr_norm[(layer, pos)]           # [n_pairs, d_mlp]
    mean_attr = A.mean(dim=0)
    top = mean_attr.abs().argsort(descending=True)[:TOP_K].tolist()

    # Real single-neuron patches for the top neurons, per pair, same normalisation.
    real = t.stack([
        patch_single_neurons(model, clean_tokens, p["tokens"], good_id, p["bad_id"], layer, pos, top) / gaps[i]
        for i, p in enumerate(pairs)
    ])                                     # [n_pairs, TOP_K]
    real_mean = real.mean(dim=0)
    sign_agree = (t.sign(A[:, top]) == t.sign(mean_attr[top])).sum(dim=0)
    w_dir = (model.W_out[layer][top].float() @ unembed_dir).cpu()

    print(f"\nAttribution patching, layer {layer}, token {pos_labels[pos]!r} ({tok}); "
          "values are shares of each pair's gap, mean over pairs:")
    print(f"  {'country':>10s} {'sum attr':>9s} {'real whole-MLP':>15s}")
    for i, p in enumerate(pairs):
        real_whole = -effect[i, pos, layer].item() if HOOK in ("mlp_out", "post") else float("nan")
        print(f"  {p['country']:>10s} {A[i].sum().item():+9.3f} {real_whole:+15.3f}")
    print(f"  {'neuron':>7s} {'mean attr':>10s} {'mean real':>10s} {'same sign':>10s} {'W_out·(Paris−others)':>21s}")
    for k, n in enumerate(top):
        print(f"  {n:7d} {mean_attr[n]:+10.4f} {real_mean[k]:+10.4f} {sign_agree[k]:>6d}/{n_pairs:<3d} {w_dir[k]:+21.3f}")

    lim = max(mean_attr.abs().max().item(), 1e-6)
    scatter.add_trace(go.Scatter(
        x=list(range(d_mlp)), y=mean_attr.numpy(), mode="markers",
        marker=dict(size=4, color=mean_attr.numpy(), colorscale=DIVERGING, cmin=-lim, cmax=lim),
        showlegend=False, hovertemplate="Neuron %{x}: mean attribution %{y:+.4f}<extra></extra>",
    ), row=r, col=1)
    scatter.add_trace(go.Scatter(
        x=top, y=real_mean.numpy(), mode="markers", marker=dict(size=9, symbol="x", color="black"),
        name="Real single-neuron patch, mean over pairs (top neurons)", showlegend=(r == 1),
        hovertemplate="Neuron %{x}: mean real %{y:+.4f}<extra></extra>",
    ), row=r, col=1)
    scatter.update_yaxes(title_text="share of gap (est.)", row=r, col=1)

    z = A[:, top].T                        # [TOP_K, n_pairs]
    zl = max(z.abs().max().item(), 1e-6)
    by_country.add_trace(go.Heatmap(
        z=z.numpy(), x=countries, y=[f"n{n}" for n in top], zmin=-zl, zmax=zl, colorscale=DIVERGING,
        customdata=real.T.numpy(), showscale=(r == 1), colorbar=dict(title="share<br>of gap"),
        hovertemplate="Neuron %{y}, vs %{x}: attribution %{z:+.4f}, real %{customdata:+.4f}<extra></extra>",
    ), row=1, col=r)
    by_country.update_yaxes(autorange="reversed", row=1, col=r)

scatter.update_xaxes(title_text="MLP neuron", row=len(targets), col=1)
scatter.update_layout(
    title=(f"Attribution patching per MLP neuron, mean over {n_pairs} countries patched into {CLEAN_COUNTRY} "
           "(share of the Paris-vs-X gap; negative = neuron supports Paris)"),
    template="plotly_white", height=380 * len(targets) + 120, width=1300,
)
scatter.write_html("find_weights_attribution.html")
print("\nSaved find_weights_attribution.html")
scatter.show()

by_country.update_layout(
    title=f"Top {TOP_K} neurons (by |mean attribution|): attribution per country (orange = supports Paris)",
    template="plotly_white", height=max(650, 18 * TOP_K + 200), width=1300,
)
by_country.write_html("find_weights_attribution_by_country.html")
print("Saved find_weights_attribution_by_country.html")
by_country.show()


# ---------------------------------------------------------------------------
# 3. Every ordered pair of countries: is it the same group of neurons?
# ---------------------------------------------------------------------------
ALL_LAYER, ALL_TOKEN = ATTR_TARGETS[0]
all_names = [CLEAN_COUNTRY] + countries
all_capitals = [CLEAN_CAPITAL] + [p["capital"] for p in pairs]
all_tokens = t.cat([clean_tokens] + [p["tokens"] for p in pairs])
all_answers = [good_id] + [p["bad_id"] for p in pairs]
assert len(set(all_answers)) == len(all_answers), "two capitals share a first token; pairs would be ambiguous"
n_all = len(all_names)
all_pos = token_pos[ALL_TOKEN]

pair_attr, pair_gaps = attribution_all_pairs(model, all_tokens, all_answers, ALL_LAYER, all_pos)
off_diag = ~t.eye(n_all, dtype=t.bool)
print(f"\nAll ordered pairs: {n_all} countries, {off_diag.sum().item()} pairs, layer {ALL_LAYER}, "
      f"token {pos_labels[all_pos]!r}.")
bad_gaps = (pair_gaps[off_diag] <= 0).sum().item()
print(f"Gap (LD clean - LD corrupted) range: {pair_gaps[off_diag].min():.2f} to {pair_gaps[off_diag].max():.2f}"
      + (f"; WARNING: {bad_gaps} pairs have gap <= 0" if bad_gaps else ""))

per_country = t.stack([pair_attr[i][off_diag[i]].mean(dim=0) for i in range(n_all)])  # [n_all, d_mlp]
# Group score: mean |attribution| over all pairs, i.e. how relevant the neuron is to telling
# a pair apart, whatever the direction of its effect.
group_score = pair_attr[off_diag].abs().mean(dim=0)                                    # [d_mlp]
top_country = [set(top_set(per_country[i], TOP_K)) for i in range(n_all)]
top_group = top_set(group_score, TOP_K)
top_france = top_set(per_country[0], TOP_K)

# Real single-neuron patches for the group's top neurons, over every pair (same normalisation).
real_group = t.zeros(n_all, n_all, TOP_K)
for i in range(n_all):
    for j in range(n_all):
        if i != j:
            real_group[i, j] = patch_single_neurons(
                model, all_tokens[i : i + 1], all_tokens[j : j + 1], all_answers[i], all_answers[j],
                ALL_LAYER, all_pos, top_group,
            ) / pair_gaps[i, j]
real_group_mean = real_group[off_diag].abs().mean(dim=0)  # mean |real effect|, like the group score

overlap_fr_group = len(set(top_france) & set(top_group))
print(f"\nTop {TOP_K} neurons: France alone vs the whole group of {off_diag.sum().item()} pairs "
      f"-> {overlap_fr_group}/{TOP_K} in common.")
print(f"  {'rank':>4s} {'group neuron':>13s} {'mean |attr|':>12s} {'mean |real|':>12s} "
      f"{'in # country top-20s':>21s} {'in France top-20':>17s}")
for r, n in enumerate(top_group):
    n_countries = sum(n in s_ for s_ in top_country)
    print(f"  {r + 1:4d} {n:13d} {group_score[n]:12.4f} {real_group_mean[r]:12.4f} "
          f"{n_countries:>14d}/{n_all:<6d} {'yes' if n in top_france else '':>17s}")
print(f"  France-only top-{TOP_K} neurons not in the group's: "
      + ", ".join(str(n) for n in top_france if n not in top_group))

print(f"\nOverlap of each country's top {TOP_K} with France's and with the group's:")
for i, name in enumerate(all_names):
    print(f"  {name:>12s}: France {len(top_country[i] & set(top_france)):2d}/{TOP_K}, "
          f"group {len(top_country[i] & set(top_group)):2d}/{TOP_K}")
ov = t.tensor([[len(a & b) for b in top_country] for a in top_country], dtype=t.float)
mean_pairwise = ov[off_diag].mean().item()
print(f"Mean overlap between two countries' top {TOP_K}: {mean_pairwise:.1f}/{TOP_K}")

# Overlap matrix, with the group's top set as an extra row/column.
labels = all_names + ["ALL PAIRS"]
sets = top_country + [set(top_group)]
ov_full = t.tensor([[len(a & b) for b in sets] for a in sets], dtype=t.float)
ov_fig = go.Figure(go.Heatmap(
    z=ov_full.numpy(), x=labels, y=labels, zmin=0, zmax=TOP_K, colorscale=[[0, "#fbfbfb"], [1, BLUE]],
    text=ov_full.int().numpy(), texttemplate="%{text}", textfont=dict(size=9),
    hovertemplate="%{y} ∩ %{x}: %{z:.0f} shared neurons<extra></extra>",
    colorbar=dict(title=f"shared of<br>top {TOP_K}"),
))
ov_fig.update_layout(
    title=(f"Overlap of top-{TOP_K} neurons (layer {ALL_LAYER}, “{pos_labels[all_pos].strip()}”) between countries "
           f"(each country = clean prompt, mean over its {n_all - 1} partners); mean pairwise overlap {mean_pairwise:.1f}"),
    yaxis=dict(autorange="reversed"), template="plotly_white", height=850, width=950,
)
ov_fig.write_html("find_weights_pairs_overlap.html")
print("\nSaved find_weights_pairs_overlap.html")
ov_fig.show()

# Group top neurons x clean country: does each country use the group's neurons?
z = per_country[:, top_group].T                       # [TOP_K, n_all]
zl = max(z.abs().max().item(), 1e-6)
use_fig = go.Figure(go.Heatmap(
    z=z.numpy(), x=all_names, y=[f"n{n}" + (" (FR)" if n in top_france else "") for n in top_group],
    zmin=-zl, zmax=zl, colorscale=DIVERGING,
    hovertemplate="Neuron %{y}, clean %{x}: mean attribution %{z:+.4f}<extra></extra>",
    colorbar=dict(title="share<br>of gap"),
))
use_fig.update_layout(
    title=(f"Group top-{TOP_K} neurons: mean attribution per clean country (over its partners; "
           f"orange = helps tell its capital apart). Neurons ranked by mean |attribution| over all pairs. (FR) = also in France's top {TOP_K}"),
    yaxis=dict(autorange="reversed"), template="plotly_white", height=max(600, 22 * TOP_K + 200), width=1300,
)
use_fig.write_html("find_weights_pairs_group_neurons.html")
print("Saved find_weights_pairs_group_neurons.html")
use_fig.show()


# ---------------------------------------------------------------------------
# Cumulative share of attribution captured by the top-k neurons
# ---------------------------------------------------------------------------
k_axis = list(range(1, TOP_CUM + 1))

# France: its own ranking (|mean attribution over its partners|), share of its total.
fr_abs = per_country[0].abs()
fr_rank = fr_abs.argsort(descending=True)[:TOP_CUM]
fr_cum = (fr_abs[fr_rank].cumsum(0) / fr_abs.sum() * 100)

# Group: ONE ranking (the group's top TOP_CUM by mean |attribution|), applied to every pair;
# for each pair, the share of its total |attribution| those neurons capture.
grp_rank = group_score.argsort(descending=True)[:TOP_CUM]
pair_abs = pair_attr[off_diag].abs()                                   # [n_pairs, d_mlp]
pair_cum = pair_abs[:, grp_rank].cumsum(1) / pair_abs.sum(1, keepdim=True) * 100  # [n_pairs, TOP_CUM]
grp_mean, grp_median = pair_cum.mean(0), pair_cum.median(0).values
grp_q25, grp_q75 = pair_cum.quantile(0.25, dim=0), pair_cum.quantile(0.75, dim=0)

print(f"\nShare of |attribution| captured by the top-k neurons (layer {ALL_LAYER}, {pos_labels[all_pos]!r}):")
print(f"  {'k':>5s} {'France':>8s} {'group mean':>11s} {'group median':>13s}")
for k in (10, 20, 50, 100, 200):
    if k <= TOP_CUM:
        print(f"  {k:5d} {fr_cum[k - 1]:7.1f}% {grp_mean[k - 1]:10.1f}% {grp_median[k - 1]:12.1f}%")

cum_fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.06, subplot_titles=[
    f"{CLEAN_COUNTRY} (its own top {TOP_CUM}, mean over its {n_all - 1} partners)",
    f"Group: top {TOP_CUM} of all pairs, share per pair ({off_diag.sum().item()} pairs)",
])
hover = "Top %{x} neurons: %{y:.1f}%<extra>%{fullData.name}</extra>"
cum_fig.add_trace(go.Scatter(x=k_axis, y=fr_cum.numpy(), mode="lines", name=CLEAN_COUNTRY,
                             line=dict(color=BLUE, width=2.5), hovertemplate=hover), row=1, col=1)
cum_fig.add_trace(go.Scatter(x=k_axis + k_axis[::-1], y=list(grp_q75.numpy()) + list(grp_q25.numpy()[::-1]),
                             fill="toself", fillcolor="rgba(244,114,48,0.18)", line=dict(width=0),
                             name="Pairs, 25–75% range", hoverinfo="skip"), row=1, col=2)
cum_fig.add_trace(go.Scatter(x=k_axis, y=grp_mean.numpy(), mode="lines", name="Group, mean over pairs",
                             line=dict(color=ORANGE, width=2.5), hovertemplate=hover), row=1, col=2)
cum_fig.add_trace(go.Scatter(x=k_axis, y=grp_median.numpy(), mode="lines", name="Group, median over pairs",
                             line=dict(color=ORANGE, width=2, dash="dash"), hovertemplate=hover), row=1, col=2)
for c in (1, 2):
    cum_fig.update_xaxes(title_text="Number of top neurons", row=1, col=c)
cum_fig.update_yaxes(title_text="% of total |attribution| captured", range=[0, 100], row=1, col=1)
cum_fig.update_layout(
    title=(f"How concentrated is the attribution? Cumulative share of |attribution| in the top-k neurons "
           f"(layer {ALL_LAYER}, “{pos_labels[all_pos].strip()}”, {model.cfg.d_mlp} neurons in total)"),
    template="plotly_white", height=520, width=1300, hovermode="x unified",
    legend=dict(orientation="h", y=-0.18),
)
cum_fig.write_html("find_weights_cumulative.html")
print("Saved find_weights_cumulative.html")
cum_fig.show()
