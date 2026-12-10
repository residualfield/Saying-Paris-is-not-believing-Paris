"""Sanity check: is "The capital of <country> is <capital>." linearly true/false-separable?

Builds a balanced true/false dataset from capitals.csv (made by fetch_capitals.py) and
runs the same analysis as truth_pca.py: a layer sweep with a logistic probe on the top
PCs (PCA fitted on the training split), then PC1/PC2 scatter plots for chosen layers.

Each country appears exactly once: half the countries get their real capital, the
other half get the capital of a different, randomly chosen country. That way the
train/test split cannot leak a country between a true and a false statement.

Helpers and the model-loading code are copied from truth_pca.py: that file runs its
whole pipeline at import time, so it cannot be imported without loading the model.
"""

import random

import pandas as pd
import torch.nn as nn
import plotly.graph_objects as go
import torch as t
from typing import Callable

from jaxtyping import Float, Int
from plotly.subplots import make_subplots
from torch import Tensor
from transformer_lens import HookedTransformer, utils
from transformers import AutoModelForCausalLM


def extract_activations(
    statements: list[str],
    model: HookedTransformer,
    layers: list[int],
    batch_size: int = 25,
) -> dict[int, Float[Tensor, "n_statements d_model"]]:
    """Last-token resid_post activations for each layer (CPU, float32), shape [n_statements, d_model]."""
    all_acts = {layer: [] for layer in layers}
    layer_names = [utils.get_act_name("resid_post", layer) for layer in layers]

    for i in range(0, len(statements), batch_size):
        batch = statements[i : i + batch_size]
        tokens = model.to_tokens(batch)  # right-padded, [batch, seq]
        # Real length of each statement, to find its last token. (Counting non-pad tokens
        # would be wrong: for Qwen, TransformerLens' BOS token is the same as the pad token.)
        lengths = t.tensor([len(model.to_tokens(s)[0]) for s in batch], device=tokens.device)

        with t.no_grad():
            _, cache = model.run_with_cache(
                tokens,
                names_filter=layer_names,
                stop_at_layer=max(layers) + 1,
            )

        batch_indices = t.arange(len(batch), device=tokens.device)
        for layer in layers:
            acts = cache["resid_post", layer][batch_indices, lengths - 1]  # [batch, d_model]
            all_acts[layer].append(acts.float().cpu())

    return {layer: t.cat(acts_list, dim=0) for layer, acts_list in all_acts.items()}


def get_pca_components(
    activations: Float[Tensor, "n d_model"],
    k: int = 2,
) -> Float[Tensor, "d_model k"]:
    """Top-k principal components of the activation matrix, as columns [d_model, k]."""
    X = activations - activations.mean(dim=0)
    cov = X.t() @ X / (X.shape[0] - 1)
    eigenvalues, eigenvectors = t.linalg.eigh(cov)
    sorted_indices = t.argsort(eigenvalues, descending=True)
    return eigenvectors[:, sorted_indices[:k]]


def stratified_split(
    labels: Int[Tensor, "n"], train_frac: float = 0.7, seed: int = 0
) -> tuple[Int[Tensor, "n_train"], Int[Tensor, "n_test"]]:
    """Random train/test split keeping the true/false ratio the same in both."""
    gen = t.Generator().manual_seed(seed)
    train_idx, test_idx = [], []
    for cls in labels.unique():
        idx = t.nonzero(labels == cls).squeeze(1)
        idx = idx[t.randperm(len(idx), generator=gen)]
        n_train = round(train_frac * len(idx))
        train_idx.append(idx[:n_train])
        test_idx.append(idx[n_train:])
    return t.cat(train_idx), t.cat(test_idx)


def fit_logistic_probe(
    X: Float[Tensor, "n k"], y: Int[Tensor, "n"], l2: float = 1e-3, steps: int = 100
) -> Callable[[Float[Tensor, "m k"]], Int[Tensor, "m"]]:
    """Logistic regression (small L2), features standardised with training stats. Returns a predict fn."""
    mu, sigma = X.mean(dim=0), X.std(dim=0) + 1e-8
    Xs = (X - mu) / sigma
    w = t.zeros(X.shape[1], requires_grad=True)
    b = t.zeros(1, requires_grad=True)
    opt = t.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(Xs @ w + b, y.float()) + l2 * (w**2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    w, b = w.detach(), b.detach()
    return lambda Z: (((Z - mu) / sigma) @ w + b > 0).long()


def sweep_layers(
    activations: dict[int, Float[Tensor, "n d_model"]],
    labels: Int[Tensor, "n"],
    train_idx: Int[Tensor, "n_train"],
    test_idx: Int[Tensor, "n_test"],
    k: int = 2,
) -> pd.DataFrame:
    """Per layer: PCA on train only, logistic probe on top-k PCs, train/test accuracy and % variance."""
    rows = []
    for layer, acts in activations.items():
        X_train, X_test = acts[train_idx], acts[test_idx]
        y_train, y_test = labels[train_idx], labels[test_idx]

        mean = X_train.mean(dim=0)  # test data is centred with the *training* mean (no leakage)
        pcs = get_pca_components(X_train, k=k)
        P_train, P_test = (X_train - mean) @ pcs, (X_test - mean) @ pcs

        predict = fit_logistic_probe(P_train, y_train)
        total_var = (X_train - mean).var(dim=0).sum()
        pct_var = (P_train.var(dim=0) / total_var * 100).tolist()

        rows.append({
            "layer": layer,
            "train_acc": (predict(P_train) == y_train).float().mean().item(),
            "test_acc": (predict(P_test) == y_test).float().mean().item(),
            **{f"pc{j + 1}_var_pct": v for j, v in enumerate(pct_var)},
        })
    return pd.DataFrame(rows)


def build_capital_statements(
    capitals: pd.DataFrame, seed: int = 0
) -> tuple[list[str], list[int], list[str]]:
    """
    One statement per country, half true and half false (balanced to within one).
    A false statement pairs the country with another country's capital, never its own.
    """
    rng = random.Random(seed)
    rows = capitals[["country", "capital"]].drop_duplicates("country").values.tolist()
    rng.shuffle(rows)
    all_capitals = [cap for _, cap in rows]

    statements, labels, countries = [], [], []
    for i, (country, capital) in enumerate(rows):
        is_true = i % 2 == 0
        if not is_true:
            capital = rng.choice([c for c in all_capitals if c != capital])
        statements.append(f"The capital of {country} is {capital}.")
        labels.append(int(is_true))
        countries.append(country)
    return statements, labels, countries


def check_model_knows_capitals(
    model: HookedTransformer, capitals: pd.DataFrame, batch_size: int = 25
) -> pd.DataFrame:
    """
    Does the model complete "The capital of {country} is" with the right capital?
    Correct = the model's top-1 next token is the first token of " {capital}"
    (multi-token capitals are judged on their first token only).
    """
    countries = capitals["country"].tolist()
    capital_names = capitals["capital"].tolist()
    prompts = [f"The capital of {c} is" for c in countries]
    answer_ids = [model.to_tokens(f" {cap}", prepend_bos=False)[0, 0].item() for cap in capital_names]

    preds = []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        tokens = model.to_tokens(batch)  # right-padded
        lengths = t.tensor([len(model.to_tokens(p)[0]) for p in batch], device=tokens.device)
        with t.no_grad():
            logits = model(tokens)  # [batch, seq, d_vocab]
        last = logits[t.arange(len(batch), device=tokens.device), lengths - 1]
        preds.extend(last.argmax(dim=-1).tolist())
        del logits

    return pd.DataFrame({
        "country": countries,
        "capital": capital_names,
        "expected_token": [model.to_string(a) for a in answer_ids],
        "predicted_token": [model.to_string(p) for p in preds],
        "correct": [p == a for p, a in zip(preds, answer_ids)],
    })


MODEL_NAME = "Qwen/Qwen2.5-3B"
LAYERS = [5, 10, 16, 19, 30, 33]  # layers to plot as PC1/PC2 scatters
BATCH = 50
TRAIN_FRAC = 0.7       # fraction of statements used to fit PCA + probe; the rest is held out
K_PROBE = 2            # number of top PCs the probe sees (and whose variance is plotted)
DATA = "capitals.csv"  # made by fetch_capitals.py
SEED = 0

capitals_df = pd.read_csv(DATA)
parsed_statements, labels, statement_countries = build_capital_statements(capitals_df, seed=SEED)
print(f"{len(parsed_statements)} statements ({sum(labels)} true, {len(labels) - sum(labels)} false), e.g.:")
for s, l in list(zip(parsed_statements, labels))[:4]:
    print(f"  [{'T' if l else 'F'}] {s}")

device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")

DTYPE = t.bfloat16  # half the memory of the float32 default; 3B params = ~6 GB instead of ~12 GB

# Same loading path as truth_pca.py: HF weights straight onto the GPU, so TransformerLens
# converts them there instead of keeping a full extra CPU copy (the default path filled the RAM).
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
# Does the model actually know the capitals? (top-1 next token after "... is")
# ---------------------------------------------------------------------------
knowledge = check_model_knows_capitals(model, capitals_df, batch_size=BATCH)
n_right = int(knowledge["correct"].sum())
print(f"\nModel knowledge: top-1 next token is the capital's first token for "
      f"{n_right} / {len(knowledge)} countries ({n_right / len(knowledge):.1%}).")
misses = knowledge[~knowledge["correct"]]
if len(misses):
    print("Misses (country: expected -> predicted):")
    for _, r in misses.iterrows():
        print(f"  {r['country']}: {r['expected_token']!r} ({r['capital']}) -> {r['predicted_token']!r}")
KNOWLEDGE_CSV = "capitals_model_knowledge.csv"
knowledge.to_csv(KNOWLEDGE_CSV, index=False)
print(f"Saved per-country results to {KNOWLEDGE_CSV}\n")
knows = dict(zip(knowledge["country"], knowledge["correct"]))


# ---------------------------------------------------------------------------
# Layer sweep: which layer's top PCs separate true from false best?
# ---------------------------------------------------------------------------
ALL_LAYERS = list(range(model.cfg.n_layers))
activations = extract_activations(parsed_statements, model, ALL_LAYERS, batch_size=BATCH)

labels_t = t.tensor(labels, dtype=t.long)
train_idx, test_idx = stratified_split(labels_t, train_frac=TRAIN_FRAC, seed=SEED)
results = sweep_layers(activations, labels_t, train_idx, test_idx, k=K_PROBE)

print(f"\nLayer sweep ({len(train_idx)} train / {len(test_idx)} test, probe on top {K_PROBE} PCs):")
print(results.round(3).to_string(index=False))
best = results.loc[results["test_acc"].idxmax()]
print(f"\nBest layer by test accuracy: {int(best['layer'])} "
      f"(test {best['test_acc']:.1%}, train {best['train_acc']:.1%})\n")

BLUE, ORANGE = "#257de0", "#f47230"  # colourblind-safe pair (same as truth_pca.py)
sweep_fig = make_subplots(
    rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
    subplot_titles=[
        f"Probe accuracy on the top {K_PROBE} PCs (PCA fitted on the training split)",
        "% of training variance explained by each principal component",
    ],
)
line_style = dict(mode="lines+markers", marker=dict(size=8), hovertemplate="Layer %{x}: %{y:.1f}%<extra>%{fullData.name}</extra>")
sweep_fig.add_trace(go.Scatter(x=results["layer"], y=results["train_acc"] * 100, name="Train accuracy",
                               line=dict(color=BLUE, width=2), **line_style), row=1, col=1)
sweep_fig.add_trace(go.Scatter(x=results["layer"], y=results["test_acc"] * 100, name="Test accuracy",
                               line=dict(color=ORANGE, width=2, dash="dash"), **line_style), row=1, col=1)
sweep_fig.add_hline(y=50, line=dict(color="gray", width=1, dash="dot"), annotation_text="chance (50%)",
                    annotation_position="bottom right", row=1, col=1)
for j in range(K_PROBE):
    sweep_fig.add_trace(go.Scatter(x=results["layer"], y=results[f"pc{j + 1}_var_pct"], name=f"PC{j + 1} variance",
                                   line=dict(color=[BLUE, ORANGE][j % 2], width=2, dash=["solid", "dash"][j % 2]),
                                   **line_style), row=2, col=1)
sweep_fig.update_yaxes(title_text="Accuracy (%)", range=[0, 102], row=1, col=1)
sweep_fig.update_yaxes(title_text="Variance explained (%)", rangemode="tozero", row=2, col=1)
sweep_fig.update_xaxes(title_text="Layer", dtick=2, row=2, col=1)
sweep_fig.update_layout(title="Capitals PCA: layer sweep", height=700, width=1000, hovermode="x unified",
                        template="plotly_white")
SWEEP_HTML = "capitals_pca_sweep.html"
sweep_fig.write_html(SWEEP_HTML)
print(f"Saved layer sweep to {SWEEP_HTML}")
sweep_fig.show()


# ---------------------------------------------------------------------------
# Scatter plots of the top-2 PCs for a few chosen layers (PCA fitted on all statements)
# ---------------------------------------------------------------------------
fig = make_subplots(rows=1, cols=len(LAYERS), subplot_titles=[f"Layer {layer}" for layer in LAYERS])
label_text = ["True" if l == 1 else "False" for l in labels]
knows_text = ["yes" if knows[c] else "no" for c in statement_countries]
colors = ["blue" if l == 1 else "red" for l in labels]

for i, layer in enumerate(LAYERS):
    acts = activations[layer]
    pcs = get_pca_components(acts, k=2)
    X_centered = acts - acts.mean(dim=0)
    projected = (X_centered @ pcs).numpy()

    total_var = X_centered.var(dim=0).sum().item()
    pct_explained = (t.tensor(projected).var(dim=0) / total_var * 100).tolist()

    fig.add_trace(
        go.Scatter(
            x=projected[:, 0],
            y=projected[:, 1],
            mode="markers",
            marker=dict(color=colors, size=5, opacity=0.6),
            name=f"Layer {layer}",
            showlegend=False,
            customdata=list(zip(parsed_statements, label_text, knows_text)),
            hovertemplate=(
                "<b>%{customdata[1]}</b><br>"
                "%{customdata[0]}<br>"
                "Model knows this capital: %{customdata[2]}<br>"
                "PC1: %{x:.2f}<br>"
                "PC2: %{y:.2f}"
                "<extra></extra>"
            ),
        ),
        row=1,
        col=i + 1,
    )
    fig.update_xaxes(title_text=f"PC1 ({pct_explained[0]:.1f}%)", row=1, col=i + 1)
    fig.update_yaxes(title_text=f"PC2 ({pct_explained[1]:.1f}%)", row=1, col=i + 1)

fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(color="blue", size=8), name="True"))
fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(color="red", size=8), name="False"))

fig.update_layout(title="PCA of Capital-Statement Truth Representations (Last Token)", height=400, width=1200)
OUT_HTML = "capitals_pca.html"
fig.write_html(OUT_HTML)
print(f"Saved plot to {OUT_HTML}")
fig.show()
