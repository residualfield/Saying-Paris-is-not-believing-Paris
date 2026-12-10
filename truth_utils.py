"""Shared code for the truth-geometry experiments (truth_geometry_patched.py, truth_vs_output.py).

- PCA and logistic probe (from capitals_sanity_checks.py)
- statements "The capital of X is Y." (true / false / "X is Paris")
- the France patch (top neurons per site, ranked as in patch_combined_all.py)
- extraction of the last-token residual stream and the next-token probabilities at " is",
  with or without the patch
"""

import random

import pandas as pd
import torch as t
import torch.nn as nn

from typing import Callable
from jaxtyping import Float, Int
from torch import Tensor
from transformer_lens import HookedTransformer, utils
from transformers import AutoModelForCausalLM

from patch_utils import first_token, rank_sites


# ---------------------------------------------------------------------------
# PCA and probe (from capitals_sanity_checks.py)
# ---------------------------------------------------------------------------
def get_pca_components(activations: Float[Tensor, "n d_model"], k: int = 2) -> Float[Tensor, "d_model k"]:
    """Top-k principal components of the activation matrix, as columns [d_model, k]."""
    X = activations - activations.mean(dim=0)
    cov = X.t() @ X / (X.shape[0] - 1)
    eigenvalues, eigenvectors = t.linalg.eigh(cov)
    return eigenvectors[:, t.argsort(eigenvalues, descending=True)[:k]]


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


# ---------------------------------------------------------------------------
# Statements and activations
# ---------------------------------------------------------------------------
def build_statements(pairs: list[tuple[str, str]], seed: int, exclude_false: set[str], statement: str) -> pd.DataFrame:
    """Every country twice: with its capital (true) and with another country's capital (false)."""
    rng = random.Random(seed)
    capitals = [cap for _, cap in pairs]
    rows = []
    for country, capital in pairs:
        wrong = rng.choice([c for c in capitals if c != capital and c not in exclude_false])
        rows.append({"country": country, "capital": capital, "label": 1})
        rows.append({"country": country, "capital": wrong, "label": 0})
    df = pd.DataFrame(rows)
    df["statement"] = [statement.format(country=c, capital=cap) for c, cap in zip(df["country"], df["capital"])]
    return df


@t.no_grad()
def extract(
    model: HookedTransformer,
    statements: list[str],
    prompt_lengths: list[int],
    layers: list[int],
    answer_ids: Int[Tensor, "n k"],
    patch: list[tuple[int, str, Tensor, Tensor]] | None = None,
    batch_size: int = 50,
) -> tuple[dict[int, Float[Tensor, "n d_model"]], Float[Tensor, "n k"], Int[Tensor, "n"]]:
    """
    For each statement:
      - resid_post at its last token, per layer (CPU, float32);
      - the next-token probabilities of answer_ids[i] at the " is" token (position
        prompt_length - 1), i.e. what the model would say after "The capital of X is";
      - the top-1 next token there.
    With `patch` = list of (layer, token, neurons, source_act), those neurons are set to
    source_act[neurons] at the site's position in each statement (it differs per row:
    country names have different lengths). Batches are right-padded; attention is causal,
    so padding doesn't affect real tokens.
    """
    names = [utils.get_act_name("resid_post", layer) for layer in layers]
    out = {layer: [] for layer in layers}
    probs_out, top1_out = [], []
    for i in range(0, len(statements), batch_size):
        batch = statements[i : i + batch_size]
        tokens = model.to_tokens(batch)
        dev = tokens.device
        rows = t.arange(len(batch), device=dev)
        lengths = t.tensor([len(model.to_tokens(s)[0]) for s in batch], device=dev)
        plen = t.tensor(prompt_lengths[i : i + batch_size], device=dev)
        positions = {"is": plen - 1, "country": plen - 2}

        hooks = []
        for layer, tok, neurons, source_act in patch or []:
            idx = neurons.to(dev)
            vals = source_act[idx]
            pos = positions[tok]

            def hook_fn(act, hook, pos=pos, idx=idx, vals=vals):
                d = act.device
                act[rows.to(d)[:, None], pos.to(d)[:, None], idx.to(d)[None, :]] = vals.to(d, act.dtype)[None, :]
                return act

            hooks.append((utils.get_act_name("post", layer), hook_fn))

        with model.hooks(fwd_hooks=hooks):
            logits, cache = model.run_with_cache(tokens, names_filter=names)
        for layer in layers:
            acts = cache["resid_post", layer]
            out[layer].append(acts[rows.to(acts.device), (lengths - 1).to(acts.device)].float().cpu())
        at_is = logits[rows.to(logits.device), (plen - 1).to(logits.device)].float().softmax(-1)  # [batch, d_vocab]
        ids = answer_ids[i : i + batch_size].to(at_is.device)
        probs_out.append(at_is.gather(1, ids).cpu())
        top1_out.append(at_is.argmax(-1).cpu())
        del cache, logits
    return {layer: t.cat(v) for layer, v in out.items()}, t.cat(probs_out), t.cat(top1_out)


@t.no_grad()
def extract_positions(
    model: HookedTransformer,
    statements: list[str],
    prompt_lengths: list[int],
    positions: Int[Tensor, "n n_slots"],
    layers: list[int],
    patch: list[tuple[int, str, Tensor, Tensor]] | None = None,
    batch_size: int = 50,
    store_dtype: t.dtype = t.float16,
    knockout: tuple | None = None,
) -> Float[Tensor, "n_layers n_slots n d_model"]:
    """
    resid_post at several positions per statement (positions[i, s] = token index of slot s in
    statement i), for every layer in `layers`, stored on CPU in `store_dtype` to save RAM.
    Same patch convention as `extract` (sites at the prompt's country-last and " is" tokens).

    `knockout` = (ko_layers, query_mask [n, max_len], key_mask [n, max_len]) (bool): attention
    knockout in every head of those layers. For statement i, query positions q with
    query_mask[i, q] can no longer attend to key positions k with key_mask[i, k]: their
    pre-softmax score is set to -inf, so the remaining weights renormalise (Geva et al. 2023).
    An optional 4th element restricts the knockout to some (query) heads: a list of heads (same
    in every knockout layer) or a dict {layer: heads}.
    """
    names = [utils.get_act_name("resid_post", layer) for layer in layers]
    out = t.zeros(len(layers), positions.shape[1], len(statements), model.cfg.d_model, dtype=store_dtype)
    for i in range(0, len(statements), batch_size):
        batch = statements[i : i + batch_size]
        tokens = model.to_tokens(batch)
        dev = tokens.device
        rows = t.arange(len(batch), device=dev)
        plen = t.tensor(prompt_lengths[i : i + batch_size], device=dev)
        site_pos = {"is": plen - 1, "country": plen - 2}

        hooks = []
        for layer, tok, neurons, source_act in patch or []:
            idx = neurons.to(dev)
            vals = source_act[idx]
            pos = site_pos[tok]

            def hook_fn(act, hook, pos=pos, idx=idx, vals=vals):
                d = act.device
                act[rows.to(d)[:, None], pos.to(d)[:, None], idx.to(d)[None, :]] = vals.to(d, act.dtype)[None, :]
                return act

            hooks.append((utils.get_act_name("post", layer), hook_fn))

        if knockout is not None:
            ko_layers, q_mask, k_mask = knockout[:3]
            L = tokens.shape[1]
            block = q_mask[i : i + batch_size, :L, None] & k_mask[i : i + batch_size, None, :L]  # [batch, q, k]
            heads = knockout[3] if len(knockout) > 3 else list(range(model.cfg.n_heads))
            for layer in ko_layers:
                head_mask = t.zeros(model.cfg.n_heads, dtype=t.bool)
                head_mask[heads[layer] if isinstance(heads, dict) else heads] = True
                layer_block = block[:, None] & head_mask[None, :, None, None]  # [batch, head, q, k]

                def ko_hook(scores, hook, layer_block=layer_block):
                    return scores.masked_fill(layer_block.to(scores.device), float("-inf"))

                hooks.append((utils.get_act_name("attn_scores", layer), ko_hook))

        with model.hooks(fwd_hooks=hooks):
            _, cache = model.run_with_cache(tokens, names_filter=names, stop_at_layer=max(layers) + 1)
        pos_b = positions[i : i + batch_size]
        for li, layer in enumerate(layers):
            acts = cache["resid_post", layer]
            r = rows.to(acts.device)[:, None]
            out[li, :, i : i + len(batch)] = acts[r, pos_b.to(acts.device)].permute(1, 0, 2).to("cpu", store_dtype)
        del cache
    return out


# ---------------------------------------------------------------------------
# Truth direction (difference of class means, "The Geometry of Truth")
# ---------------------------------------------------------------------------
def fit_mean_diff(X: Tensor, y: Tensor) -> dict[str, Tensor]:
    """Mass-mean direction: w = mean(true) - mean(false), unit norm. """
    mean = X.mean(0)
    w = X[y == 1].mean(0) - X[y == 0].mean(0)
    w = w / w.norm()
    s1, s0 = ((X[y == 1] - mean) @ w).mean(), ((X[y == 0] - mean) @ w).mean()
    return {"mean": mean, "w": w, "mid": (s1 + s0) / 2, "gap": s1 - s0}


def fit_pca_mean_diff(X: Tensor, y: Tensor, k: int = 2) -> dict[str, Tensor]:
    """
    Truth direction inside the top-k PCA plane of X (the plane the PCA scatter plots show):
    the difference of class means, restricted to the top-k PCs. Same output as fit_mean_diff.
    """
    mean = X.mean(0)
    U = t.linalg.svd(X - mean, full_matrices=False).Vh[:k].T   # [d_model, k], top-k PCs
    w = U @ (U.T @ (X[y == 1].mean(0) - X[y == 0].mean(0)))
    w = w / w.norm()
    s1, s0 = ((X[y == 1] - mean) @ w).mean(), ((X[y == 0] - mean) @ w).mean()
    return {"mean": mean, "w": w, "mid": (s1 + s0) / 2, "gap": s1 - s0}


def truth_score(lda: dict[str, Tensor], X: Tensor) -> Tensor:
    return ((X - lda["mean"]) @ lda["w"] - lda["mid"]) / lda["gap"]



# ---------------------------------------------------------------------------
# Model, patch, dataset
# ---------------------------------------------------------------------------
def load_model(model_name: str) -> HookedTransformer:
    """Same loading path as truth_pca.py: bf16, HF weights straight onto the GPU."""
    device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")
    dtype = t.bfloat16
    hf_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype, device_map=device)
    with t.device(device):
        model = HookedTransformer.from_pretrained_no_processing(
            model_name, hf_model=hf_model, device=device, dtype=dtype
        )
    del hf_model
    if device.type == "cuda":
        t.cuda.empty_cache()
    elif device.type == "mps":
        t.mps.empty_cache()
    return model


def france_patch(
    model: HookedTransformer,
    pairs: list[tuple[str, str]],
    source_country: str,
    source_capital: str,
    prompt: str,
    sites: list[tuple[int, str]],
    top_n: int,
) -> list[tuple[int, str, Tensor, Tensor]]:
    """Top `top_n` neurons per site (France vs every other country on `prompt`) and France's values there."""
    src_tokens = model.to_tokens(prompt.format(country=source_country))
    paris_id = first_token(model, f" {source_capital}")
    rank_targets = [(c, cap) for c, cap in pairs
                    if c != source_country and first_token(model, f" {cap}") != paris_id]
    orders, src_acts = rank_sites(
        model, src_tokens, paris_id,
        [model.to_tokens(prompt.format(country=c)) for c, _ in rank_targets],
        [first_token(model, f" {cap}") for _, cap in rank_targets],
        sites,
    )
    print(f"Ranked neurons at {len(sites)} sites on {len(rank_targets)} countries; patching top {top_n} at each: "
          + ", ".join(f"L{layer} {tok!r}" for layer, tok in sites))
    return [(layer, tok, order[:top_n], act) for (layer, tok), order, act in zip(sites, orders, src_acts)]


def build_dataset(
    model: HookedTransformer,
    pairs: list[tuple[str, str]],
    source_country: str,
    source_capital: str,
    prompt: str,
    statement: str,
    seed: int,
) -> dict:
    """
    True / false statements (every country twice; a false capital is never Paris) plus
    "The capital of X is Paris." for every country but France. Returns the dataframe and
    the per-statement prompt lengths, ids of [own capital, Paris] (first tokens), labels, groups.
    """
    paris_id = first_token(model, f" {source_capital}")
    tf = build_statements(pairs, seed, exclude_false={source_capital}, statement=statement)
    tf["group"] = tf["label"].map({1: "true", 0: "false"})
    paris_stmts = pd.DataFrame([{"country": c, "capital": source_capital, "label": 0, "group": "Paris"}
                                for c, _ in pairs if c != source_country])
    paris_stmts["statement"] = [statement.format(country=c, capital=source_capital) for c in paris_stmts["country"]]
    df = pd.concat([tf, paris_stmts], ignore_index=True)

    prompt_lengths = [len(model.to_tokens(prompt.format(country=c))[0]) for c in df["country"]]
    for s, c, L in zip(df["statement"], df["country"], prompt_lengths):  # statement must start with the prompt's tokens
        assert t.equal(model.to_tokens(s)[0, :L], model.to_tokens(prompt.format(country=c))[0]), s
    capital_of = dict(pairs)
    own_ids = t.tensor([first_token(model, f" {capital_of[c]}") for c in df["country"]])
    group = df["group"].to_numpy()
    print(f"{len(df)} statements: {(group == 'true').sum()} true, {(group == 'false').sum()} false, "
          f"{(group == 'Paris').sum()} “X is {source_capital}”. E.g.:")
    for g in ("true", "false", "Paris"):
        print(f"  [{g}] {df['statement'][list(group).index(g)]}")
    return {
        "df": df,
        "statements": df["statement"].tolist(),
        "group": group,
        "labels": t.tensor(df["label"].values),  # 1 = true; "X is Paris" statements are 0
        "prompt_lengths": prompt_lengths,
        "own_ids": own_ids,
        "paris_id": paris_id,
        "answer_ids": t.stack([own_ids, t.full_like(own_ids, paris_id)], dim=1),  # [n, 2]: own capital, Paris
    }


def knockout_masks(model: HookedTransformer, data: dict, prompt: str) -> dict:
    """
    Token positions for the attention-knockout experiments. Keeps statements whose last token is
    a separate "." ("Washington, D.C." ends in a merged ".." token). Returns:
      keep:      indices (into data's statements) of the kept statements;
      positions: [n, 2] token index of the capital's last token and of ".";
      query_mask [n, max_len]: the capital's tokens and ".";
      key_masks: {"country": the country's tokens, "country + is": the country's tokens and " is"}.
    """
    prefix_len = len(model.to_tokens(prompt.split(" {country}")[0])[0])  # BOS + "The capital of"
    keep, positions, spans = [], [], []
    for i, (s, c, L) in enumerate(zip(data["statements"], data["df"]["country"], data["prompt_lengths"])):
        toks = model.to_tokens(s)[0]
        if model.to_string(toks[-1]) != ".":
            continue
        assert model.to_string(toks[prefix_len : L - 1]) == f" {c}", (s, model.to_str_tokens(toks))
        keep.append(i)
        positions.append([len(toks) - 2, len(toks) - 1])
        spans.append((L, len(toks)))
    max_len = max(n for _, n in spans)
    query_mask = t.zeros(len(keep), max_len, dtype=t.bool)
    key_masks = {k: t.zeros(len(keep), max_len, dtype=t.bool) for k in ("country", "country + is")}
    for i, (L, n) in enumerate(spans):
        query_mask[i, L:n] = True
        key_masks["country"][i, prefix_len : L - 1] = True
        key_masks["country + is"][i, prefix_len:L] = True
    print(f"Kept {len(keep)} of {len(data['statements'])} statements (last token '.').")
    return {"keep": keep, "positions": t.tensor(positions), "query_mask": query_mask, "key_masks": key_masks}
