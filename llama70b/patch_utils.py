"""Shared helpers for patching France's top MLP neurons into other countries' runs.

Same functions as in patch_combined_all.py (that file runs at import time, so it can't be
imported). Prompts are "The capital of {country} is": the " is" site is the prompt's last
token and the "country" site is the country's last token, just before " is".
"""

import torch as t

from jaxtyping import Float, Int
from torch import Tensor
from transformer_lens import HookedTransformer, utils


def first_token(model: HookedTransformer, text: str) -> int:
    """Id of the first token of `text` (no BOS)."""
    return model.to_tokens(text, prepend_bos=False)[0, 0].item()


def site_position(tok: str, prompt_length: int) -> int:
    """Position of a site in a prompt of `prompt_length` tokens ending with " is"."""
    return {"is": prompt_length - 1, "country": prompt_length - 2}[tok]


@t.no_grad()
def logits_and_site_acts(
    model: HookedTransformer, tokens: Int[Tensor, "n pos"], sites: list[tuple[int, str]]
) -> tuple[Float[Tensor, "n d_vocab"], list[Tensor]]:
    """Last-token logits (float32) and, per site, the neuron activations at that (layer, token),
    all moved to the tokens' device (with the model split over GPUs they come from several)."""
    names = sorted({utils.get_act_name("post", layer) for layer, _ in sites})
    logits, cache = model.run_with_cache(tokens, names_filter=names)
    L = tokens.shape[1]
    acts = [cache[utils.get_act_name("post", layer)][:, site_position(tok, L)].to(tokens.device) for layer, tok in sites]
    return logits[:, -1].float().to(tokens.device), acts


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
    where a_j is target j's activation at its own site position. Returns the mean over targets.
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


def rank_sites(
    model: HookedTransformer,
    source_tokens: Int[Tensor, "1 pos"],
    source_id: int,
    target_tokens: list[Int[Tensor, "1 pos"]],
    target_ids: list[int],
    sites: list[tuple[int, str]],
) -> tuple[list[Tensor], list[Tensor]]:
    """
    For each site: neurons ordered by |attribution| (France vs every target, as in
    patch_combined_all.py) and the source run's activations there. Targets of different
    lengths are run in separate batches.
    """
    device = source_tokens.device
    n, d_mlp = len(target_tokens), model.cfg.d_mlp
    own = t.tensor(target_ids, device=device)
    tgt_logits = t.zeros(n, model.cfg.d_vocab, device=device)
    tgt_acts = [t.zeros(n, d_mlp, device=device, dtype=model.cfg.dtype) for _ in sites]
    for L in sorted({x.shape[1] for x in target_tokens}):
        idx = t.tensor([i for i, x in enumerate(target_tokens) if x.shape[1] == L], device=device)
        g_logits, g_acts = logits_and_site_acts(model, t.cat([target_tokens[i] for i in idx.tolist()]), sites)
        tgt_logits[idx] = g_logits
        for s, a in enumerate(g_acts):
            tgt_acts[s][idx] = a

    src_logits, src_acts = logits_and_site_acts(model, source_tokens, sites)
    rows = t.arange(n, device=device)
    ld_src = src_logits[0, source_id] - src_logits[0, own]
    ld_tgt = tgt_logits[:, source_id] - tgt_logits[rows, own]
    gaps = ld_src - ld_tgt

    orders = []
    for s, (layer, tok) in enumerate(sites):
        rank = source_neuron_ranking(model, source_tokens, source_id, own, tgt_acts[s], gaps, layer, tok)
        orders.append(rank.abs().argsort(descending=True))
    return orders, [a[0] for a in src_acts]
