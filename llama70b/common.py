"""Shared settings for the Llama 3.3 70B remake: model, prompt template, layer config, model loading.

- MODEL_NAME: env MODEL_NAME, default meta-llama/Llama-3.3-70B-Instruct (TransformerLens official name).
  HF_SOURCE: env HF_SOURCE, the HF repo the weights and tokenizer are read from (default MODEL_NAME).
  Local smoke tests use MODEL_NAME=meta-llama/Llama-3.2-1B HF_SOURCE=unsloth/Llama-3.2-1B (same
  architecture and tokenizer, not gated).
- PROMPT_PREFIX: one-shot prefix in front of every "The capital of X is" prompt and statement.
  Llama 3.3 Instruct often continues the bare template with " a" (a description) instead of the
  capital, notably for France (P(Paris) = 0.07); with this prefix P(Paris) = 0.99 and 161/163
  countries are right (results/stage0/template_test.json). Italy is dropped from the dataset.
- Layer numbers: llama_config.json (in the working directory, else next to this file) holds every
  model-specific layer / site choice, written between stages (see DECISIONS.md). Missing keys fall
  back to the Qwen2.5-3B value scaled by depth: layer(q) = round(q * n_layers / 36).
- Scripts are run with the output directory as working directory, so every relative path they
  read or write is there. fig.show() is a no-op unless SHOW=1 (the pods have no browser).
"""

import json
import os
import time

import plotly.basedatatypes
import torch as t

from pathlib import Path
from transformer_lens import HookedTransformer
from transformer_lens.utilities import devices
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = os.environ.get("MODEL_NAME", "meta-llama/Llama-3.3-70B-Instruct")
HF_SOURCE = os.environ.get("HF_SOURCE", MODEL_NAME)
SMOKE = os.environ.get("SMOKE") == "1"

PROMPT_PREFIX = "The capital of Italy is Rome. "
PREFIX_COUNTRY = "Italy"  # left out of the dataset (it is in every prompt)
PROMPT = PROMPT_PREFIX + "The capital of {country} is"
STATEMENT = PROMPT_PREFIX + "The capital of {country} is {capital}."

N_LAYERS = AutoConfig.from_pretrained(HF_SOURCE).num_hidden_layers
QWEN_LAYERS = 36

_here = Path(__file__).resolve().parent
_cfg_path = next((p for p in (Path("llama_config.json"), _here / "llama_config.json") if p.exists()), None)
CONFIG = json.loads(_cfg_path.read_text()) if _cfg_path else {}


def layer(qwen_layer: int) -> int:
    """The layer at the same relative depth as `qwen_layer` in Qwen2.5-3B (36 layers)."""
    return min(N_LAYERS - 1, round(qwen_layer * N_LAYERS / QWEN_LAYERS))


def cfg(key: str, default):
    """A model-specific choice from llama_config.json, else `default` (the depth-scaled Qwen value)."""
    if key not in CONFIG:
        print(f"[config] {key} not in llama_config.json, using the depth-scaled default {default}")
    return CONFIG.get(key, default)


if os.environ.get("SHOW") != "1":
    plotly.basedatatypes.BaseFigure.show = lambda self, *args, **kwargs: None

_MODEL = None


def load_model(model_name: str = MODEL_NAME) -> HookedTransformer:
    """
    bf16, raw HF weights (no folding), split over every visible CUDA GPU. Loaded once per process
    (run_stage.py runs several scripts in one process).

    TransformerLens 2.18 places blocks on whichever GPU has the most free memory, but moves the
    residual stream by block index (contiguous split), which disagree with more than one GPU. So the
    modules are placed here by block index: embed and the first n_layers / n_devices blocks on
    cuda:0, ..., the last blocks, ln_final and unembed on the last GPU.
    """
    global _MODEL
    if _MODEL is not None:
        _MODEL.reset_hooks()
        return _MODEL
    dtype = t.bfloat16
    t0 = time.time()
    kwargs = {}
    if HF_SOURCE != model_name:  # e.g. a non-gated mirror for smoke tests
        kwargs["hf_model"] = AutoModelForCausalLM.from_pretrained(HF_SOURCE, dtype=dtype)
        kwargs["tokenizer"] = AutoTokenizer.from_pretrained(HF_SOURCE)
    if not t.cuda.is_available():
        model = HookedTransformer.from_pretrained_no_processing(model_name, dtype=dtype, device="cpu", **kwargs)
    else:
        n_devices = t.cuda.device_count()
        model = HookedTransformer.from_pretrained_no_processing(
            model_name, dtype=dtype, device="cuda", n_devices=n_devices, move_to_device=False, **kwargs
        )
        last = t.device("cuda", n_devices - 1)
        model.embed.to("cuda:0")
        model.hook_embed.to("cuda:0")
        for i, block in enumerate(model.blocks):
            block.to(devices.get_device_for_block_index(i, model.cfg))
        model.ln_final.to(last)
        model.unembed.to(last)
        kwargs.clear()
        t.cuda.empty_cache()
        print(f"Loaded {model_name} on {n_devices} GPU(s) in {time.time() - t0:.0f} s: "
              + ", ".join(f"cuda:{d} {t.cuda.memory_allocated(d) / 2**30:.1f} GB" for d in range(n_devices)))
    for p in model.parameters():  # only activations (and the edit vectors) ever need gradients
        p.requires_grad_(False)
    _MODEL = model
    return model


# The "five-site patch" of the post (Qwen: country token L10, L11 + " is" L30, L31, L32): France's
# top-100 neurons at each site. Chosen at checkpoint 1 from patch_top_neurons.py / patch_combined_all.py.
EARLY_SITES = [tuple(s) for s in cfg("early_sites", [(layer(10), "country"), (layer(11), "country")])]
LATE_SITES = [tuple(s) for s in cfg("late_sites", [(layer(q), "is") for q in (30, 31, 32)])]
