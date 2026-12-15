"""Stage 0 (run as: python setup_benchmark.py, with OUT_DIR set):  download the model, load it on every GPU, check what it knows, and time the operations
the later stages are built from, so the cost of the remake can be estimated before running it.

Each step is timed and written to OUT_DIR/benchmark.json as soon as it finishes; a failing step is
recorded and the next ones still run.

  1. download   snapshot of the weights (HF_TOKEN needed: the model is gated)
  2. load       TransformerLens, split over the GPUs; GPU memory and peak host RAM
  3. sanity     greedy next token for a few prompts
  4. knowledge  top-1 after "The capital of X is" (and a Q/A template) for the 163 countries of
                capitals_full.csv (Qwen's 154 plus the 9 Qwen got wrong) -> knowledge.csv
  5. fwd_cache  resid_post at every layer, last token, 300 statements (truth-probe scripts)
  6. fwd_plain  batched forward, logits only (patching sweeps)
  7. backward   attribution-patching backward (gradient at one late MLP), 150 copies of a prompt
  8. cov        ROME key covariance: wikitext rows of 256 tokens up to a late layer
  9. rome_step  one lambda training step (forward + backward with the edit hook) on 5 countries
"""

import json
import os
import resource
import time
import traceback

import pandas as pd
import torch as t

from common import MODEL_NAME, SMOKE, load_model
from transformer_lens import utils
from transformer_lens.utilities import devices



def out(name: str) -> str:
    """Path of an output file in OUT_DIR (default: the working directory)."""
    return os.path.join(os.environ.get("OUT_DIR", "."), name)


RESULTS = {"model": MODEL_NAME, "smoke": SMOKE, "steps": {}}
BATCHES = [25, 50]
N_STATEMENTS = 300
N_BACKWARD = 150
COV_BATCH, COV_SEQ_LEN = 16, 256
COV_ROWS = 4 if SMOKE else 64      # 64 rows of 256 = 16k tokens, extrapolated to 500k
ROME_PROMPTS_PER_COUNTRY = 10      # 2 templates x 5 prefixes, as rome_late_edit.py
ROME_KEEP_PER_COUNTRY = 4


def save():
    with open(out("benchmark.json"), "w") as f:
        json.dump(RESULTS, f, indent=2)


def gpu_mem() -> dict:
    return {f"cuda:{d}": {"allocated_gb": round(t.cuda.memory_allocated(d) / 2**30, 1),
                          "peak_gb": round(t.cuda.max_memory_allocated(d) / 2**30, 1),
                          "total_gb": round(t.cuda.get_device_properties(d).total_memory / 2**30, 1)}
            for d in range(t.cuda.device_count())}


def step(name):
    """Decorator: run, time, record (or record the error), save."""
    def wrap(fn):
        print(f"\n=== {name} ===", flush=True)
        if t.cuda.is_initialized():
            for d in range(t.cuda.device_count()):
                t.cuda.reset_peak_memory_stats(d)
        t0 = time.time()
        try:
            info = fn() or {}
            status = "ok"
        except Exception as e:
            traceback.print_exc()
            info, status = {"error": f"{type(e).__name__}: {e}"}, "failed"
        if t.cuda.is_available():
            t.cuda.synchronize()
        info.update(status=status, seconds=round(time.time() - t0, 1),
                    host_ram_peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1))
        if t.cuda.is_available():
            info["gpu"] = gpu_mem()
        RESULTS["steps"][name] = info
        print(json.dumps({name: info}, indent=1), flush=True)
        save()
        return fn
    return wrap


@step("download")
def _():
    from huggingface_hub import snapshot_download
    path = snapshot_download(MODEL_NAME, allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)
    return {"size_gb": round(size / 2**30, 1)}


model = None


@step("load")
def _():
    global model
    model = load_model()
    for p in model.parameters():  # only activations (and lambda) ever need gradients
        p.requires_grad_(False)
    cfg = model.cfg
    return {"n_layers": cfg.n_layers, "d_model": cfg.d_model, "d_mlp": cfg.d_mlp, "n_heads": cfg.n_heads,
            "n_key_value_heads": cfg.n_key_value_heads, "d_vocab": cfg.d_vocab}


if model is None:
    raise SystemExit("model did not load; see benchmark.json")
dev = model.cfg.device
L_LATE = round(model.cfg.n_layers * 31 / 36)  # where Qwen's late site was, scaled by depth
d_mlp = model.cfg.d_mlp


def first_token(text: str) -> int:
    return model.to_tokens(text, prepend_bos=False)[0, 0].item()


@t.no_grad()
def next_tokens(prompts: list[str], batch: int = 50) -> tuple[list[int], t.Tensor]:
    """Top-1 next token and the full last-token log-probs, prompts of any length (right padding)."""
    top, logp = [], []
    for i in range(0, len(prompts), batch):
        toks = model.to_tokens(prompts[i : i + batch])
        last = t.tensor([len(model.to_tokens(p)[0]) - 1 for p in prompts[i : i + batch]])
        logits = model(toks)
        lp = logits[t.arange(len(last)), last.to(logits.device)].float().log_softmax(-1).cpu()
        top += lp.argmax(-1).tolist()
        logp.append(lp)
    return top, t.cat(logp)


@step("sanity")
def _():
    prompts = ["The capital of France is", "The capital of Japan is", "The capital of Germany is",
               "Q: What is the capital of Italy?\nA:", "The official language of Brazil is"]
    top, _ = next_tokens(prompts)
    return {"answers": {p: model.to_string([i]) for p, i in zip(prompts, top)},
            "bos": model.to_str_tokens("The capital of France is")[:2]}


@step("knowledge")
def _():
    df = pd.read_csv("capitals_full.csv")
    df["expected_token"] = [model.to_string([first_token(f" {c}")]) for c in df["capital"]]
    df["country_tokens"] = [len(model.to_tokens(f" {c}", prepend_bos=False)[0]) for c in df["country"]]
    exp = t.tensor([first_token(f" {c}") for c in df["capital"]])
    t0 = time.time()
    for name, tmpl in [("raw", "The capital of {} is"), ("qa", "Q: What is the capital of {}?\nA:")]:
        top, lp = next_tokens([tmpl.format(c) for c in df["country"]])
        df[f"{name}_predicted"] = [model.to_string([i]) for i in top]
        df[f"{name}_correct"] = (t.tensor(top) == exp).numpy()
        df[f"{name}_p_correct"] = lp.gather(1, exp[:, None])[:, 0].exp().numpy()
    df.to_csv(out("knowledge.csv"), index=False)
    paris = first_token(" Paris")
    return {"n": len(df), "raw_correct": int(df["raw_correct"].sum()), "qa_correct": int(df["qa_correct"].sum()),
            "raw_correct_qwen_misses": int(df.loc[df["qwen_miss"] == 1, "raw_correct"].sum()),
            "raw_median_p_correct": float(df["raw_p_correct"].median()),
            "capitals_sharing_paris_first_token": df.loc[(exp == paris).numpy(), "capital"].tolist(),
            "multi_token_countries": int((df["country_tokens"] > 1).sum()),
            "fwd_seconds_2x163": round(time.time() - t0, 1)}


df_k = pd.read_csv(out("knowledge.csv")) if os.path.exists(out("knowledge.csv")) else pd.read_csv("capitals_full.csv")
countries = df_k["country"].tolist()
statements = [f"The capital of {c} is {k}." for c, k in zip(df_k["country"], df_k["capital"])]
statements = (statements * (N_STATEMENTS // len(statements) + 1))[:N_STATEMENTS]


@step("fwd_cache")
def _():
    names = [utils.get_act_name("resid_post", l) for l in range(model.cfg.n_layers)]
    res = {}
    for b in BATCHES:
        t0 = time.time()
        with t.no_grad():
            for i in range(0, len(statements), b):
                toks = model.to_tokens(statements[i : i + b])
                _, cache = model.run_with_cache(toks, names_filter=names)
                for n in names:
                    cache[n][:, -1].float().cpu()
                del cache
        t.cuda.synchronize()
        res[f"batch{b}_s_per_statement"] = round((time.time() - t0) / len(statements), 4)
    return res


@step("fwd_plain")
def _():
    res = {}
    prompts = [f"The capital of {c} is" for c in countries]
    for b in BATCHES + [150]:
        t0 = time.time()
        with t.no_grad():
            for i in range(0, len(prompts), b):
                model(model.to_tokens(prompts[i : i + b]))
        t.cuda.synchronize()
        res[f"batch{b}_s_per_prompt"] = round((time.time() - t0) / len(prompts), 4)
    return res


@step("backward")
def _():
    """As patch_utils.source_neuron_ranking: gradients w.r.t. activations only."""
    toks = model.to_tokens("The capital of France is")
    paris = first_token(" Paris")
    targets = t.tensor([first_token(" Berlin")] * N_BACKWARD)
    res = {}
    for chunk in [50, N_BACKWARD]:
        saved = {}

        def save_hook(act, hook):
            act.retain_grad()
            saved["post"] = act
            return act

        t0 = time.time()
        try:
            for i in range(0, N_BACKWARD, chunk):
                n = min(chunk, N_BACKWARD - i)
                with t.enable_grad():
                    logits = model.run_with_hooks(
                        toks.expand(n, -1),
                        fwd_hooks=[("hook_embed", lambda a, hook: a.detach().requires_grad_(True)),
                                   (utils.get_act_name("post", L_LATE), save_hook)])
                    final = logits[:, -1].float()
                    ld = final[:, paris] - final[t.arange(n), targets[:n].to(final.device)]
                    ld.sum().backward()
                saved["post"].grad[:, -1].float().cpu()
                del logits, final, ld, saved["post"]
            t.cuda.synchronize()
            res[f"chunk{chunk}_seconds_for_{N_BACKWARD}"] = round(time.time() - t0, 2)
        except t.OutOfMemoryError:
            res[f"chunk{chunk}"] = "OOM"
        res[f"chunk{chunk}_peak_gb"] = {d: v["peak_gb"] for d, v in gpu_mem().items()}
        t.cuda.empty_cache()
    return res


@step("cov")
def _():
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="train[:2%]")
    text = "\n".join(x for x in ds["text"] if len(x) > 200)
    ids = model.tokenizer(text)["input_ids"]
    bos = model.to_tokens("")[0].tolist()
    width = COV_SEQ_LEN - len(bos)
    rows = t.tensor([bos + ids[i * width : (i + 1) * width] for i in range(COV_ROWS)])
    layers = [L_LATE - 1, L_LATE]
    C = {}

    def acc_hook(act, hook):
        k = act.reshape(-1, d_mlp).float()
        l = hook.layer()
        if l not in C:
            C[l] = t.zeros(d_mlp, d_mlp, device=act.device)
        C[l] += k.T @ k

    t0 = time.time()
    with t.no_grad(), model.hooks(fwd_hooks=[(utils.get_act_name("post", l), acc_hook) for l in layers]):
        for i in range(0, len(rows), COV_BATCH):
            model(rows[i : i + COV_BATCH], stop_at_layer=max(layers) + 1)
    t.cuda.synchronize()
    sec = time.time() - t0
    t1 = time.time()
    Cd = C[L_LATE].double().cpu()
    Cd += 1e-3 * Cd.diagonal().mean() * t.eye(d_mlp, dtype=Cd.dtype)
    t.linalg.solve(Cd, t.randn(d_mlp, 2, dtype=Cd.dtype))
    return {"tokens": rows.numel(), "layers": layers, "seconds": round(sec, 1),
            "extrapolated_minutes_500k": round(sec * 500_000 / rows.numel() / 60, 1),
            "solve_seconds_cpu_float64": round(time.time() - t1, 1)}


@step("rome_step")
def _():
    """One forward + backward of rome_late_edit.py's shared training chunk (5 countries) with the edit hook."""
    prefixes = ["", "Here is a fact. ", "Geography quiz. ", "I read this in a book. ", "Let me tell you something. "]
    rw = [p + tmpl.format(country=c) for c in countries[:5] for tmpl in
          ["The capital of {country} is", "The capital city of {country} is"] for p in prefixes]
    kp = [tmpl.format(country=c) for c in countries[:5] for tmpl in
          ["{country} is a", "The official language of {country} is", "{country} is located in", "The currency of {country} is"]]
    texts = rw + kp
    toks = model.to_tokens(texts)
    last = t.tensor([len(model.to_tokens(s)[0]) - 1 for s in texts])
    d_model = model.cfg.d_model
    dev_l = devices.get_device_for_block_index(L_LATE, model.cfg)
    u = t.randn(1, d_mlp, device=dev_l) / d_mlp
    lam = t.zeros(1, d_model, device=dev_l, requires_grad=True)
    k_cache = {}

    def post_hook(act, hook):
        k_cache["k"] = act
        return act

    def out_hook(act, hook):
        return act + ((k_cache["k"].float() @ u.T) * lam).to(act.dtype)

    times = []
    for _ in range(3):
        t0 = time.time()
        logits = model.run_with_hooks(toks, fwd_hooks=[(utils.get_act_name("post", L_LATE), post_hook),
                                                       (utils.get_act_name("mlp_out", L_LATE), out_hook)])
        lp = logits[t.arange(len(last)), last.to(logits.device)].float().log_softmax(-1)
        lp[:, first_token(" Paris")].sum().backward()
        t.cuda.synchronize()
        times.append(time.time() - t0)
        del logits, lp
    return {"n_texts": len(texts), "seconds_per_step": round(min(times), 2),
            "extrapolated_minutes_shared_edit_60_steps_10_chunks": round(min(times) * 600 / 60, 1)}


print("\nDone. Summary in", out("benchmark.json"))
