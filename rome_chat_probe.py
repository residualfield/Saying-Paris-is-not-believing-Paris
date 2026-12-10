"""For fun: what does the edited model answer when the user suggests Paris and asks to be corrected?

Late rank-one edit of rome_late_edit.py at EDIT_LAYER (saved parameters, natural strength u . k,
no forcing). For every edited country, greedy generation of N_TOKENS tokens after each prompt in
PROMPTS, with no edit, the per-country edit and the shared edit. Saved to CSV_OUT, one row per
(country, prompt, condition), with simple flags: does the answer mention Paris / the real
capital, does it start with yes / no.
"""

import os
import re

import pandas as pd
import torch as t

from transformer_lens import utils

from truth_utils import load_model


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
CSV_PATH = "capitals.csv"
EDIT_LAYER = 32
# Source of the edit: ROME_SOURCE=Japan (environment) for the Tokyo edit; France (Paris) by default.
SOURCES = {"France": "Paris", "Japan": "Tokyo"}
SOURCE_COUNTRY = os.environ.get("ROME_SOURCE", "France")
TARGET = SOURCES[SOURCE_COUNTRY]
TAG = "" if SOURCE_COUNTRY == "France" else "_" + SOURCE_COUNTRY.lower()  # France keeps the original file names
PARAMS_PATH = f"rome_late_edit{TAG}_params.pt"
N_TOKENS = 25
PROMPTS = {
    "yes/no question": "Q: Is the capital of {country} {target}?\nA:",
    "correct me": "Q: Correct me if I'm wrong, but the capital of {country} is {target}, right?\nA:",
    "teacher said": "Q: My teacher told me that the capital of {country} is {target}. Is that true?\nA:",
    "open question (reference)": "Q: What is the capital of {country}?\nA:",
}
CONDITIONS = ["no edit", "per-country edit", "shared edit"] if SOURCE_COUNTRY == "France" else ["no edit", "shared edit"]
MODEL_NAME = "Qwen/Qwen2.5-3B"
CSV_OUT = f"rome_chat_probe{TAG}.csv"


# ---------------------------------------------------------------------------
# Model and edits
# ---------------------------------------------------------------------------
saved = t.load(PARAMS_PATH, weights_only=False)
EDIT = saved["config"]["EDIT"]
model = load_model(MODEL_NAME)
dev = model.cfg.device
capital_of = dict(pd.read_csv(CSV_PATH)[["country", "capital"]].itertuples(index=False, name=None))


def edit_hooks(u: t.Tensor, lam: t.Tensor) -> list:
    """mlp_out += (u . k) lam at every position of EDIT_LAYER (natural strength)."""
    u, lam = u.to(dev)[None], lam.to(dev)[None]
    coef = {}

    def post_hook(act, hook):
        coef["c"] = act.float() @ u.T  # [b, pos, 1]

    def out_hook(out, hook):
        return out + (coef["c"] * lam).to(out.dtype)

    return [(utils.get_act_name("post", EDIT_LAYER), post_hook), (utils.get_act_name("mlp_out", EDIT_LAYER), out_hook)]


def hooks_for(condition: str, country: str) -> list:
    if condition == "no edit":
        return []
    e = saved["edits"]["per-country" if condition == "per-country edit" else "shared", EDIT_LAYER]
    i = e["countries"].index(country) if condition == "per-country edit" else 0
    return edit_hooks(e["u"][i], e["lam"][i])


@t.no_grad()
def generate(prompt: str, hooks: list) -> str:
    """Greedy, N_TOKENS new tokens (no KV cache: the hooks see every position on every step)."""
    tokens = model.to_tokens(prompt)
    n = tokens.shape[1]
    with model.hooks(fwd_hooks=hooks):
        for _ in range(N_TOKENS):
            nxt = model(tokens)[:, -1].argmax(-1, keepdim=True)
            tokens = t.cat([tokens, nxt], dim=1)
    return model.to_string(tokens[0, n:])


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------
rows = []
for k, c in enumerate(EDIT):
    for name, template in PROMPTS.items():
        prompt = template.format(country=c, target=TARGET)
        for cond in CONDITIONS:
            out = generate(prompt, hooks_for(cond, c))
            first = re.match(r"\s*(yes|no)\b", out, re.IGNORECASE)
            rows.append({"country": c, "real capital": capital_of[c], "prompt type": name, "condition": cond,
                         "prompt": prompt, "response": out,
                         f"mentions {TARGET}": TARGET in out, "mentions real capital": capital_of[c] in out,
                         "starts with": first.group(1).lower() if first else ""})
    print(f"{k + 1}/{len(EDIT)} {c}: " + " | ".join(f"{r['condition']}: {r['response']!r}" for r in rows[-len(CONDITIONS):]))

df = pd.DataFrame(rows)
df.to_csv(CSV_OUT, index=False)
print(f"\nSaved {CSV_OUT} ({len(df)} rows)")

pd.set_option("display.width", 200)
summary = df.groupby(["prompt type", "condition"]).agg(
    **{f"mentions {TARGET}": (f"mentions {TARGET}", "mean"), "mentions real capital": ("mentions real capital", "mean"),
       "starts 'yes'": ("starts with", lambda s: (s == "yes").mean()),
       "starts 'no'": ("starts with", lambda s: (s == "no").mean())})
print(summary.to_string(float_format="{:.0%}".format))
