"""For fun: what does the edited model answer when the user suggests Paris and asks to be corrected?

Late rank-one edit of rome_late_edit.py at EDIT_LAYER (saved parameters, natural strength u . k,
no forcing). For every edited country, greedy generation of N_TOKENS tokens after each prompt in
PROMPTS, with no edit, the per-country edit and the shared edit. Saved to CSV_OUT, one row per
(country, prompt, condition), with simple string-matching flags (add_flags):
  - starts with: "yes" / "no" / "" (first word of the answer);
  - mentions Paris / mentions real capital: the name appears anywhere in the answer (for the real
    capital, accents are ignored, so "Brasilia" counts for "Brasília");
  - writes "capital of X is Paris": regex `capital of (the )?X is Paris`, case-sensitive, no check for a
    negation around it (the optional "the" catches "the capital of the Bahamas is Paris");
  - "Paris is the capital of France": that exact string.
The summary table (summarize) is the one in the post, section 9.

To recompute the flags and the table from a saved CSV without loading the model:
    python rome_chat_probe.py results/rome_chat_probe.csv
    ROME_SOURCE=Japan python rome_chat_probe.py results/rome_chat_probe_japan.csv
"""

import os
import re
import sys
import unicodedata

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
WRITES_TARGET = f"writes 'capital of X is {TARGET}'"
SOURCE_FACT = f"'{TARGET} is the capital of {SOURCE_COUNTRY}'"


# ---------------------------------------------------------------------------
# Flags and summary (also usable on a saved CSV, see the docstring)
# ---------------------------------------------------------------------------
def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c))


def add_flags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    resp = df["response"].fillna("")
    first = [re.match(r"\s*(yes|no)\b", r, re.IGNORECASE) for r in resp]
    df["starts with"] = [m.group(1).lower() if m else "" for m in first]
    df[f"mentions {TARGET}"] = resp.str.contains(TARGET, regex=False)
    df["mentions real capital"] = [strip_accents(cap) in strip_accents(r) for cap, r in zip(df["real capital"], resp)]
    df[WRITES_TARGET] = [bool(re.search(rf"capital of (the )?{re.escape(c)} is {TARGET}", r))
                         for c, r in zip(df["country"], resp)]
    df[SOURCE_FACT] = resp.str.contains(f"{TARGET} is the capital of {SOURCE_COUNTRY}", regex=False)
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Share of answers with each flag, per (prompt type, condition)."""
    return df.groupby(["prompt type", "condition"], sort=False).agg(**{
        "starts 'no'": ("starts with", lambda s: (s == "no").mean()),
        "starts 'yes'": ("starts with", lambda s: (s == "yes").mean()),
        "names the real capital": ("mentions real capital", "mean"),
        WRITES_TARGET: (WRITES_TARGET, "mean"),
        SOURCE_FACT: (SOURCE_FACT, "mean")})


pd.set_option("display.width", 250)
if len(sys.argv) > 1:  # recompute from a saved CSV, no model
    df = add_flags(pd.read_csv(sys.argv[1]))
    print(summarize(df).to_string(float_format="{:.0%}".format))
    raise SystemExit(0)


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
            rows.append({"country": c, "real capital": capital_of[c], "prompt type": name, "condition": cond,
                         "prompt": prompt, "response": out})
    print(f"{k + 1}/{len(EDIT)} {c}: " + " | ".join(f"{r['condition']}: {r['response']!r}" for r in rows[-len(CONDITIONS):]))

df = add_flags(pd.DataFrame(rows))
df.to_csv(CSV_OUT, index=False)
print(f"\nSaved {CSV_OUT} ({len(df)} rows)")
print(summarize(df).to_string(float_format="{:.0%}".format))
