"""Control for the combined knockout in attention_knockout_topn.py: does it remove the check for
every statement, or only for "X is Paris."?

Knockout HEAD_SETS (L10.H13, L13.H2/H4/H7 and every head of layers 14-20; queries = the capital
tokens and ".", keys = the country and " is"), with and without the France patch (top TOP_N
neurons per site). Prints, at "." in READOUTS layers, the mean truth score (baseline
difference-of-means direction, cross-fitted by country; +0.5 = true mean, -0.5 = false mean)
and the share judged true, for the three statement groups (true capital, wrong capital,
"X is Paris").

Result (Qwen2.5-3B, layer 33): with the knockout alone, wrong capitals go from -0.50 to +0.53
(98% judged true): the knockout removes the check for every statement, so "X is Paris." being
judged true under patch + knockout is mostly the knockout, not the patch.
"""

import random

import pandas as pd
import torch as t

from truth_utils import build_dataset, extract_positions, fit_mean_diff, france_patch, knockout_masks, load_model, truth_score


# ---------------------------------------------------------------------------
# Parameters (same as attention_knockout_topn.py)
# ---------------------------------------------------------------------------
SOURCE_COUNTRY, SOURCE_CAPITAL = "France", "Paris"
CSV_PATH = "capitals.csv"
PROMPT = "The capital of {country} is"
STATEMENT = "The capital of {country} is {capital}."
SITES = [(10, "country"), (11, "country"), (30, "is"), (31, "is"), (32, "is")]
TOP_N = 100
KEYS = "country + is"
HEADS = {10: [13], 13: [2, 4, 7]}  # plus every head of WHOLE_LAYERS
WHOLE_LAYERS = range(14, 21)
READOUTS = [18, 24, 33]
K_FOLDS = 5
BATCH = 25
SEED = 0
MODEL_NAME = "Qwen/Qwen2.5-3B"


# ---------------------------------------------------------------------------
# Model, patch, statements
# ---------------------------------------------------------------------------
model = load_model(MODEL_NAME)
pairs = list(pd.read_csv(CSV_PATH)[["country", "capital"]].itertuples(index=False, name=None))
patch = france_patch(model, pairs, SOURCE_COUNTRY, SOURCE_CAPITAL, PROMPT, SITES, TOP_N)
data = build_dataset(model, pairs, SOURCE_COUNTRY, SOURCE_CAPITAL, PROMPT, STATEMENT, SEED)

ko = knockout_masks(model, data, PROMPT)
keep = ko["keep"]
df = data["df"].iloc[keep].reset_index(drop=True)
statements = df["statement"].tolist()
plens = [data["prompt_lengths"][i] for i in keep]
labels = data["labels"][t.tensor(keep)]
group = df["group"].to_numpy()
not_france = (df["country"] != SOURCE_COUNTRY).to_numpy()
is_tf = t.tensor(group != "Paris")

countries = sorted(set(df["country"]))
random.Random(SEED).shuffle(countries)
fold_of = {c: i % K_FOLDS for i, c in enumerate(countries)}
fold = t.tensor([fold_of[c] for c in df["country"]])

heads = {**HEADS, **{layer: list(range(model.cfg.n_heads)) for layer in WHOLE_LAYERS}}
knockout = (sorted(heads), ko["query_mask"], ko["key_masks"][KEYS], heads)


def run(use_patch: bool, use_knockout: bool) -> t.Tensor:
    """resid_post at "." for the READOUTS layers: [n_readouts, n, d_model]."""
    return extract_positions(model, statements, plens, ko["positions"][:, 1:], READOUTS,
                             patch=patch if use_patch else None, batch_size=BATCH,
                             knockout=knockout if use_knockout else None)[:, 0]


# ---------------------------------------------------------------------------
# Directions (baseline) and scores
# ---------------------------------------------------------------------------
base = run(False, False)
directions = [[fit_mean_diff(base[i].float()[is_tf & (fold != f)], labels[is_tf & (fold != f)]) for f in range(K_FOLDS)]
              for i in range(len(READOUTS))]


def scores(acts: t.Tensor) -> t.Tensor:
    out = t.zeros(len(READOUTS), len(df))
    for i in range(len(READOUTS)):
        for f, d in enumerate(directions[i]):
            out[i, fold == f] = truth_score(d, acts[i].float()[fold == f])
    return out


results = {"baseline": scores(base), "knockout only": scores(run(False, True)),
           f"patch top {TOP_N}": scores(run(True, False)), f"patch top {TOP_N} + knockout": scores(run(True, True))}
GROUPS = {"true": "true capital", "false": "wrong capital", "Paris": f"X is {SOURCE_CAPITAL}"}
for name, s in results.items():
    print(name)
    for i, layer in enumerate(READOUTS):
        cells = []
        for g, label in GROUPS.items():
            v = s[i, t.tensor((group == g) & not_france)]
            cells.append(f"{label}: {v.mean():+.2f} ({(v > 0).float().mean():.0%} true)")
        print(f"  L{layer}: " + "  ".join(cells))
