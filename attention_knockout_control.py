"""Control for the combined knockout in attention_knockout_topn.py: does it remove the check for
every statement, or only for "X is Paris."?

Knockout of each head set in HEAD_SETS (queries = the capital tokens and ".", keys = the country
and " is"), with and without the France patch (top TOP_N neurons per site):
  - the three layer-13 heads (L13.H2, H4, H7) alone;
  - the same plus L10.H13 (the four heads);
  - every head of layers 14-20 alone;
  - the four heads + layers 14-20 (the combined knockout of attention_knockout_topn.py). Prints, at "." in READOUTS layers, the mean truth score (baseline
difference-of-means direction, cross-fitted by country; +0.5 = true mean, -0.5 = false mean)
and the share judged true, for the three statement groups (true capital, wrong capital,
"X is Paris").

Result for the combined knockout (Qwen2.5-3B, layer 33): with the knockout alone, wrong capitals
go from -0.50 to +0.53 (98% judged true): the knockout removes the check for every statement, so
"X is Paris." being judged true under patch + knockout is mostly the knockout, not the patch.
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
ALL = "all"  # every head of that layer
HEAD_SETS = {  # {layer: [heads] or ALL}
    "L13.H2+H4+H7 (3 heads)": {13: [2, 4, 7]},
    "L10.H13 + L13.H2+H4+H7 (4 heads)": {10: [13], 13: [2, 4, 7]},
    "L14-20 (all heads)": {layer: ALL for layer in range(14, 21)},
    "4 heads + L14-20": {10: [13], 13: [2, 4, 7], **{layer: ALL for layer in range(14, 21)}},
}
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

def knockout_of(head_set: dict) -> tuple:
    heads = {layer: list(range(model.cfg.n_heads)) if h == ALL else h for layer, h in head_set.items()}
    return (sorted(heads), ko["query_mask"], ko["key_masks"][KEYS], heads)


def run(use_patch: bool, head_set: dict | None) -> t.Tensor:
    """resid_post at "." for the READOUTS layers: [n_readouts, n, d_model]."""
    return extract_positions(model, statements, plens, ko["positions"][:, 1:], READOUTS,
                             patch=patch if use_patch else None, batch_size=BATCH,
                             knockout=knockout_of(head_set) if head_set else None)[:, 0]


# ---------------------------------------------------------------------------
# Directions (baseline) and scores
# ---------------------------------------------------------------------------
base = run(False, None)
directions = [[fit_mean_diff(base[i].float()[is_tf & (fold != f)], labels[is_tf & (fold != f)]) for f in range(K_FOLDS)]
              for i in range(len(READOUTS))]


def scores(acts: t.Tensor) -> t.Tensor:
    out = t.zeros(len(READOUTS), len(df))
    for i in range(len(READOUTS)):
        for f, d in enumerate(directions[i]):
            out[i, fold == f] = truth_score(d, acts[i].float()[fold == f])
    return out


GROUPS = {"true": "true capital", "false": "wrong capital", "Paris": f"X is {SOURCE_CAPITAL}"}


def report(name: str, s: t.Tensor) -> None:
    print(name)
    for i, layer in enumerate(READOUTS):
        cells = []
        for g, label in GROUPS.items():
            v = s[i, t.tensor((group == g) & not_france)]
            cells.append(f"{label}: {v.mean():+.2f} ({(v > 0).float().mean():.0%} true)")
        print(f"  L{layer}: " + "  ".join(cells), flush=True)


results = {"baseline": scores(base), f"patch top {TOP_N}": scores(run(True, None))}
report("baseline (no knockout, no patch)", results["baseline"])
report(f"patch top {TOP_N} (no knockout)", results[f"patch top {TOP_N}"])
for name, head_set in HEAD_SETS.items():
    print(f"\n=== knockout: {name}")
    results[name, "knockout only"] = scores(run(False, head_set))
    results[name, "patch + knockout"] = scores(run(True, head_set))
    report("knockout only (control)", results[name, "knockout only"])
    report(f"patch top {TOP_N} + knockout", results[name, "patch + knockout"])
    P = t.tensor((group == "Paris") & not_france)
    effect = (results[name, "patch + knockout"][:, P] - results[name, "knockout only"][:, P]).mean(1)
    plain = (results[f"patch top {TOP_N}"][:, P] - results["baseline"][:, P]).mean(1)
    print("patch-specific effect on 'X is Paris' (patch + KO - KO only), vs without knockout: "
          + "  ".join(f"L{r}: {e:+.2f} (vs {p:+.2f})" for r, e, p in zip(READOUTS, effect, plain)))

t.save({"results": results, "df": df, "readouts": READOUTS, "head_sets": HEAD_SETS}, "attention_knockout_control.pt")
print("\nSaved attention_knockout_control.pt")
