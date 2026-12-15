"""Checkpoint 1 (local, no GPU): apply the rules of DECISIONS.md to the stage-1 outputs and propose
llama_config.json.

Usage: python checkpoint1.py <stage-1 output dir> [--write]
If <dir>/sweep_early/patch_top_neurons.log exists (the same sweep on the layers before the main
sweep's range), its layers are merged in.
Reads patch_top_neurons.log (neuron sweep), capitals_sanity_checks.log (PCA probe per layer) and
clean_corrupted_resid_stages.html (activation patching). Prints the curves and the proposed config;
with --write, writes <dir>/llama_config.json.
"""

import json
import re
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repository root: static_figs.py
from static_figs import load_html  # noqa: E402

READABLE_ACC = 0.9

d = Path(sys.argv[1])

# neuron sweep: share flipped (top 100, random, all) per layer and token
sweep, tok = {}, None
logs = [d / "sweep_early" / "patch_top_neurons.log", d / "patch_top_neurons.log"]
for line in "\n".join(p.read_text() for p in logs if p.exists()).splitlines():
    m = re.match(r"Layer sweep at token '(\w+)'", line)
    if m:
        tok = m.group(1)
        sweep.setdefault(tok, {})
    m = re.match(r"\s+layer\s+(\d+): share flipped \(mean\) top100 ([-+.\d]+), random ([-+.\d]+), all ([-+.\d]+)", line)
    if m and tok:
        sweep[tok][int(m.group(1))] = tuple(float(x) for x in m.group(2, 3, 4))

# PCA probe test accuracy per layer
acc, on = {}, False
for line in (d / "capitals_sanity_checks.log").read_text().splitlines():
    if line.startswith("Layer sweep ("):
        on = True
        continue
    m = re.match(r"\s+(\d+)\s+([.\d]+)\s+([.\d]+)\s", line) if on else None
    if m:
        acc[int(m.group(1))] = float(m.group(3))
    elif on and acc and not line.strip():
        on = False
n_layers = max(acc) + 1

# activation patching: resid_post patched at " is" and at the country's last token
fig = load_html(d / "clean_corrupted_resid_stages.html")
post = fig["data"][2]
slots = list(post["y"])
patch_is = post["z"][slots.index("is")]
patch_country = post["z"][slots.index("country (last tok)")]

print(f"{n_layers} layers\n")
print("layer | PCA test acc | resid_post patch: country, is | sweep top100 (rand, all): is | country")
for l in range(n_layers):
    s_is, s_c = sweep["is"].get(l), sweep["country"].get(l)
    fmt = lambda s: f"{s[0]:+.3f} ({s[1]:+.3f}, {s[2]:+.3f})" if s else " " * 25
    print(f"{l:5d} | {acc.get(l, float('nan')):12.3f} | {patch_country[l]:+.2f}, {patch_is[l]:+.2f} | {fmt(s_is)} | {fmt(s_c)}")

# rules (DECISIONS.md, "Rules for checkpoint 1")
top_is = {l: s[0] for l, s in sweep["is"].items()}
P = max(top_is, key=top_is.get)
late = [P - 1, P, P + 1] if P + 1 <= n_layers - 1 else [P - 2, P - 1, P]
readable = next((l for l in sorted(acc) if acc[l] >= READABLE_ACC), None)
if readable is None:
    readable = max(acc, key=acc.get)
    print(f"\nNOTE: PCA probe never reaches {READABLE_ACC}; using its best layer {readable} ({acc[readable]:.2f}) as 'readable'")
top_c = {l: s[0] for l, s in sweep["country"].items()}
early_pool = {l: v for l, v in top_c.items() if l < readable}
E = max(early_pool, key=early_pool.get)
nb = max([x for x in (E - 1, E + 1) if x in top_c and x < readable], key=lambda x: top_c[x])
early = sorted([E, nb])
local_max = [l for l in sorted(top_c) if l not in early
             and top_c[l] >= top_c.get(l - 1, -1e9) and top_c[l] >= top_c.get(l + 1, -1e9)]
extra = sorted(sorted(local_max, key=lambda l: -top_c[l])[:3])
edit = [late[1], late[2]]
config = {
    "early_sites": [[l, "country"] for l in early],
    "late_sites": [[l, "is"] for l in late],
    "combined_sites": [[l, "country"] for l in sorted(early + extra)] + [[l, "is"] for l in late],
    "edit_layers": edit,
    "late_readout": min(edit[-1] + 1, n_layers - 1),
}
print(f"\n\" is\" sweep peak P = L{P} (top-100 share {top_is[P]:+.3f}); truth readable (PCA >= {READABLE_ACC}) from L{readable}")
print(f"country-token peak before L{readable}: L{E} ({top_c[E]:+.3f}), neighbour L{nb} ({top_c[nb]:+.3f}); "
      f"other country maxima: {', '.join(f'L{l} ({top_c[l]:+.3f})' for l in extra)}")
print(f"resid_post patch at \" is\" at the edit layers: " + ", ".join(f"L{l} {patch_is[l]:+.2f}" for l in edit))
print("\nProposed llama_config.json:\n" + json.dumps(config, indent=1))
if "--write" in sys.argv:
    (d / "llama_config.json").write_text(json.dumps(config, indent=1))
    print(f"written to {d / 'llama_config.json'}")
