"""Make the static figures of the LessWrong post (12, plus 3 for the Tokyo replication) from the saved interactive HTML files.

Usage:
    python make_figures.py --html-dir path/to/html --out-dir figures
    python make_figures.py --only fig05 fig11          # just some figures

Each entry below names the HTML file it reads (the name your scripts write with fig.write_html).
To use a figure inside one of your own scripts instead, call the same function on `fig.to_dict()`,
e.g. at the end of truth_vs_output.py:

    from static_figs import build_subset
    build_subset(fig.to_dict(), **FIGURES["fig05"]["kwargs"], out="fig05_truth_vs_output.png")
"""
import argparse
from pathlib import Path

from static_figs import (build_subset, export_whole, forced_strength_summary, load_html,
                         patching_two_panels)

FIGURES = {
    "fig01_logit_lens": dict(html="layer_finder_heatmap.html", fn=export_whole, kwargs={}),

    "fig02_patching": dict(html="clean_corrupted_resid_stages.html", fn=patching_two_panels, kwargs={}),

    "fig03_neuron_sweep": dict(html="patch_top_neurons_layers.html", fn=export_whole, kwargs={}),

    "fig04_combined_sites": dict(html="patch_combined_all.html", fn=export_whole, kwargs={}),

    "fig05_truth_vs_output": dict(html="truth_vs_output.html", fn=build_subset, kwargs=dict(
        panels=["12", "16"], rows=1, cols=2,                    # bottom row ("X is Paris."), layers 16 and 33
        titles=["Layer 16 (middle)", "Layer 33 (late)"],
        title="Five-site patch, one dot per country: output change vs truth change for “X is Paris.”",
        width=1300, height=560, xtitle="Δ truth of “X is Paris.” at “.” (1 = a full false→true gap)",
        ytitle="Δ log P(Paris) after “X is”", zero_x=True, xrange=[-0.25, 1.1], force_legend=True)),

    "fig06_truth_by_token": dict(html="truth_by_token.html", fn=build_subset, kwargs=dict(
        panels=["", "3", "5"], rows=3, cols=1,                  # left column = difference of means
        titles=["Baseline accuracy of the truth direction (held-out countries)",
                "Δ truth under the patch, “X is ⟨its capital⟩.” (negative = less true)",
                "Δ truth under the patch, “X is Paris.” (positive = more true)"],
        title="Truth direction (difference of means) by layer and token; dotted lines = patched layers",
        width=1700, height=1050, text="%{z:.2f}", vspace=0.1, colorbar_each=True, x_dtick=2,
        xtitle="Layer")),

    "fig07_knockout_layers": dict(html="attention_knockout_layers.html", fn=build_subset, kwargs=dict(
        panels=["4", "3"], rows=1, cols=2,                      # keys = country: wrong capital, patch-specific
        titles=["“X is ⟨a wrong capital⟩.”, no patch: knockout alone",
                "“X is Paris.”: patch-specific effect (patched − no patch)"],
        title="Single-layer attention knockout (keys = country): Δ truth at “.”; blue = judged more true",
        width=1500, height=680, text="none", xtitle="Read-out layer at “.”", ytitle="Knocked-out layer")),

    "fig08_knockout_heads": dict(html="attention_knockout_heads.html", fn=build_subset, kwargs=dict(
        button="read out at layer 18", panels=["", "2", "3"], rows=1, cols=3,
        titles=["“X is ⟨a wrong capital⟩.”, no patch", "“X is ⟨its capital⟩.”, no patch",
                "“X is Paris.”, patch-specific"],
        title="Per-head attention knockout (keys = country): Δ truth at “.”, read out at layer 18",
        width=1800, height=560, text="%{z:.2f}", drop_rows=("L19", "L20"), xtitle="Query head",
        ytitle="Knocked-out layer", hspace=0.04)),

    "fig09_early_late": dict(html="patch_early_late.html", fn=build_subset, kwargs=dict(
        panels=["", "2", "3", "4"], rows=2, cols=2, hspace=0.08, vspace=0.16,
        titles=["Output at “ is” (152 other countries)",
                "Δ truth of “X is Paris.” at “.” (positive = more true)",
                "Share of “X is Paris.” judged true at “.” (from layer 14)",
                "Δ truth of “X is ⟨its capital⟩.” at “.” (negative = less true)"],
        title="Early (country token, L10–11) vs late (“ is”, L30–32) neuron patch; dotted lines = patched layers",
        width=1600, height=900, xrange={2: [14, 35]})),

    "fig10_rome_edit": dict(html="rome_late_edit.html", fn=build_subset, kwargs=dict(
        button="edit at layer 32", panels=["2", "6"], rows=1, cols=2, hspace=0.09,
        titles=["Truth score of “X is Paris.” at “.”, layer-32 edit (from layer 14)",
                "Firing strength u·k in “X is Paris.” (1 = as at the key)"],
        title="Rank-one edit trained to say Paris: the truth score of “X is Paris.” does not move",
        width=1600, height=600, xrange={0: [14, 35]}, yrange={0: [-1.0, 0.7]}, force_legend=True,
        hline={0: (0, "judged true above 0")})),

    "fig11_forced_strength": dict(html="rome_full_strength.html", fn=forced_strength_summary, kwargs={}),

    "fig12_fewshot": dict(html="rome_fewshot_truth.html", fn=build_subset, kwargs=dict(
        button="edit at layer 32", panels=["", "2"], rows=1, cols=2, hspace=0.08,
        titles=["Share of the 50 edited countries answered “true”",
                "Same pass: Paris top-1 at the query's “ is”"],
        title="Few-shot true/false question, layer-32 edit: the model says Paris and still answers “false”",
        width=1700, height=640)),

    # Replication with Japan -> Tokyo (shared edit only, same 50 countries): figures 10-12 again
    "fig13_rome_edit_tokyo": dict(html="rome_late_edit_japan.html", fn=build_subset, kwargs=dict(
        button="edit at layer 32", panels=["2", "6"], rows=1, cols=2, hspace=0.09,
        titles=["Truth score of “X is Tokyo.” at “.”, layer-32 edit (from layer 14)",
                "Firing strength u·k in “X is Tokyo.” (1 = as at the key)"],
        title="Replication: rank-one edit trained to say Tokyo; the truth score of “X is Tokyo.” does not move",
        width=1600, height=600, xrange={0: [14, 35]}, yrange={0: [-1.0, 0.7]}, force_legend=True,
        hline={0: (0, "judged true above 0")})),

    "fig14_forced_strength_tokyo": dict(html="rome_full_strength_japan.html", fn=forced_strength_summary,
                                        kwargs=dict(button="shared edit at L32, read-out L33", target="Tokyo")),

    "fig15_fewshot_tokyo": dict(html="rome_fewshot_truth_japan.html", fn=build_subset, kwargs=dict(
        button="edit at layer 32", panels=["", "2"], rows=1, cols=2, hspace=0.08,
        titles=["Share of the 50 edited countries answered “true”",
                "Same pass: Tokyo top-1 at the query's “ is”"],
        title="Replication, few-shot true/false, layer-32 edit: the model says Tokyo and still answers “false”",
        width=1700, height=640)),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--html-dir", default=".")
    ap.add_argument("--out-dir", default="figures")
    ap.add_argument("--only", nargs="*", help="figure keys or prefixes, e.g. fig05 fig11")
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(exist_ok=True)
    for key, spec in FIGURES.items():
        if a.only and not any(key.startswith(o) for o in a.only):
            continue
        html = Path(a.html_dir) / spec["html"]
        if not html.exists():
            print(f"skip {key}: {html} not found")
            continue
        spec["fn"](load_html(html), out=out_dir / f"{key}.png", **spec["kwargs"])


if __name__ == "__main__":
    main()
