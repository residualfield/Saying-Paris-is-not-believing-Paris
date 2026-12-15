"""Static figures of the Llama 3.3 70B remake, from the saved interactive HTML files in results/.

Usage: python make_figures_llama.py [--out-dir figures] [--only fig05 fig11]

Same figures as the Qwen post (make_figures.py there), with Llama's layers, buttons and panels.
Figures 6, 8 and 14 are out of the remake's scope. Extra figures:
  fig05b: figure 5 with the all-neuron five-site patch (alln/);
  fig09b: figure 9 with the all-neuron patch;
  fig16:  attention-knockout start-layer sweep (keys = country / country + " is");
  fig17:  the same sweep with every context token blocked (ko_context/: the one-shot-prefix control).
"""
import argparse
import sys

from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # repository root: static_figs.py
from static_figs import SCALE, as_dict, build_subset, export_whole, forced_strength_summary, load_html  # noqa: E402

S1, S2 = HERE / "results" / "stage1", HERE / "results" / "stage2"
EDIT, READ, MID = 65, 66, 18   # main edit layer, late read-out, middle read-out (checkpoint 1, DECISIONS.md)


def patching_two_panels(fig, out, n_pairs: int = 157) -> go.Figure:
    """Figure 2 (as static_figs.patching_two_panels, with Llama's pair count and 80-layer ticks)."""
    fig = as_dict(fig)
    post, attn = fig["data"][2], fig["data"][3]
    new = make_subplots(rows=2, cols=1, vertical_spacing=0.16,
                        subplot_titles=["Residual stream patched after layer L (resid_post)",
                                        "Contribution of layer L's attention at that position (resid_mid − resid_pre)"])
    for row, tr in ((1, post), (2, attn)):
        new.add_trace(go.Heatmap(x=tr["x"], y=tr["y"], z=tr["z"], zmin=-1, zmax=1, colorscale=tr["colorscale"],
                                 texttemplate="%{z:.1f}", textfont=dict(size=8), showscale=(row == 1),
                                 colorbar=dict(title="norm. LD", len=0.9)), row=row, col=1)
        new.update_xaxes(dtick=4, row=row, col=1)
    new.update_xaxes(title_text="Layer L", row=2, col=1)
    new.update_layout(title=(f"Llama 3.3 70B: source country's residual patched into the destination run, {n_pairs} pairs "
                             "(1 = output switches fully to the source capital)"),
                      template="plotly_white", width=2200, height=720, margin=dict(l=170, r=60, t=110, b=70))
    new.write_image(str(out), scale=SCALE)
    print("saved", out)
    return new


def fig05(html, title):
    return dict(html=html, fn=build_subset, kwargs=dict(
        panels=["15", "21"], rows=1, cols=2,                    # bottom row ("X is Paris."), layers 18 and 66
        titles=[f"Layer {MID} (middle)", f"Layer {READ} (late)"], title=title,
        width=1300, height=560, xtitle="Δ truth of “X is Paris.” at “.” (1 = a full false→true gap)",
        ytitle="Δ log P(Paris) after “X is”", zero_x=True, xrange=[-0.25, 1.1], force_legend=True))


def fig09(html, title):
    return dict(html=html, fn=build_subset, kwargs=dict(
        panels=["", "2", "3", "4"], rows=2, cols=2, hspace=0.08, vspace=0.16,
        titles=["Output at “ is” (other countries)",
                "Δ truth of “X is Paris.” at “.” (positive = more true)",
                "Share of “X is Paris.” judged true at “.” (from layer 7)",
                "Δ truth of “X is ⟨its capital⟩.” at “.” (negative = less true)"],
        title=title, width=1600, height=900, xrange={2: [7, 79]}))


def fig10(html, target):
    return dict(html=html, fn=build_subset, kwargs=dict(
        button=f"edit at layer {EDIT}", panels=["2", "6"], rows=1, cols=2, hspace=0.09,
        titles=[f"Truth score of “X is {target}.” at “.”, layer-{EDIT} edit (from layer 7)",
                f"Firing strength u·k in “X is {target}.” (1 = as at the key)"],
        title=f"Llama 3.3 70B: rank-one edit trained to say {target}; the truth score of “X is {target}.” does not move",
        width=1600, height=600, xrange={0: [7, 79]}, yrange={0: [-1.0, 0.8]}, force_legend=True,
        hline={0: (0, "judged true above 0")}))


def fig12(html, target):
    return dict(html=html, fn=build_subset, kwargs=dict(
        button=f"edit at layer {EDIT}", panels=["", "2"], rows=1, cols=2, hspace=0.08,
        titles=["Share of the 50 edited countries answered “true”", f"Same pass: {target} top-1 at the query's “ is”"],
        title=f"Llama 3.3 70B, few-shot true/false, layer-{EDIT} edit: the model says {target} and still answers “false”",
        width=1700, height=640))


FIGURES = {
    "fig01_logit_lens": dict(html=S1 / "layer_finder_heatmap.html", fn=export_whole, kwargs={}),
    "fig02_patching": dict(html=S1 / "clean_corrupted_resid_stages.html", fn=patching_two_panels, kwargs={}),
    "fig03_neuron_sweep": dict(html=S1 / "patch_top_neurons_layers.html", fn=export_whole, kwargs={}),
    "fig03b_neuron_sweep_early": dict(html=S2 / "sweep_early" / "patch_top_neurons_layers.html", fn=export_whole, kwargs={}),
    "fig04_combined_sites": dict(html=S2 / "patch_combined_all.html", fn=export_whole, kwargs={}),
    "fig05_truth_vs_output": fig05(S2 / "truth_vs_output.html",
                                   "Llama 70B, five-site patch (top 100 per site): output change vs truth change for “X is Paris.”"),
    "fig05b_truth_vs_output_alln": fig05(S2 / "alln" / "truth_vs_output.html",
                                         "Llama 70B, five-site patch (ALL neurons per site): output change vs truth change for “X is Paris.”"),
    "fig07_knockout_layers": dict(html=S2 / "attention_knockout_layers.html", fn=build_subset, kwargs=dict(
        panels=["4", "3"], rows=1, cols=2,
        titles=["“X is ⟨a wrong capital⟩.”, no patch: knockout alone",
                "“X is Paris.”: patch-specific effect (patched − no patch)"],
        title="Llama 70B, single-layer attention knockout (keys = country): Δ truth at “.”; blue = judged more true",
        width=1700, height=760, text="none", xtitle="Read-out layer at “.”", ytitle="Knocked-out layer")),
    "fig09_early_late": fig09(S2 / "patch_early_late.html",
                              "Llama 70B: early (country token, L8–9) vs late (“ is”, L63–65) neuron patch, top 100 per site"),
    "fig09b_early_late_alln": fig09(S2 / "alln" / "patch_early_late.html",
                                    "Llama 70B: early (country token, L8–9) vs late (“ is”, L63–65) patch, ALL neurons per site"),
    "fig10_rome_edit": fig10(S2 / "rome_late_edit.html", "Paris"),
    "fig11_forced_strength": dict(html=S2 / "rome_full_strength.html", fn=forced_strength_summary,
                                  kwargs=dict(button=f"shared edit at L{EDIT}, read-out L{READ}")),
    "fig12_fewshot": fig12(S2 / "rome_fewshot_truth.html", "Paris"),
    "fig13_rome_edit_tokyo": fig10(S2 / "rome_late_edit_japan.html", "Tokyo"),
    "fig15_fewshot_tokyo": fig12(S2 / "rome_fewshot_truth_japan.html", "Tokyo"),
    "fig16_knockout_sweep": dict(html=S2 / "attention_knockout_sweep.html", fn=export_whole, kwargs={}),
    "fig17_knockout_sweep_all_context": dict(html=S2 / "ko_context" / "attention_knockout_sweep.html", fn=export_whole, kwargs={}),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(HERE / "figures"))
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(exist_ok=True)
    for key, spec in FIGURES.items():
        if a.only and not any(key.startswith(o) for o in a.only):
            continue
        if not Path(spec["html"]).exists():
            print(f"skip {key}: {spec['html']} not found")
            continue
        try:
            spec["fn"](load_html(spec["html"]), out=out_dir / f"{key}.png", **spec["kwargs"])
        except Exception as e:  # keep going; report at the end
            print(f"FAILED {key}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
