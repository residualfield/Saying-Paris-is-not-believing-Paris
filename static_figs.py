"""Static (PNG) versions of the interactive plotly figures, for the LessWrong post.

Works on a plotly figure *dict*, which you can get two ways:
  - from a saved HTML file:      fig = load_html("truth_vs_output.html")
  - directly in your own script: fig = my_plotly_figure.to_dict()

Main entry points:
  export_whole(fig, out, button=None)    the whole figure, optionally after choosing a dropdown option
  build_subset(fig, panels=[...], ...)   a new figure made of some panels of the original
  patching_two_panels(fig, out)          Figure 2 (resid_post + attention step)
  forced_strength_summary(fig, out)      Figure 11 (forced-strength control)

Panels are named by their axis suffix: "" for the first panel (x / y), "2" for x2 / y2, etc.
`list_panels(fig)` prints which traces sit on which panel, and `list_buttons(fig)` the dropdown options.

Image export needs kaleido:
  - plotly 5.x: pip install "plotly<6" "kaleido==0.2.1"   (kaleido bundles its own Chromium)
  - plotly 6.x: pip install "kaleido>=1" and a Chrome/Chromium install (`plotly_get_chrome` can fetch one)
"""
from __future__ import annotations

import base64
import copy
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

SCALE = 1.5  # PNG resolution multiplier

# Axis properties copied from the original panels (layout-specific ones such as domain/anchor are not).
AXIS_KEEP = {"title", "range", "type", "tickformat", "dtick", "tickvals", "ticktext", "autorange",
             "showgrid", "zeroline", "tickangle", "categoryorder", "categoryarray"}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def decode(obj):
    """Plotly 6 stores arrays as typed arrays {'dtype', 'bdata', 'shape'}; turn them back into lists."""
    if isinstance(obj, dict):
        if "bdata" in obj and "dtype" in obj:
            arr = np.frombuffer(base64.b64decode(obj["bdata"]), dtype=np.dtype(obj["dtype"]))
            if "shape" in obj:
                shape = obj["shape"]
                shape = [int(s) for s in shape.split(",")] if isinstance(shape, str) else shape
                arr = arr.reshape(shape)
            return arr.tolist()
        return {k: decode(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [decode(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def load_html(path: str | Path) -> dict:
    """Read the figure (data + layout) back out of an HTML file written by fig.write_html."""
    s = Path(path).read_text(encoding="utf-8")
    dec = json.JSONDecoder()
    i = s.rfind("Plotly.newPlot(")
    if i < 0:
        raise ValueError(f"no Plotly.newPlot call in {path}")
    j = i + len("Plotly.newPlot(")

    def skip(j):
        while s[j].isspace() or s[j] == ",":
            j += 1
        return j

    _, j = dec.raw_decode(s, skip(j))       # the div id
    data, j = dec.raw_decode(s, skip(j))
    layout, j = dec.raw_decode(s, skip(j))
    return decode({"data": data, "layout": layout})


def as_dict(fig) -> dict:
    """Accept a go.Figure or a figure dict; return a decoded deep copy of the dict."""
    if isinstance(fig, go.Figure):
        fig = fig.to_dict()
    return decode(copy.deepcopy(fig))


# ---------------------------------------------------------------------------
# Inspection helpers
# ---------------------------------------------------------------------------
def list_panels(fig) -> None:
    fig = as_dict(fig)
    titles = [a.get("text", "") for a in fig["layout"].get("annotations", [])]
    print("annotations (usually subplot titles, in order):")
    for k, t in enumerate(titles):
        print(f"  {k}: {t[:90]}")
    panels: dict[str, list] = {}
    for i, t in enumerate(fig["data"]):
        suffix = t.get("xaxis", "x")[1:]
        panels.setdefault(suffix, []).append((i, t["type"], t.get("name"), t.get("visible", True)))
    for suffix, traces in panels.items():
        print(f"panel '{suffix}': {traces[:6]}{' ...' if len(traces) > 6 else ''}")


def list_buttons(fig) -> None:
    fig = as_dict(fig)
    for k, menu in enumerate(fig["layout"].get("updatemenus", [])):
        print(f"menu {k}:", [b.get("label") for b in menu.get("buttons", [])])


def apply_button(fig: dict, label: str) -> dict:
    """Apply a dropdown button ('update' / 'restyle' / 'relayout') as if it had been clicked."""
    for menu in fig["layout"].get("updatemenus", []):
        for b in menu.get("buttons", []):
            if b.get("label") != label:
                continue
            method, args = b["method"], b["args"]
            restyle = args[0] if method in ("update", "restyle") else {}
            relayout = args[1] if method == "update" and len(args) > 1 else (args[0] if method == "relayout" else {})
            idx = args[2] if method == "restyle" and len(args) > 2 else None
            targets = idx if idx is not None else list(range(len(fig["data"])))
            for key, val in (restyle or {}).items():
                for k, ti in enumerate(targets):
                    v = val[k % len(val)] if isinstance(val, list) else val
                    _set_path(fig["data"][ti], key, v)
            for key, val in (relayout or {}).items():
                _set_path(fig["layout"], key, val)
            return fig
    raise KeyError(f"no dropdown option {label!r}")


def _set_path(obj: dict, dotted: str, value) -> None:
    parts = dotted.split(".")
    for p in parts[:-1]:
        obj = obj.setdefault(p, {})
    obj[parts[-1]] = value


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def export_whole(fig, out: str | Path, button: str | None = None, width=None, height=None) -> None:
    """The whole figure as a PNG (dropdowns removed after applying `button`)."""
    fig = as_dict(fig)
    if button:
        apply_button(fig, button)
    fig["layout"].pop("updatemenus", None)
    f = go.Figure(fig)
    f.write_image(str(out), width=width or fig["layout"].get("width"),
                  height=height or fig["layout"].get("height"), scale=SCALE)
    print("saved", out)


def _pick(option, k):
    """Option given for all panels, or as {panel index: value}."""
    return option.get(k) if isinstance(option, dict) else option


def build_subset(fig, panels: list[str], rows: int, cols: int, titles: list[str], title: str, out,
                 width=1600, height=700, button: str | None = None, text: str | None = None,
                 vspace=0.14, hspace=0.07, drop_rows=(), xtitle=None, ytitle=None, xrange=None, yrange=None,
                 zero_x=False, hline=None, force_legend=False, colorbar_each=False,
                 x_dtick=None) -> go.Figure:
    """
    New figure made of some panels of `fig`, laid out in a rows x cols grid (row by row).

    panels:      axis suffixes of the source panels, e.g. ["12", "16"]
    text:        heatmap cell labels: None = keep, "none" = remove, or a texttemplate like "%{z:.2f}"
    drop_rows:   heatmap rows (y labels) to remove, e.g. ("L19", "L20")
    xrange, yrange: [lo, hi] for every panel, or {panel index: [lo, hi]}
    hline:       {panel index: (y, label)} dashed horizontal reference line
    zero_x:      vertical line at x = 0 on every panel
    force_legend: show the legend even where the source hid it
    colorbar_each: one colour bar per panel (for stacked panels with different colour scales);
                 default is one colour bar for the whole figure
    x_dtick:     the same x tick spacing on every panel
    """
    fig = as_dict(fig)
    if button:
        apply_button(fig, button)
    layout = fig["layout"]
    new = make_subplots(rows=rows, cols=cols, subplot_titles=titles, vertical_spacing=vspace,
                        horizontal_spacing=hspace)
    seen_names, scale_shown = set(), False
    for k, suffix in enumerate(panels):
        r, c = k // cols + 1, k % cols + 1
        for t in fig["data"]:
            if t.get("xaxis", "x") != f"x{suffix}" or t.get("yaxis", "y") != f"y{suffix}":
                continue
            if t.get("visible", True) is False or t["type"] == "table":
                continue
            t = copy.deepcopy(t)
            t.pop("xaxis", None)
            t.pop("yaxis", None)
            if t["type"] == "heatmap":
                if drop_rows:
                    keep = [i for i, y in enumerate(t["y"]) if y not in drop_rows]
                    t["y"] = [t["y"][i] for i in keep]
                    t["z"] = [t["z"][i] for i in keep]
                    if isinstance(t.get("text"), list):
                        t["text"] = [t["text"][i] for i in keep]
                if text == "none":
                    t.pop("texttemplate", None)
                    t.pop("text", None)
                elif text:
                    t["texttemplate"] = text
                    t.pop("text", None)
                    t["textfont"] = {"size": 11}
                if colorbar_each:                          # one bar per panel, beside its row
                    t["showscale"] = True
                    t.setdefault("colorbar", {}).update(len=0.8 / rows, y=1 - (r - 0.5) / rows, yanchor="middle")
                else:                                      # one colour bar for the figure
                    t["showscale"] = not scale_shown
                    scale_shown = True
                    t.setdefault("colorbar", {})["len"] = 0.8
            name = t.get("name")
            if name:
                t["showlegend"] = name not in seen_names and (force_legend or t.get("showlegend", True) is not False)
                seen_names.add(name)
            new.add_trace(go.Figure(data=[t]).data[0], row=r, col=c)

        for ax in ("x", "y"):
            upd = {key: v for key, v in layout.get(f"{ax}axis{suffix}", {}).items() if key in AXIS_KEEP}
            upd["showticklabels"] = True                  # source panels often hide them
            rng = _pick(xrange if ax == "x" else yrange, k)
            if rng:
                upd["range"] = rng
            if ax == "x" and x_dtick:
                upd["dtick"] = x_dtick
            if ax == "x" and xtitle:
                upd["title"] = {"text": xtitle}
            if ax == "y" and ytitle and c == 1:
                upd["title"] = {"text": ytitle}
            (new.update_xaxes if ax == "x" else new.update_yaxes)(**upd, row=r, col=c)

        if hline and k in hline:
            new.add_hline(y=hline[k][0], line=dict(color="#888", width=1, dash="dash"),
                          annotation_text=hline[k][1], annotation_position="top left", row=r, col=c)
        if zero_x:
            new.add_vline(x=0, line=dict(color="#888", width=1), row=r, col=c)

        # reference lines (e.g. "patched layer" verticals) drawn as shapes on this panel
        n = (r - 1) * cols + c
        for s in layout.get("shapes", []):
            xref, yref = s.get("xref", "").split(" ")[0], s.get("yref", "").split(" ")[0]
            if xref == f"x{suffix}" and yref == f"y{suffix}":
                s2 = copy.deepcopy(s)
                s2["xref"] = s["xref"].replace(f"x{suffix}", f"x{'' if n == 1 else n}")
                s2["yref"] = s["yref"].replace(f"y{suffix}", f"y{'' if n == 1 else n}")
                new.add_shape(s2)

    new.update_layout(title=title, template="plotly_white", width=width, height=height,
                      legend=dict(orientation="h", y=-0.12), font=dict(size=13),
                      margin=dict(l=90, r=40, t=110, b=90))
    new.update_annotations(font_size=14)
    new.write_image(str(out), scale=SCALE)
    print("saved", out)
    return new


# ---------------------------------------------------------------------------
# Two figures that are rebuilt rather than subset
# ---------------------------------------------------------------------------
def patching_two_panels(fig, out) -> go.Figure:
    """Figure 2: resid_post patched (trace 2) and the attention step (trace 3) of clean_corrupted_resid_stages."""
    fig = as_dict(fig)
    post, attn = fig["data"][2], fig["data"][3]
    new = make_subplots(rows=2, cols=1, vertical_spacing=0.16,
                        subplot_titles=["Residual stream patched after layer L (resid_post)",
                                        "Contribution of layer L's attention at that position (resid_mid − resid_pre)"])
    for row, tr in ((1, post), (2, attn)):
        new.add_trace(go.Heatmap(x=tr["x"], y=tr["y"], z=tr["z"], zmin=-1, zmax=1, colorscale=tr["colorscale"],
                                 texttemplate="%{z:.2f}", textfont=dict(size=10), showscale=(row == 1),
                                 colorbar=dict(title="norm. LD", len=0.9)), row=row, col=1)
        new.update_xaxes(dtick=2, row=row, col=1)
    new.update_xaxes(title_text="Layer L", row=2, col=1)
    new.update_layout(title=("Source country's residual patched into the destination run, 151 pairs "
                             "(1 = output switches fully to the source capital)"),
                      template="plotly_white", width=1700, height=720, margin=dict(l=170, r=60, t=110, b=70))
    new.write_image(str(out), scale=SCALE)
    print("saved", out)
    return new


def forced_strength_summary(fig, out, button="per-country edit at L32, read-out L33",
                            forcing="all tokens", target="Paris") -> go.Figure:
    """
    Figure 11: mean truth score per statement type against forced strength (trained λ solid, random dotted),
    plus the Paris − wrong-capital gap. Reads the bottom-row panels of rome_full_strength (x4 / x5 / x6).
    `forcing` is the trace-name prefix: '"."', 'capital + "."' or 'all tokens'.
    `target` is the edit's target capital (only used in labels), e.g. "Tokyo" for rome_full_strength_japan.html.
    """
    fig = as_dict(fig)
    apply_button(fig, button)
    visible = [t for t in fig["data"] if t.get("visible", True) is not False]

    def series(axis: str, name: str):
        (t,) = [t for t in visible if t.get("xaxis") == axis and t.get("name") == name]
        return t["y"], t["x"]

    trained, random_ = f"{forcing} (trained λ)", f"{forcing} (random, same norm)"
    groups = [("x4", f"“X is {target}.”", "#7b3fc4"), ("x5", "“X is ⟨its capital⟩.”", "#257de0"),
              ("x6", "“X is ⟨a wrong capital⟩.”", "#9aa0a6")]
    new = make_subplots(rows=1, cols=2, column_widths=[0.62, 0.38], horizontal_spacing=0.1,
                        subplot_titles=["Mean truth score at “.”", f"Gap: “X is {target}.” − wrong capital"])
    for axis, label, colour in groups:
        y, x = series(axis, trained)
        yr, _ = series(axis, random_)
        new.add_trace(go.Scatter(x=x, y=y, name=label + ", edit forced", mode="lines+markers",
                                 line=dict(color=colour, width=2.5)), row=1, col=1)
        new.add_trace(go.Scatter(x=x, y=yr, name=label + ", random vector", mode="lines+markers",
                                 line=dict(color=colour, width=1.5, dash="dot"), marker=dict(size=5)), row=1, col=1)
    p, x = series("x4", trained)
    w, _ = series("x6", trained)
    pr, _ = series("x4", random_)
    wr, _ = series("x6", random_)
    new.add_trace(go.Scatter(x=x, y=[a - b for a, b in zip(p, w)], name="gap, edit forced", mode="lines+markers",
                             line=dict(color="#3c4043", width=2.5)), row=1, col=2)
    new.add_trace(go.Scatter(x=x, y=[a - b for a, b in zip(pr, wr)], name="gap, random vector",
                             mode="lines+markers", line=dict(color="#3c4043", width=1.5, dash="dot")), row=1, col=2)
    new.add_hline(y=0, line=dict(color="#888", width=1, dash="dash"), annotation_text="judged true above 0",
                  annotation_position="top left", row=1, col=1)
    for c in (1, 2):
        new.update_xaxes(type="log", tickvals=x, ticktext=[str(v) for v in x],
                         title_text=f"Forced strength on {forcing} (1 = as at “ is”)", row=1, col=c)
    new.update_yaxes(range=[-0.85, 0.65], title_text="truth score (+0.5 true mean, −0.5 false mean)", row=1, col=1)
    new.update_yaxes(range=[-0.4, 0.1], row=1, col=2)
    new.update_layout(title=f"Forcing the edit onto the reading side ({button})", template="plotly_white",
                      width=1600, height=620, font=dict(size=13), legend=dict(orientation="h", y=-0.22),
                      margin=dict(l=90, r=40, t=100, b=150))
    new.update_annotations(font_size=14)
    new.write_image(str(out), scale=SCALE)
    print("saved", out)
    return new
