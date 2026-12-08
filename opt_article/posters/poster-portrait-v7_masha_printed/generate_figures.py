#!/usr/bin/env python3
"""Draw v7 figures from v6-pb's archived measurements, without new simulations.

Fixed physical canvases match their LaTeX inclusion widths: 27.45 cm for the
counterexamples and 0.95 * 27.45 cm for nanoGPT.
All labels are at least 21 PDF points. No smoothing, resampling, or shifted data.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/signmuon-v7-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.text import Text
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "assets"
OUT = DATA / "figures"
WIDTH = .95 * 27.45
COUNTER_WIDTH = 27.45
INK, PLUM, LAVENDER = "#191B18", "#593866", "#B8A5BB"
METHOD_STYLES = {
    "Muon": (INK, (0, (5, 2.4)), "o"),
    "SignMuon": (PLUM, "-", "^"),
    "MuonUSign": ("#956FA6", (0, (7, 2.4)), "v"),
    "MuonSign": ("#302035", (0, (5, 2, 1, 2)), "D"),
    "EF21-MuonUSign": ("#18A8B5", (0, (4, 1.8, 1, 1.8)), "s"),
    "EF21-MuonSign": ("#35466D", (0, (3, 1.6)), "x"),
    "EF21-SignMuon": ("#B54268", "-", "h"),
    "SignSGD": ("#484848", (0, (4, 2)), ">"),
}
SELECTION = {
    "a": ["Muon", "SignMuon", "MuonUSign", "MuonSign"],
    "b": ["Muon", "SignMuon", "MuonUSign", "MuonSign"],
    "c": ["Muon", "SignMuon", "MuonSign", "EF21-SignMuon", "EF21-MuonUSign"],
    "d": ["Muon", "SignMuon", "MuonSign", "EF21-SignMuon", "EF21-MuonUSign", "EF21-MuonSign"],
}
REPORT = {}


def setup():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 21,
        "axes.labelsize": 21, "axes.titlesize": 21,
        "xtick.labelsize": 21, "ytick.labelsize": 21, "legend.fontsize": 21,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
        "ytick.color": INK, "axes.edgecolor": LAVENDER,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .7, "grid.color": LAVENDER,
        "grid.alpha": .35, "grid.linewidth": .65,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
    })


def axes_at(fig, x, y, w, h):
    fw, fh = fig.get_size_inches() * 2.54
    ax = fig.add_axes([x / fw, y / fh, w / fw, h / fh])
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.tick_params(length=4, width=.7, pad=3)
    return ax


def line(ax, name, x, y, *, markers=False, offset=0, zoom=False):
    color, dash, marker = METHOD_STYLES[name]
    kwargs = {}
    if markers:
        kwargs = dict(marker=marker, markersize=4.8 if zoom else 5.6,
                      markevery=1 if zoom or name == "SignSGD" else (offset, 3),
                      markerfacecolor="white", markeredgewidth=1.1)
    return ax.plot(x, y, color=color, linestyle=dash, linewidth=1.8 if zoom else 2.1,
                   label=name, **kwargs)[0]


def finish(fig, filename, methods):
    fig.canvas.draw()
    visible = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text()]
    minimum = min(t.get_fontsize() for t in visible)
    assert minimum >= 21, (filename, minimum)
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    for label in visible:
        box = label.get_window_extent(renderer)
        assert (box.x0 >= bounds.x0 - 1 and box.y0 >= bounds.y0 - 1
                and box.x1 <= bounds.x1 + 1 and box.y1 <= bounds.y1 + 1), (
                    filename, "Clipped label", label.get_text(), tuple(box.bounds))
    # Fixed canvas: no bbox_inches='tight', so the font size is not rescaled.
    fig.savefig(OUT / f"{filename}.pdf")
    fig.savefig(OUT / f"{filename}.png", dpi=160)
    REPORT[filename] = {
        "printed_width_cm": float(fig.get_size_inches()[0] * 2.54),
        "printed_height_cm": float(fig.get_size_inches()[1] * 2.54),
        "minimum_font_pdf_pt": minimum,
        "minimum_font_px_at_96dpi": minimum * 96 / 72,
        "methods": methods,
    }
    plt.close(fig)


def counterexamples():
    values = defaultdict(list)
    with (DATA / "counterexamples_v6-pb_data.csv").open() as f:
        for r in csv.DictReader(f):
            values[(r["panel"], r["method"])].append((int(r["iteration"]), float(r["objective"])))
    with (DATA / "counterexamples_v6-pb_stationarity.csv").open() as f:
        for r in csv.DictReader(f):
            values[("d", r["method"])].append((int(r["iteration"]), float(r["gradient_norm"])))
    # Reallocate spare space around the upper legend to the surrounding text
    # margins. Keep the plot areas and all font sizes unchanged.
    height = 23.0
    fig = plt.figure(figsize=(COUNTER_WIDTH / 2.54, height / 2.54))
    positions = [(3.3, 13.6, 9.5, 4.8), (15.0, 13.6, 9.5, 4.8),
                 (3.3, 2.25, 9.5, 5.55), (16.3, 2.25, 8.2, 5.55)]
    titles = ["(a) Linear, 4 × 4", "(b) Linear, 5 × 5",
              "(c) Bounded below, 2 × 2", "(d) Convex, 8 × 8"]
    captions = ["SignMuon diverges", "MuonSign, MuonUSign diverge",
                "EF21-SignMuon diverges", "EF21-SignMuon nonstationary"]
    axes = []
    for (panel, names), pos, title, caption in zip(SELECTION.items(), positions, titles, captions):
        ax = axes_at(fig, *pos)
        axes.append(ax)
        for name in names:
            series = sorted(values[(panel, name)])
            x, y = np.array(series).T
            expected = 121 if panel == "d" else 60
            assert np.array_equal(x, np.arange(expected)), (panel, name)
            assert np.isfinite(y).all()
            line(ax, name, x, y)
        # Some trajectories coincide. Put distinct markers at different recorded
        # iterations above every line; never offset or alter the measured values.
        stride = 40 if panel == "d" else 20
        for i, name in enumerate(names):
            x, y = np.array(sorted(values[(panel, name)])).T
            color, _, marker = METHOD_STYLES[name]
            ax.plot(x, y, linestyle="none", color=color, marker=marker,
                    markevery=(2 + 3*i, stride), markersize=4.8,
                    markerfacecolor="white", markeredgewidth=1.0, zorder=5)
        xmax = 120 if panel == "d" else 60
        ax.set_xlim(0, xmax)
        ax.set_xticks([0, xmax // 2, xmax])
        ax.axhline(0, color=LAVENDER, linewidth=.7, zorder=0)
        title_y = 21.95 if panel in ("a", "b") else 11.3
        heading_x = positions[1][0] if panel == "d" else pos[0]
        fig.text(heading_x / COUNTER_WIDTH, title_y / height,
                 title, color=PLUM, weight="bold", va="bottom")
        fig.text(heading_x / COUNTER_WIDTH, (title_y - .95) / height,
                 caption, color=PLUM, va="bottom")
    axes[0].set(ylim=(-222, 35), yticks=[-200, -100, 0])
    axes[1].set(ylim=(-40, 28), yticks=[-30, 0, 20])
    axes[2].set(ylim=(-1.1, 6.7), yticks=[0, 3, 6])
    axes[3].set(ylim=(-.05, 1.25), yticks=[0, .5, 1])
    axes[3].set_yticklabels(["0", "0.5", "1"])
    axes[3].set_ylabel("Gradient norm", va="center", ha="center")
    # Keep (c) aligned with (a). Shorten (d) from its left edge and put the
    # label close to (d), with a fixed clear gap before its tick numerals.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    gap_left = axes[2].get_window_extent(renderer).x1
    gap_right = min(t.get_window_extent(renderer).x0 for t in axes[3].get_yticklabels())
    label_width = axes[3].yaxis.label.get_window_extent(renderer).width
    clearance = fig.dpi * .28 / 2.54
    label_center = gap_right - clearance - label_width / 2
    assert label_center - label_width / 2 > gap_left + clearance
    label_x = fig.transFigure.inverted().transform((label_center, 0))[0]
    axes[3].yaxis.set_label_coords(label_x, (positions[3][1] + positions[3][3] / 2) / height,
                                  transform=fig.transFigure)
    # One shared legend for each row, with the same method encodings throughout.
    row_centers = [(positions[i][0] + positions[i+1][0] + positions[i+1][2]) / 2 / COUNTER_WIDTH
                   for i in (0, 2)]
    for (ax, y, columns), row_center in zip([(axes[0], 19.7, 2), (axes[3], 9.05, 3)], row_centers):
        _, labels = ax.get_legend_handles_labels()
        handles = [Line2D([], [], color=METHOD_STYLES[name][0],
                          linestyle=METHOD_STYLES[name][1], marker=METHOD_STYLES[name][2],
                          linewidth=2.1, markersize=4.8, markerfacecolor="white",
                          markeredgewidth=1.0) for name in labels]
        fig.legend(handles, labels, loc="center", bbox_to_anchor=(row_center, y / height),
                   ncol=columns, frameon=False, handlelength=1.3, handletextpad=.3,
                   columnspacing=.8, labelspacing=.3, borderpad=0)
    fig.text(.026, .46, "Objective value", rotation=90, va="center", ha="center")
    fig.text(row_centers[1], .012, "Iteration", va="bottom", ha="center")
    finish(fig, "counterexamples", SELECTION)


def nanogpt():
    values = defaultdict(list)
    with (DATA / "nanogpt_loss_data.csv").open() as f:
        for r in csv.DictReader(f):
            values[r["method"]].append((int(r["step"]), float(r["val_loss"])))
    assert set(values) == set(METHOD_STYLES)
    height = 14.0
    fig = plt.figure(figsize=(WIDTH / 2.54, height / 2.54))
    ax = axes_at(fig, 2.8, 2.0, WIDTH - 4.2, 8.4)
    handles = {}
    for i, name in enumerate(METHOD_STYLES):
        x, y = np.array(sorted(values[name])).T
        assert len(np.unique(x)) == len(x) and np.isfinite(y).all()
        handles[name] = line(ax, name, x, y, markers=True, offset=i % 3)
    # Start at step 250 as in Maria's original plot (initial loss is ~10.8).
    ax.set(xlim=(250, 2400), ylim=(3.1, 4.75), ylabel="Validation loss", xlabel="Optimizer step")
    ax.set_xticks([250, 750, 1250, 1750, 2330])
    ax.set_yticks([3.2, 3.6, 4.0, 4.4])
    ax.xaxis.labelpad = 6
    ax.yaxis.labelpad = 8
    legend_rows = [["Muon", "SignMuon", "MuonUSign"],
                   ["MuonSign", "EF21-MuonUSign", "EF21-MuonSign"],
                   ["EF21-SignMuon", "SignSGD"]]
    for i, row in enumerate(legend_rows):
        fig.legend([handles[n] for n in row], row,
                   ncol=len(row), loc="upper center", bbox_to_anchor=(.53, .985 - .072 * i),
                   frameon=False, handlelength=1.35, handletextpad=.3,
                   columnspacing=.9, borderpad=0)
    # Preserve the original inset size and position. Zoom into the last two
    # recorded checkpoints, keeping all eight methods within the vertical limits.
    x0, x1, y0, y1 = 2250, 2330, 3.275, 3.425
    zoom = ax.inset_axes([.57, .535, .405, .405])
    zoom.set_facecolor("white")
    zoom.set(xlim=(x0, x1), ylim=(y0, y1))
    zoom.set_xticks([x0, x1])
    zoom.set_yticks([3.3, 3.4])
    for label in zoom.get_xticklabels():
        label.set_bbox(dict(facecolor="white", edgecolor="none", pad=.25))
    zoom.tick_params(length=3, width=.7, pad=3)
    zoom.grid(axis="y")
    zoom.set_axisbelow(True)
    for spine in zoom.spines.values():
        spine.set(visible=True, color=LAVENDER, linewidth=1.0, zorder=10)
    for index, name in enumerate(METHOD_STYLES):
        x, y = np.array(sorted(values[name])).T
        within = (x >= x0) & (x <= x1)
        assert ((y[within] >= y0) & (y[within] <= y1)).all(), name
        line(zoom, name, x[within], y[within], zoom=True)
        color, _, marker = METHOD_STYLES[name]
        offset = (index + 1) / (len(METHOD_STYLES) + 1)
        marker_steps = x0 + (x1 - x0) * (np.array([0, 1]) + offset) / 2
        zoom.plot(marker_steps, np.interp(marker_steps, x[within], y[within]),
                  linestyle="none", marker=marker, markersize=6, color=color,
                  markerfacecolor="white", markeredgewidth=1.2, zorder=5)
    ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False,
                           edgecolor=LAVENDER, linewidth=1.1, clip_on=False, zorder=6))
    for corner, target in [((0, 0), (x0, y1)), ((1, 0), (x1, y1))]:
        fig.add_artist(ConnectionPatch(corner, target,
                       coordsA=zoom.transAxes, coordsB=ax.transData,
                       color=LAVENDER, linewidth=.8, zorder=1))
    finish(fig, "nanogpt_loss", list(METHOD_STYLES))
    REPORT["nanogpt_loss"]["zoom"] = {"xlim": [x0, x1], "ylim": [y0, y1],
                                      "width_cm": (WIDTH - 4.2) * .405,
                                      "height_cm": 8.4 * .405}


if __name__ == "__main__":
    setup()
    counterexamples()
    nanogpt()
    REPORT["palette"] = {n: s[0] for n, s in METHOD_STYLES.items()}
    REPORT["source_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in DATA.glob("*.csv")
    }
    (OUT / "figure_report.json").write_text(json.dumps(REPORT, indent=2) + "\n")
    print(json.dumps(REPORT, indent=2))
