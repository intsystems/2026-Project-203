#!/usr/bin/env python3
"""Rebuild the experimental charts for vertical poster v6-pb.

Reads the audited standalone CSV snapshots in assets/ and writes to assets/v6-pb/.
All methods use their archived runs. The NanoGPT EF21-MuonSign curve
evaluates the client model W. Provenance and summary
metrics are in experiment_provenance_v6-pb.json. PDF text is at least 20 pt before
layout scaling and at least 21 pt at .95 * 27.45 cm inclusion width.
No training or new simulations are run. This script updates experimental charts
only; generate_counterexamples_v6-pb.py draws the four counterexamples.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import re
import subprocess
from collections import defaultdict

os.environ.setdefault("MPLCONFIGDIR", "/tmp/signmuon-poster-matplotlib-v6-pb")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.text import Text
import numpy as np

from poster_plot_styles import METHOD_STYLES

HERE = Path(__file__).resolve().parent
DATA = HERE / "assets"
OUTPUT = DATA / "v6-pb"
PRINTED_WIDTH_CM = .95 * 27.45
INK = "#191B18"
ZOOM_EDGE = "#736A78"
ORDER = ["Muon", "SignMuon", "MuonUSign", "MuonSign", "EF21-MuonUSign", "SignSGD",
         "EF21-MuonSign", "EF21-SignMuon"]
LEGEND_ORDER = ["Muon", "SignMuon", "MuonUSign",
                "EF21-SignMuon", "EF21-MuonUSign", "EF21-MuonSign",
                "MuonSign", "SignSGD"]
REPORT = {}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 20,
        "axes.labelsize": 21, "xtick.labelsize": 20, "ytick.labelsize": 20,
        "legend.fontsize": 20, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": "#B8A5BB",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 1.1, "grid.color": "#DDD6CC", "grid.alpha": .65,
        "grid.linewidth": .8, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })


def base(height=4.1):
    fig, ax = plt.subplots(figsize=(10, height))
    fig.subplots_adjust(left=.115, right=.95, bottom=.205, top=.755)
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=5, width=1.1)
    return fig, ax


def finish(fig, ax, filename, *, legend_figure_y=None):
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    legend, anchor = ((ax.legend, (.5, 1.015)) if legend_figure_y is None
                      else (fig.legend, (.5325, legend_figure_y)))
    legend_spacing = {} if legend_figure_y is None else {"labelspacing": .30, "borderpad": .30}
    legend([by_label[label] for label in LEGEND_ORDER], LEGEND_ORDER,
           loc="lower center", bbox_to_anchor=anchor, ncol=3,
           frameon=False, handlelength=2.2, handletextpad=.5,
           columnspacing=1.2, labelcolor=INK, **legend_spacing)
    fig.canvas.draw()
    texts = [text for text in fig.findobj(Text)
             if text.get_visible() and text.get_text().strip()]
    minimum = min(text.get_fontsize() for text in texts)
    assert minimum >= 20, (filename, minimum)
    assert all(matplotlib.colors.to_hex(text.get_color()).upper() == INK for text in texts)
    for extension, kwargs in [("pdf", {}), ("png", {"dpi": 150})]:
        fig.savefig(OUTPUT / (filename + "." + extension),
                    bbox_inches="tight", pad_inches=.04, **kwargs)
    info = subprocess.check_output(["pdfinfo", str(OUTPUT / (filename + ".pdf"))], text=True)
    match = re.search(r"Page size:\s+([0-9.]+) x ([0-9.]+) pts", info)
    width_pt, height_pt = map(float, match.groups())
    printed_width_pt = PRINTED_WIDTH_CM / 2.54 * 72.0
    scale = printed_width_pt / width_pt
    printed_minimum = minimum * scale
    assert printed_minimum >= 21.0, (filename, printed_minimum)
    REPORT[filename] = {
        "pdf_width_pt": width_pt, "pdf_height_pt": height_pt,
        "aspect_ratio": width_pt / height_pt,
        "source_minimum_font_pt": minimum,
        "printed_width_cm": PRINTED_WIDTH_CM,
        "printed_height_cm": PRINTED_WIDTH_CM * height_pt / width_pt,
        "printed_minimum_font_pt": printed_minimum,
        "printed_minimum_font_px_at_96dpi": printed_minimum / 72.0 * 96.0,
        "text_color": INK,
    }
    plt.close(fig)


def cifar():
    rows = list(csv.DictReader((DATA / "cifar_accuracy_data.csv").open()))
    fig, ax = base()
    for i, name in enumerate(ORDER):
        epochs = defaultdict(list)
        for row in rows:
            if row["method"] == name:
                epochs[int(row["epoch"])].append(float(row["test_acc"]))
        x = np.array(sorted(t for t in epochs if t >= 25))
        means = np.array([np.mean(epochs[t]) for t in x])
        std = np.array([np.std(epochs[t], ddof=1) for t in x])
        assert all(len(epochs[t]) == 3 for t in x)
        color, ls, marker = METHOD_STYLES[name]
        ax.fill_between(x, means - std, means + std, color=color, alpha=.08, linewidth=0)
        ax.plot(x, means, color=color, ls=ls,
                lw=3.1 if name.startswith("EF21-") else 2.6, label=name,
                marker=marker, markevery=(i * 2, 15),
                markersize=7 if name == "EF21-MuonSign" else 5,
                markerfacecolor="white", markeredgewidth=1.2)
    ax.set(xlim=(25, 75), ylim=(90, 95.2), xlabel="Epoch", ylabel="Test accuracy (%)")
    ax.set_xticks([25, 35, 45, 55, 65, 75])
    ax.set_yticks([90, 92, 94])
    finish(fig, ax, "cifar_accuracy")


def nanogpt_zoom(zoom, series, steps, losses):
    zoom.set(xlim=steps, ylim=losses)
    zoom.set_xticks([steps[0], 2000, steps[1]])
    zoom.set_yticks([3.3, 3.4, 3.5])
    for spine in zoom.spines.values():
        spine.set(visible=True, color=ZOOM_EDGE, linewidth=1.0)

    # Stagger markers at measured checkpoints so the nearly identical curves
    # remain identifiable without shifting or resampling the data.
    checkpoints = {"Muon": 2000, "SignMuon": 2250, "MuonUSign": 2330,
                   "MuonSign": 1750, "EF21-MuonUSign": 2000,
                   "SignSGD": 2000, "EF21-MuonSign": 2250, "EF21-SignMuon": 1750}
    for name, (x, y) in series.items():
        color, ls, marker = METHOD_STYLES[name]
        zoom.plot(x, y, color=color, ls=ls, lw=1.9)
        mark = x == checkpoints[name]
        zoom.plot(x[mark], y[mark], ls="none", color=color, marker=marker,
                  markersize=6.5 if name == "EF21-MuonSign" else 5.2,
                  markerfacecolor="white", markeredgewidth=1.1, clip_on=False, zorder=4)


def nanogpt():
    rows = list(csv.DictReader((DATA / "nanogpt_loss_data.csv").open()))
    # Solve for square axes, keeping the outer whitespace in physical units.
    width_in, left, right, wspace = 10, .115, .95, .32
    plot_height_in = width_in * (right - left) / (2 + wspace)
    bottom_in = .936
    top_in = bottom_in + plot_height_in
    height_in = top_in + .9
    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(width_in, height_in))
    fig.subplots_adjust(left=left, right=right, bottom=bottom_in / height_in,
                        top=top_in / height_in, wspace=wspace)
    fig.supxlabel("Optimizer step", x=.5325, y=.195 / height_in, fontsize=21, color=INK)
    for panel in (ax, zoom):
        panel.grid(axis="y", zorder=0)
        panel.set_axisbelow(True)
        panel.tick_params(length=5, width=1.1)
    zoom_steps = (1750, 2330)
    zoom_losses = (3.265, 3.525)
    # As in the article, a matching frame identifies the zoom window without
    # drawing connectors over the curves.
    ax.add_patch(Rectangle((zoom_steps[0], zoom_losses[0]), zoom_steps[1] - zoom_steps[0],
                           zoom_losses[1] - zoom_losses[0], facecolor="#F5F0F5",
                           edgecolor=ZOOM_EDGE, linewidth=1.0, clip_on=False, zorder=1))
    # The low-loss curves overlap closely. Give them disjoint marker checkpoints.
    marker_steps = {"Muon": (500, 1500, 2250), "SignMuon": (250, 1250),
                    "MuonUSign": (1000, 2000), "EF21-SignMuon": (750, 1750, 2330)}
    series = {}
    for i, name in enumerate(ORDER):
        pts = [(int(r["step"]), float(r["val_loss"])) for r in rows if r["method"] == name]
        x, y = np.array(pts).T
        series[name] = (x, y)
        color, ls, marker = METHOD_STYLES[name]
        ef21_client = name == "EF21-MuonSign"
        markevery = (2 if ef21_client else i % 3, 3)
        if name in marker_steps:
            markevery = np.flatnonzero(np.isin(x, marker_steps[name])).tolist()
        ax.plot(x, y, color=color, ls=ls,
                lw=3.1 if name.startswith("EF21-") else 2.6, label=name,
                marker=marker, markevery=markevery,
                markersize=8 if ef21_client else 6, markerfacecolor="white", markeredgewidth=1.4)
    # The uninformative initial loss (~10.8) is excluded explicitly from the view.
    # All recorded values remain in the CSV; no smoothing is applied.
    ax.set(xlim=(250, 2330), ylim=(3.2, 4.75), ylabel="Validation loss")
    ax.set_xticks([250, 1000, *zoom_steps])
    ax.set_yticks([3.2, 3.6, 4.0, 4.4])
    nanogpt_zoom(zoom, series, zoom_steps, zoom_losses)
    finish(fig, ax, "nanogpt_loss", legend_figure_y=(top_in + .075) / height_in)


def main():
    OUTPUT.mkdir(exist_ok=True)
    style()
    cifar()
    nanogpt()
    report_path = OUTPUT / "font_size_report.json"
    previous_report = json.loads(report_path.read_text()) if report_path.exists() else {}
    previous_report.update(REPORT)
    report_path.write_text(json.dumps(previous_report, indent=2) + "\n")
    print(json.dumps(REPORT, indent=2))


if __name__ == "__main__":
    main()
