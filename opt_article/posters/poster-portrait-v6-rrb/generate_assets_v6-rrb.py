#!/usr/bin/env python3
"""Rebuild the six-method experimental charts for vertical poster v6-rrb.

Reads the audited standalone CSV snapshots in assets/ and writes to assets/v6-rrb/.
MuonUSign and MuonSign use the canonical recorded runs; the original four
methods retain their exact data and run/lr selection. Provenance and summary
metrics are in experiment_provenance_v6-rrb.json. PDF text is at least 20 pt before
layout scaling and at least 21 pt at .95 * 27.45 cm inclusion width.
No training or new simulations are run. This script updates experimental charts
only; generate_counterexamples_v6-rrb.py draws the three counterexamples.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import re
import subprocess
from collections import defaultdict

os.environ.setdefault("MPLCONFIGDIR", "/tmp/signmuon-poster-matplotlib-v6-rrb")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "assets"
OUTPUT = DATA / "v6-rrb"
PRINTED_WIDTH_CM = .95 * 27.45
INK = "#191B18"
STYLES = {
    "Muon": (INK, "--"),
    "SignMuon": ("#C72C48", "-"),
    "EF21-MuonUSign": ("#5D718B", "-."),
    "EF21-SignMuon": ("#C72C48", "-"),
    "MuonUSign": ("#252850", (0, (7, 2))),
    "MuonSign": ("#A7526D", (0, (6, 2, 1.5, 2))),
    "SignSGD": ("#7D8798", ":"),
}
ORDER = ["Muon", "SignMuon", "MuonUSign", "MuonSign", "EF21-MuonUSign", "SignSGD"]
MARKERS = {"Muon": "o", "SignMuon": "^", "MuonUSign": "v",
           "MuonSign": "D", "EF21-MuonUSign": "s", "SignSGD": "P"}
REPORT = {}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 20,
        "axes.labelsize": 21, "xtick.labelsize": 20, "ytick.labelsize": 20,
        "legend.fontsize": 20, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": "#ABB5C5",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 1.1, "grid.color": "#D6DCE6", "grid.alpha": .65,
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


def finish(fig, ax, filename, ncol=2, legend_anchor_y=1.015):
    ax.legend(loc="lower center", bbox_to_anchor=(.5, legend_anchor_y), ncol=ncol,
              frameon=False, handlelength=2.2, handletextpad=.5,
              columnspacing=1.2, labelcolor=INK)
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
        color, ls = STYLES[name]
        ax.fill_between(x, means - std, means + std, color=color, alpha=.08, linewidth=0)
        ax.plot(x, means, color=color, ls=ls,
                lw=3.1 if name == "EF21-MuonUSign" else 2.6, label=name,
                marker=MARKERS[name], markevery=(i * 2, 15), markersize=5,
                markerfacecolor="white", markeredgewidth=1.2)
    ax.set(xlim=(25, 75), ylim=(90, 95.2), xlabel="Epoch", ylabel="Test accuracy (%)")
    ax.set_xticks([25, 35, 45, 55, 65, 75])
    ax.set_yticks([90, 92, 94])
    finish(fig, ax, "cifar_accuracy")


def nanogpt():
    rows = list(csv.DictReader((DATA / "nanogpt_loss_data.csv").open()))
    fig, ax = base()
    # Add 1.60 cm to the printed plotting area at the unchanged 26.0775 cm
    # inclusion width. Keep text sizes, horizontal geometry, and physical
    # padding below the axes and between the axes and legend unchanged.
    extra_plot_height_in = 0.59455
    width_in, height_in = fig.get_size_inches()
    position = ax.get_position()
    axes_height_in = position.height * height_in
    fig.set_size_inches(width_in, height_in + extra_plot_height_in)
    ax.set_position([position.x0,
                     position.y0 * height_in / (height_in + extra_plot_height_in),
                     position.width,
                     (axes_height_in + extra_plot_height_in) / (height_in + extra_plot_height_in)])
    legend_anchor_y = 1 + .015 * axes_height_in / (axes_height_in + extra_plot_height_in)
    for i, name in enumerate(ORDER):
        pts = [(int(r["step"]), float(r["val_loss"])) for r in rows if r["method"] == name]
        x, y = np.array(pts).T
        color, ls = STYLES[name]
        ax.plot(x, y, color=color, ls=ls,
                lw=3.1 if name == "EF21-MuonUSign" else 2.6, label=name,
                marker=MARKERS[name], markevery=(i % 3, 3),
                markersize=6, markerfacecolor="white", markeredgewidth=1.4)
    # The uninformative initial loss (~10.8) is excluded explicitly from the view.
    # All recorded values remain in the CSV; no smoothing is applied.
    ax.set(xlim=(250, 2330), ylim=(3.2, 4.75), xlabel="Optimizer step", ylabel="Validation loss")
    ax.set_xticks([250, 750, 1250, 1750, 2330])
    ax.set_yticks([3.2, 3.6, 4.0, 4.4])
    finish(fig, ax, "nanogpt_loss", legend_anchor_y=legend_anchor_y)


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
