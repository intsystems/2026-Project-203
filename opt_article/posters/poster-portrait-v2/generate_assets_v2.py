#!/usr/bin/env python3
"""Rebuild the larger-type vertical-v2 charts, preserving all v1 artifacts.

Reads the audited CSV snapshots in assets/ and writes only to assets/v2/.
Plots retain the v1 data, selected methods, windows, and aggregation. PDF text
is at least 20 pt before layout scaling; the generated size report verifies the
minimum after inclusion at 26.0 cm. No training or new simulations are run.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import re
import subprocess
from collections import defaultdict

os.environ.setdefault("MPLCONFIGDIR", "/tmp/signmuon-poster-matplotlib-v2")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "assets"
OUTPUT = DATA / "v2"
INK = "#191B18"
STYLES = {
    "Muon": (INK, "--"),
    "SignMuon": ("#593866", "-"),
    "EF21-MuonUSign": ("#1AA8B5", "-."),
    "EF21-SignMuon": ("#956FA6", "-"),
    "SignSGD": ("#956FA6", ":"),
}
ORDER = ["Muon", "SignMuon", "EF21-MuonUSign", "SignSGD"]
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


def base(height=3.6):
    fig, ax = plt.subplots(figsize=(10, height))
    fig.subplots_adjust(left=.115, right=.95, bottom=.205, top=.755)
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=5, width=1.1)
    return fig, ax


def finish(fig, ax, filename, ncol=2):
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.015), ncol=ncol,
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
    printed_width_pt = 26.0 / 2.54 * 72.0
    scale = printed_width_pt / width_pt
    printed_minimum = minimum * scale
    assert printed_minimum >= 19.5, (filename, printed_minimum)
    REPORT[filename] = {
        "pdf_width_pt": width_pt, "pdf_height_pt": height_pt,
        "aspect_ratio": width_pt / height_pt,
        "source_minimum_font_pt": minimum,
        "printed_width_cm": 26.0,
        "printed_height_cm": 26.0 * height_pt / width_pt,
        "printed_minimum_font_pt": printed_minimum,
        "printed_minimum_font_px_at_96dpi": printed_minimum / 72.0 * 96.0,
        "text_color": INK,
    }
    plt.close(fig)


def cifar():
    rows = list(csv.DictReader((DATA / "cifar_accuracy_data.csv").open()))
    fig, ax = base()
    for name in ORDER:
        epochs = defaultdict(list)
        for row in rows:
            if row["method"] == name:
                epochs[int(row["epoch"])].append(float(row["test_acc"]))
        x = np.array(sorted(t for t in epochs if t >= 25))
        means = np.array([np.mean(epochs[t]) for t in x])
        std = np.array([np.std(epochs[t], ddof=1) for t in x])
        assert all(len(epochs[t]) == 3 for t in x)
        color, ls = STYLES[name]
        ax.fill_between(x, means - std, means + std, color=color, alpha=.10, linewidth=0)
        ax.plot(x, means, color=color, ls=ls,
                lw=3.1 if name == "EF21-MuonUSign" else 2.6, label=name)
    ax.set(xlim=(25, 75), ylim=(90, 95.2), xlabel="Epoch", ylabel="Test accuracy (%)")
    ax.set_xticks([25, 35, 45, 55, 65, 75])
    ax.set_yticks([90, 92, 94])
    finish(fig, ax, "cifar_accuracy")


def nanogpt():
    rows = list(csv.DictReader((DATA / "nanogpt_loss_data.csv").open()))
    fig, ax = base()
    for i, name in enumerate(ORDER):
        pts = [(int(r["step"]), float(r["val_loss"])) for r in rows if r["method"] == name]
        x, y = np.array(pts).T
        color, ls = STYLES[name]
        ax.plot(x, y, color=color, ls=ls,
                lw=3.1 if name == "EF21-MuonUSign" else 2.6, label=name,
                marker=["o", "^", "s", "D"][i], markevery=(i % 2, 3),
                markersize=6, markerfacecolor="white", markeredgewidth=1.4)
    # The uninformative initial loss (~10.8) is excluded explicitly from the view.
    # All recorded values remain in the CSV; no smoothing is applied.
    ax.set(xlim=(250, 2330), ylim=(3.2, 4.75), xlabel="Optimizer step", ylabel="Validation loss")
    ax.set_xticks([250, 750, 1250, 1750, 2330])
    ax.set_yticks([3.2, 3.6, 4.0, 4.4])
    finish(fig, ax, "nanogpt_loss")


def counterexample():
    rows = list(csv.DictReader((DATA / "ef21_counterexample_data.csv").open()))
    fig, ax = base(4.35)
    for name in ["Muon", "EF21-SignMuon", "EF21-MuonUSign"]:
        pts = [(int(r["step"]), float(r["objective"])) for r in rows if r["method"] == name]
        x, y = np.array(pts).T
        color, ls = STYLES[name]
        ax.plot(x, y, color=color, ls=ls,
                lw=3.1 if name == "EF21-MuonUSign" else 2.6, label=name)
    ax.axhline(0, color="#B8A5BB", linewidth=1, zorder=1)
    ax.set(xlim=(0, 60), xlabel="Iteration", ylabel="Objective value")
    ax.set_xticks([0, 20, 40, 60])
    finish(fig, ax, "ef21_counterexample", ncol=2)


def main():
    OUTPUT.mkdir(exist_ok=True)
    style()
    cifar()
    nanogpt()
    counterexample()
    (OUTPUT / "font_size_report.json").write_text(json.dumps(REPORT, indent=2) + "\n")
    print(json.dumps(REPORT, indent=2))


if __name__ == "__main__":
    main()
