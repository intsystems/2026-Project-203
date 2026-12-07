#!/usr/bin/env python3
"""Draw the paper's four exact-polar counterexamples for poster v6-pb.

By default redraw the archived CSV, with no dependency on the research repo.
Use --reproduce to rerun the exact constructions and refresh CSV/provenance;
--project-root may point to a checkout containing code/counterexamples.
Only this poster directory is written. The figure is authored at its final
26.08 cm printed width; all labels are at least 21 PDF points. All eight
methods are archived and plotted for each of the four examples.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/signmuon-poster-v6-pb-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from poster_plot_styles import METHOD_STYLES

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
OUT = ASSETS / "v6-pb"
WIDTH_CM, HEIGHT_CM = 26.08, 19.05
SAMPLES = 60  # Same f(X_0), ..., f(X_59) samples as run_counterexamples.py.
STATIONARITY_STEPS = 120
STATIONARITY_CSV = ASSETS / "counterexamples_v6-pb_stationarity.csv"
METHODS = tuple(METHOD_STYLES)
PANEL_RESULTS = {
    "a": ("SignMuon diverges",),
    "b": ("MuonUSign, MuonSign diverge",),
    "c": ("EF21-SignMuon diverges",),
    "d": ("EF21-SignMuon nonstationary",),
}


def simulate(grad, loss, shape, eta, optimizers, polar_oracle):
    """Match the paper's runner without changing article assets or plot style."""
    results = {}
    for name, cls in optimizers.items():
        optimizer = cls(shape, eta=eta, mu=0.0, nesterov=False,
                        lmo=polar_oracle, sign_seed=0)
        values = []
        for _ in range(SAMPLES):
            values.append(float(loss(optimizer.track_point())))
            optimizer.step(grad(optimizer.grad_point()))
        results[name] = np.asarray(values)
    return results


def load_archived_data():
    """Read the portable data snapshot, preserving every method and iteration."""
    rows = {}
    with (ASSETS / "counterexamples_v6-pb_data.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["panel"], row["method"])
            rows.setdefault(key, []).append((int(row["iteration"]), float(row["objective"])))
    trajectories = {panel: {} for panel in ("a", "b", "c")}
    for (panel, method), series in rows.items():
        ordered = sorted(series)
        if [t for t, _ in ordered] != list(range(SAMPLES)):
            raise ValueError(f"Incomplete or duplicate iterations for {panel}, {method}")
        values = np.asarray([value for _, value in ordered])
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite objective for {panel}, {method}")
        trajectories[panel][method] = values
    for panel, series in trajectories.items():
        if set(series) != set(METHODS):
            raise ValueError(f"Methods in panel {panel} do not match the legend")
    rows = {method: [] for method in METHODS}
    with STATIONARITY_CSV.open(newline="") as handle:
        for row in csv.DictReader(handle):
            rows[row["method"]].append((int(row["iteration"]), float(row["gradient_norm"])))
    trajectories["d"] = {}
    for method, series in rows.items():
        ordered = sorted(series)
        if [t for t, _ in ordered] != list(range(STATIONARITY_STEPS + 1)):
            raise ValueError(f"Incomplete or duplicate stationarity iterations for {method}")
        values = np.asarray([value for _, value in ordered])
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(f"Invalid gradient norm for {method}")
        trajectories["d"][method] = values
    return trajectories


def reproduce(project_root=None):
    # Research modules are imported only for this explicitly requested refresh.
    project = (Path(project_root).resolve() if project_root else
               next((p for p in HERE.parents if (p / "code/counterexamples").is_dir()),
                    HERE.parents[2] if len(HERE.parents) > 2 else HERE.parent))
    if not (project / "code/counterexamples").is_dir():
        raise FileNotFoundError("Research checkout not found; supply --project-root PATH")
    sys.path.insert(0, str(project / "code"))
    from counterexamples.optimizers import OPTIMIZERS, muon_lmo
    from counterexamples.plot_ef21_quadratic import trajectories as quadratic_trajectories
    from counterexamples.problems import (
        ef21_signmuon_counterexample, make_linear_problem,
        muonsign_counterexample, signmuon_counterexample,
    )
    if set(OPTIMIZERS) != set(METHODS):
        raise ValueError("The research optimizer registry does not match the poster legend")
    g1, info1 = signmuon_counterexample(sigma1=1000.0)
    g2, info2 = muonsign_counterexample(eps=1.0, M=100.0)
    grad1, loss1 = make_linear_problem(g1)
    grad2, loss2 = make_linear_problem(g2)
    grad3, loss3, shape3, info3 = ef21_signmuon_counterexample(
        mu=0.0, nesterov=False)
    definitions = [
        ("a", grad1, loss1, g1.shape, 1e-3),
        ("b", grad2, loss2, g2.shape, 5e-3),
        ("c", grad3, loss3, shape3, 1.0),
    ]
    trajectories = {key: simulate(grad, loss, shape, eta, OPTIMIZERS, muon_lmo)
                    for key, grad, loss, shape, eta in definitions}

    # Analytic checks guard against sign/oracle or model-selection regressions.
    expected_signmuon_increment = 1e-3 * (43 * 1000 - 532) / 103
    np.testing.assert_allclose(np.diff(trajectories["a"]["SignMuon"]),
                               expected_signmuon_increment, rtol=1e-10, atol=1e-12)
    for name in ("MuonUSign", "MuonSign"):
        assert np.all(np.diff(trajectories["b"][name]) > 0), name
    ef = trajectories["c"]["EF21-SignMuon"]
    np.testing.assert_allclose(ef[5:] - ef[3:-2], 49 / 240,
                               rtol=1e-10, atol=1e-12)
    for key in ("a", "b"):
        assert np.all(np.diff(trajectories[key]["Muon"]) < 0)

    # Reuse the certified construction and the same runs as the appendix figure.
    certificate = runpy.run_path(str(project / "research/ef21_signmuon_vanishing_steps.py"))
    A, B, _, _, kappa = certificate["quadratic_matrices"](certificate["certificate"]())
    steps, radii = certificate["inverse_sqrt_schedule"](0.1, STATIONARITY_STEPS)
    center = -kappa * radii[0]
    curvature = 1 / (7 * (1 + center**2))
    _, trajectories["d"] = quadratic_trajectories(
        A, B, center, curvature, steps, 0.9, METHODS)
    target_norms = trajectories["d"]["EF21-SignMuon"]
    expected_norms = np.sqrt(1 + curvature + 7 * (curvature * kappa * radii)**2)
    np.testing.assert_allclose(target_norms, expected_norms, rtol=1e-10, atol=1e-12)
    assert np.all(target_norms >= 1.0)

    ASSETS.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    csv_path = ASSETS / "counterexamples_v6-pb_data.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("panel", "method", "iteration", "objective"))
        for panel in ("a", "b", "c"):
            for method, values in trajectories[panel].items():
                writer.writerows((panel, method, t, format(v, ".17g"))
                                 for t, v in enumerate(values))
    with STATIONARITY_CSV.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("method", "iteration", "gradient_norm"))
        for method, values in trajectories["d"].items():
            writer.writerows((method, t, format(v, ".17g")) for t, v in enumerate(values))

    sources = ["code/counterexamples/problems.py", "code/counterexamples/optimizers.py",
               "code/counterexamples/run_counterexamples.py", "opt_article/opt_body.tex",
               "research/ef21_signmuon_vanishing_steps.py", "code/counterexamples/plot_ef21_quadratic.py",
               "aaai_article/ef21_signmuon_stationarity_statement.tex"]
    provenance = {
        "description": "Deterministic reproduction of the three objective examples and the appendix stationarity example.",
        "source_sha256": {p: hashlib.sha256((project / p).read_bytes()).hexdigest()
                          for p in sources},
        "generator": "generate_counterexamples_v6-pb.py",
        "oracle": "counterexamples.optimizers.muon_lmo: rank-truncated SVD polar; relative tolerance 1e-9; float64",
        "initialization": "All optimizer and EF21 state zero; per-optimizer sign(0) RNG seed 0",
        "momentum": {"mu": 0.0, "nesterov": False, "applies_to": ["a", "b", "c"]},
        "samples": "Panels a-c: 60 objective values, t=0,...,59. Panel d: 121 gradient norms, t=0,...,120.",
        "recorded_model": "Optimizer.track_point(); EF21-MuonSign records server X, gradients use client W",
        "objective_scaling": "Raw objective values; no normalization, smoothing, clipping, or interpolation",
        "panels": {
            "a": {"theorem": "1", "shape": [4, 4], "objective": "linear <G,X>",
                  "eta": 1e-3, "sigma1": info1["sigma1"],
                  "gradient": g1.tolist(), "plotted": list(METHODS)},
            "b": {"theorem": "2-3 (one shared construction)", "shape": [5, 5],
                  "objective": "linear <G,X>", "eta": 5e-3, "eps": info2["eps"],
                  "M": info2["M"], "gradient": g2.tolist(),
                  "plotted": list(METHODS)},
            "c": {"theorem": "4", "shape": [2, 2], "eta": 1.0,
                  "objective": "smooth bounded-below periodic-ramp construction with three local corrections",
                  "builder_info": info3,
                  "plotted": list(METHODS)},
            "d": {"theorem": "4a", "shape": [8, 8], "eta_t": "0.1 / sqrt(t), t >= 1",
                  "objective": "certified smooth convex quadratic from the appendix",
                  "momentum": {"mu": 0.9, "nesterov": True}, "metric": "gradient Frobenius norm",
                  "plotted": list(METHODS), "proved_lower_bound": 1},
        },
        "analytic_checks": {"a_signmuon_increment": expected_signmuon_increment,
                            "b_muonusign_and_muonsign_every_increment_positive": True,
                            "c_ef21_signmuon_two_step_increment_after_transient": 49 / 240,
                            "d_ef21_signmuon_gradient_norm_matches_exact_trajectory": True},
        "figure": {"width_cm": WIDTH_CM, "height_cm": HEIGHT_CM,
                   "minimum_font_pdf_pt": 21, "layout": "two rows of two panels with a common legend",
                   "note": "Objective values in a-c; gradient norms in d. Staggered markers distinguish overlapping trajectories.",
                   "panel_labels": PANEL_RESULTS},
        "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "stationarity_csv_sha256": hashlib.sha256(STATIONARITY_CSV.read_bytes()).hexdigest(),
    }
    (ASSETS / "counterexamples_v6-pb_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n")
    return trajectories


def plot(trajectories):
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 21,
        "axes.labelsize": 21, "axes.titlesize": 21,
        "xtick.labelsize": 21, "ytick.labelsize": 21, "legend.fontsize": 21,
        "text.color": "#191B18", "axes.labelcolor": "#191B18",
        "xtick.color": "#191B18", "ytick.color": "#191B18",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(WIDTH_CM / 2.54, HEIGHT_CM / 2.54), facecolor="white")
    # Keep a fixed physical canvas and put one legend above the grid.
    axes = [fig.add_axes([.128, .555, .352, .222]),
            fig.add_axes([.610, .555, .350, .222]),
            fig.add_axes([.128, .115, .352, .229]),
            fig.add_axes([.610, .115, .350, .229])]
    highlights = {
        "a": {"SignMuon"}, "b": {"MuonUSign", "MuonSign"},
        "c": {"EF21-SignMuon"}, "d": {"EF21-SignMuon"},
    }

    marker_style = dict(markerfacecolor="white", markersize=5.8, markeredgewidth=1.1)
    for panel, ax in zip(("a", "b", "c", "d"), axes):
        for i, name in enumerate(METHODS):
            color, dash, marker = METHOD_STYLES[name]
            values = trajectories[panel][name]
            ax.plot(np.arange(len(values)), values,
                    color=color, linestyle=dash, label=name,
                    linewidth=2.2 if name in highlights[panel] else 1.45,
                    zorder=4 if name in highlights[panel] else 3)
            # Draw markers above every line; offset their positions even when
            # two methods generate exactly the same numerical trajectory.
            stride = 2 if panel == "d" else 1
            ax.plot(np.arange(len(values)), values, linestyle="none", marker=marker,
                    color=color, markevery=(stride * (2 + 2 * i), 18 * stride),
                    zorder=5, **marker_style)
        ax.axhline(0, color="#B8A5BB", linewidth=.8, zorder=1)
        xmax = STATIONARITY_STEPS if panel == "d" else SAMPLES
        ax.set_xlim(0, xmax)
        ax.set_xticks([0, xmax // 2, xmax])
        ax.grid(axis="y", color="#B8A5BB", linewidth=.7, alpha=.45)
        ax.tick_params(length=4, width=.7, pad=3)
        for edge in ("left", "bottom"):
            ax.spines[edge].set_color("#B8A5BB")
            ax.spines[edge].set_linewidth(.7)
    for panel, ax, (lo, hi, ticks) in zip(
        ("a", "b", "c", "d"), axes,
        ((-225, 38, [-200, -100, 0]), (-42, 29, [-40, -20, 0, 20]),
         (-1.25, 6.75, [0, 3, 6]), (-.05, 1.28, [0, .5, 1])),
    ):
        series = np.concatenate(list(trajectories[panel].values()))
        pad = .025 * (series.max() - series.min())
        ax.set_ylim(min(lo, series.min() - pad), max(hi, series.max() + pad))
        ax.set_yticks(ticks)
    axes[3].set_yticks([0, .5, 1], labels=["0", "0.5", "1"])
    axes[3].set_ylabel("Gradient norm", labelpad=7)

    headers = [
        ("a", .082, .837, "(a) Linear, 4 × 4"),
        ("b", .546, .837, "(b) Linear, 5 × 5"),
        ("c", .082, .451, "(c) Bounded below, 2 × 2"),
        ("d", .546, .451, "(d) Vanishing LR, 8 × 8"),
    ]
    for panel, x, y, title in headers:
        fig.text(x, y, title, weight="bold", color="#593866")
        for line, label in enumerate(PANEL_RESULTS[panel], start=1):
            fig.text(x, y - .045 * line, label,
                     color="#593866" if line == 1 else "#191B18")
    handles = [
        Line2D([], [], color=color, linestyle=dash, marker=marker, linewidth=1.7,
               label=method, **marker_style)
        for method, (color, dash, marker) in METHOD_STYLES.items()
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .99), frameon=False,
               ncol=4, handlelength=1.05, handletextpad=.27, columnspacing=.28,
               borderpad=0, labelspacing=.25)
    fig.text(.022, .5, "Objective value", rotation=90, ha="center", va="center", fontsize=21)
    fig.text(.545, .010, "Iteration", ha="center", va="bottom", fontsize=21)
    fig.savefig(OUT / "counterexamples.pdf")
    fig.savefig(OUT / "counterexamples.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reproduce", action="store_true",
                        help="Refresh data/provenance using the exact research implementations")
    parser.add_argument("--project-root", type=Path,
                        help="Research checkout used only with --reproduce")
    args = parser.parse_args()
    plot(reproduce(args.project_root) if args.reproduce else load_archived_data())
    print(f"Wrote {OUT / 'counterexamples.pdf'} ({WIDTH_CM} x {HEIGHT_CM} cm)")
