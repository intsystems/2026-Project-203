#!/usr/bin/env python3
"""Draw the paper's three exact-polar counterexamples for poster v6-rrb.

By default redraw the archived CSV, with no dependency on the research repo.
Use --reproduce to rerun the exact constructions and refresh CSV/provenance;
--project-root may point to a checkout containing code/counterexamples.
Only this poster directory is written. The figure is authored at its final
26.08 cm printed width; all labels are at least 21 PDF points. Selected methods
are plotted, but all eight are saved to CSV.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/signmuon-poster-v6-rrb-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
OUT = ASSETS / "v6-rrb"
WIDTH_CM = 26.08
BASE_HEIGHT_CM = 14.5
ROW_GAP_INCREASE_CM = 0.70
AXIS_HEIGHT_INCREASE_CM = 1.50
LOWER_AXIS_EXTRA_CM = 0.85
HEIGHT_CM = BASE_HEIGHT_CM + ROW_GAP_INCREASE_CM + 2 * AXIS_HEIGHT_INCREASE_CM + LOWER_AXIS_EXTRA_CM
SAMPLES = 60  # Same f(X_0), ..., f(X_59) samples as run_counterexamples.py.
STYLES = {
    "Muon": ("#191B18", (0, (5, 2.5))),
    "SignMuon": ("#C72C48", "-"),
    "MuonUSign": ("#252850", (0, (7, 2))),
    "MuonSign": ("#A7526D", (0, (6, 2, 1.5, 2))),
    "EF21-SignMuon": ("#C72C48", "-"),
    "EF21-MuonUSign": ("#5D718B", "-."),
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
    with (ASSETS / "counterexamples_v6-rrb_data.csv").open(newline="") as handle:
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
    from counterexamples.problems import (
        ef21_signmuon_counterexample, make_linear_problem,
        muonsign_counterexample, signmuon_counterexample,
    )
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

    ASSETS.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    csv_path = ASSETS / "counterexamples_v6-rrb_data.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("panel", "method", "iteration", "objective"))
        for panel, methods in trajectories.items():
            for method, values in methods.items():
                writer.writerows((panel, method, t, format(v, ".17g"))
                                 for t, v in enumerate(values))

    sources = ["code/counterexamples/problems.py", "code/counterexamples/optimizers.py",
               "code/counterexamples/run_counterexamples.py", "opt_article/opt_body.tex"]
    provenance = {
        "description": "Exact deterministic reproduction of the three constructions used by counterexamples_main.pdf.",
        "source_sha256": {p: hashlib.sha256((project / p).read_bytes()).hexdigest()
                          for p in sources},
        "generator": "generate_counterexamples_v6-rrb.py",
        "oracle": "counterexamples.optimizers.muon_lmo: rank-truncated SVD polar; relative tolerance 1e-9; float64",
        "initialization": "All optimizer and EF21 state zero; per-optimizer sign(0) RNG seed 0",
        "momentum": {"mu": 0.0, "nesterov": False},
        "samples": "60 objective values before steps, t=0,...,59; identical convention to paper runner",
        "recorded_model": "Optimizer.track_point(); EF21-MuonSign records server X, gradients use client W",
        "objective_scaling": "Raw objective values; no normalization, smoothing, clipping, or interpolation",
        "panels": {
            "a": {"theorem": "1", "shape": [4, 4], "objective": "linear <G,X>",
                  "eta": 1e-3, "sigma1": info1["sigma1"],
                  "gradient": g1.tolist(), "plotted": ["SignMuon", "Muon"]},
            "b": {"theorem": "2-3 (one shared construction)", "shape": [5, 5],
                  "objective": "linear <G,X>", "eta": 5e-3, "eps": info2["eps"],
                  "M": info2["M"], "gradient": g2.tolist(),
                  "plotted": ["MuonUSign", "MuonSign", "Muon"]},
            "c": {"theorem": "4", "shape": [2, 2], "eta": 1.0,
                  "objective": "smooth bounded-below periodic-ramp construction with three local corrections",
                  "builder_info": info3,
                  "plotted": ["EF21-SignMuon", "Muon", "EF21-MuonUSign"]},
        },
        "analytic_checks": {"a_signmuon_increment": expected_signmuon_increment,
                            "b_muonusign_and_muonsign_every_increment_positive": True,
                            "c_ef21_signmuon_two_step_increment_after_transient": 49 / 240},
        "figure": {"width_cm": WIDTH_CM, "height_cm": HEIGHT_CM,
                   "minimum_font_pdf_pt": 21, "layout": "two top panels, one full-width lower panel",
                   "note": "Each panel has its own explicitly labeled y-axis scale."},
        "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }
    (ASSETS / "counterexamples_v6-rrb_provenance.json").write_text(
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
    # Fixed canvas (no bbox_inches='tight') preserves final printed font sizes.
    # Extend each row's axes upward by 1.50 cm, then the lower axes by another
    # 0.85 cm. Keep all physical margins, the v4 inter-row gap, and title/legend
    # offsets unchanged. Upper axes translate by the entire lower-row growth.
    def y(original_fraction, *, upper=False, growth_cm=0.0):
        offset = (ROW_GAP_INCREASE_CM if upper else 0.0) + growth_cm
        return (original_fraction * BASE_HEIGHT_CM + offset) / HEIGHT_CM

    upper_panel_height = (.225 * BASE_HEIGHT_CM + AXIS_HEIGHT_INCREASE_CM) / HEIGHT_CM
    lower_growth = AXIS_HEIGHT_INCREASE_CM + LOWER_AXIS_EXTRA_CM
    lower_panel_height = (.225 * BASE_HEIGHT_CM + lower_growth) / HEIGHT_CM
    upper_axes_bottom = y(.550, upper=True, growth_cm=lower_growth)
    axes = [fig.add_axes([.115, upper_axes_bottom, .365, upper_panel_height]),
            fig.add_axes([.610, upper_axes_bottom, .365, upper_panel_height]),
            fig.add_axes([.115, y(.125), .860, lower_panel_height])]
    selections = [["SignMuon", "Muon"], ["MuonUSign", "MuonSign", "Muon"],
                  ["EF21-SignMuon", "Muon", "EF21-MuonUSign"]]
    for panel, ax, selected in zip(("a", "b", "c"), axes, selections):
        for name in selected:
            color, dash = STYLES[name]
            ax.plot(np.arange(SAMPLES), trajectories[panel][name],
                    color=color, linestyle=dash, linewidth=2.8, label=name,
                    zorder=4 if name != "Muon" else 3)
        ax.axhline(0, color="#ABB5C5", linewidth=.8, zorder=1)
        ax.set_xlim(0, 60)
        ax.set_xticks([0, 30, 60])
        ax.grid(axis="y", color="#D6DCE6", linewidth=.7, alpha=.45)
        ax.tick_params(length=4, width=.7, pad=3)
        for edge in ("left", "bottom"):
            ax.spines[edge].set_color("#ABB5C5")
            ax.spines[edge].set_linewidth(.7)
    axes[0].set_ylim(-65, 30)
    axes[0].set_yticks([-60, 0, 30])
    axes[1].set_ylim(-35, 26)
    axes[1].set_yticks([-30, 0, 20])
    axes[2].set_ylim(-1.2, 6.5)
    axes[2].set_yticks([0, 3, 6])

    total_growth = AXIS_HEIGHT_INCREASE_CM + lower_growth
    upper_title_y = y(.938, upper=True, growth_cm=total_growth)
    upper_legend_y = y(.929, upper=True, growth_cm=total_growth)
    fig.text(.115, upper_title_y, "(a) Linear, 4 × 4", fontsize=21, weight="bold", color="#252850")
    fig.text(.610, upper_title_y, "(b) Linear, 5 × 5", fontsize=21, weight="bold", color="#252850")
    fig.text(.115, y(.438, growth_cm=lower_growth), "(c) Bounded below, 2 × 2", fontsize=21, weight="bold", color="#252850")
    axes[0].legend(loc="upper left", bbox_to_anchor=(.105, upper_legend_y),
                   bbox_transform=fig.transFigure, frameon=False, ncol=1,
                   handlelength=1.6, handletextpad=.35, borderpad=0, labelspacing=.16)
    axes[1].legend(loc="upper left", bbox_to_anchor=(.600, upper_legend_y),
                   bbox_transform=fig.transFigure, frameon=False, ncol=2,
                   handlelength=1.15, handletextpad=.28, columnspacing=.45,
                   borderpad=0, labelspacing=.16)
    axes[2].legend(loc="upper left", bbox_to_anchor=(.105, y(.433, growth_cm=lower_growth)),
                   bbox_transform=fig.transFigure, frameon=False, ncol=3,
                   handlelength=1.35, handletextpad=.30, columnspacing=.65,
                   borderpad=0, labelspacing=.16)
    fig.text(.022, .5, "Objective value", rotation=90, ha="center", va="center", fontsize=21)
    fig.text(.545, y(.008), "Iteration", ha="center", va="bottom", fontsize=21)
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
    print(f"Wrote {OUT / 'counterexamples.pdf'} ({WIDTH_CM} × {HEIGHT_CM} cm)")
