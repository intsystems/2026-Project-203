"""Plot all eight methods on the certified EF21-SignMuon quadratic.

Run from the repository's code/ directory:
    python -m counterexamples.plot_ef21_quadratic
"""

from pathlib import Path
import runpy

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common.plotting import (
    FS_ANNOT, INK_2, TEXT_WIDTH, color_of, figure_legend, save_figure,
    style_axes, use_paper_style,
)
from counterexamples.optimizers import OPTIMIZERS, PAPER_METHODS, REFERENCE_METHODS
from counterexamples.run_counterexamples import _draw_curves


def trajectories(A, B, center, curvature, steps, momentum, methods):
    """Measure objective and gradient norm on the Nesterov trajectories."""
    offset = np.sqrt(1 + curvature)

    def coordinates(model):
        return offset + np.sum(A * model), np.sum(B * model) - center

    def metrics(model):
        u, v = coordinates(model)
        return (u**2 + curvature * v**2) / 2, np.linalg.norm(u * A + curvature * v * B)

    losses, norms = {}, {}
    for method in methods:
        optimizer = OPTIMIZERS[method](A.shape, eta=steps[0], mu=momentum, nesterov=True)
        history = [metrics(optimizer.track_point())]
        for eta in steps:
            u, v = coordinates(optimizer.grad_point())
            optimizer.eta = eta
            optimizer.step(u * A + curvature * v * B)
            history.append(metrics(optimizer.track_point()))
        losses[method], norms[method] = np.asarray(history).T
    return losses, norms


def main():
    root = Path(__file__).resolve().parents[2]
    proof = runpy.run_path(str(root / "research/ef21_signmuon_vanishing_steps.py"))
    A, B, _, _, kappa = proof["quadratic_matrices"](proof["certificate"]())

    iterations, momentum = 120, 0.9
    steps, radii = proof["inverse_sqrt_schedule"](0.1, iterations)
    center = -kappa * radii[0]
    curvature = 1 / (7 * (1 + center**2))
    methods = PAPER_METHODS + REFERENCE_METHODS
    losses, norms = trajectories(A, B, center, curvature, steps, momentum, methods)

    # The theorem gives |<B, X_t> - b| = kappa * r_(t+1).
    target = "EF21-SignMuon"
    remaining = kappa * radii
    np.testing.assert_allclose(losses[target], (1 + curvature + curvature * remaining**2) / 2)
    np.testing.assert_allclose(norms[target], np.sqrt(1 + curvature + 7 * (curvature * remaining)**2))

    use_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.65))
    ylabels = (r"$f_b(\mathbf{X}_t)$", r"$\|\nabla f_b(\mathbf{X}_t)\|_F$")
    for ax, data, ylabel in zip(axes, (losses, norms), ylabels):
        style_axes(ax)
        _draw_curves(ax, data, [target], iterations, methods)
        # Keep the dashed blue curve visible where it overlaps the solid red one.
        next(line for line in ax.lines if line.get_label() == "SignMuon").set_zorder(6)
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=-0.03)

    axes[0].annotate(target, xy=(iterations, losses[target][-1]), xytext=(-3, 7),
                     textcoords="offset points", ha="right", va="bottom",
                     fontsize=FS_ANNOT, fontstyle="italic", color=color_of(target))
    axes[1].axhline(1, color=INK_2, linestyle=":", linewidth=1)
    axes[1].annotate("Proved lower bound", xy=(iterations, 1), xytext=(-3, -4),
                     textcoords="offset points", ha="right", va="top",
                     fontsize=FS_ANNOT, color=INK_2)

    handles, labels = axes[0].get_legend_handles_labels()
    figure_legend(fig, handles, labels, ncol=4, y=0.025)
    fig.subplots_adjust(left=0.085, right=0.98, top=0.96, bottom=0.30, wspace=0.25)
    paths = save_figure(
        fig, root / "aaai_article/images/counterexamples", "ef21_signmuon_quadratic",
        formats=("pdf",), tight=False,
    )
    plt.close(fig)
    print(f"Saved {paths[0]}")


if __name__ == "__main__":
    main()
