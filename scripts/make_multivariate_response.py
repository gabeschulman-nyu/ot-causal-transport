"""Render the four-panel poster figure from the saved bivariate experiment.

Run with the directory containing outcomes.csv.gz, summary.csv and run_metadata.json:
    uv run --frozen python scripts/make_multivariate_response.py results/bivariate_poster
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

METHODS = ("True counterfactual", "Coordinate-wise CiC", "Exact OT", "Entropic OT")


def density(sample, query, bandwidth):
    """Gaussian KDE with common isotropic kernel covariance h**2 I."""
    values = np.empty(len(query))
    for i in range(0, len(query), 512):
        block = cdist(query[i:i + 512], sample, metric="sqeuclidean")
        np.multiply(block, -0.5 / bandwidth**2, out=block)
        np.exp(block, out=block)
        values[i:i + 512] = block.mean(1) / (2 * np.pi * bandwidth**2)
    return values


def plot(source, out):
    metadata = json.loads((source / "run_metadata.json").read_text())
    bandwidth = metadata["bandwidth"]
    data = pd.read_csv(source / "outcomes.csv.gz")
    scores = pd.read_csv(source / "summary.csv").set_index("method")

    # Keep the original figure's shared coordinate range.
    all_y = data[["y1", "y2"]].to_numpy()
    lo = np.floor((all_y.min() - 3 * bandwidth) * 10) / 10
    hi = np.ceil((all_y.max() + 3 * bandwidth) * 10) / 10
    grid = np.linspace(lo, hi, metadata["grid_size"])
    x, y = np.meshgrid(grid, grid)
    query = np.column_stack([x.ravel(), y.ravel()])
    z = {}
    for method in METHODS:
        sample = data.loc[data.method == method, ["y1", "y2"]].to_numpy()
        if len(sample) != metadata["n"] or not np.isfinite(sample).all():
            raise ValueError(f"invalid counterfactual sample for {method}")
        z[method] = density(sample, query, bandwidth).reshape(x.shape)

    peak = max(d.max() for d in z.values())
    levels = peak * np.array([0.02, 0.07, 0.14, 0.23, 0.34, 0.48, 0.64, 0.82, 1.001])
    reference = 0.20 * z[METHODS[0]].max()
    cmap = LinearSegmentedColormap.from_list(
        "poster", ["#f0ebfa", "#9d80cf", "#57068c", "#27104e"]
    )

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "pdf.fonttype": 42,
        "axes.labelcolor": "#303746",
        "xtick.color": "#596271",
        "ytick.color": "#596271",
    })
    fig, axes = plt.subplots(
        2, 2, figsize=(7.25, 7.0), sharex=True, sharey=True, layout="constrained"
    )
    for i, (ax, method) in enumerate(zip(axes.flat, METHODS)):
        contours = ax.contourf(x, y, z[method], levels=levels, cmap=cmap)
        ax.contour(x, y, z[method], levels=levels[1:-1],
                   colors="#513479", linewidths=0.40, alpha=0.55)
        if i:
            ax.contour(x, y, z[METHODS[0]], levels=[reference],
                       colors="#a36a0d", linestyles="--", linewidths=1.05)
        row = scores.loc[method]
        metric = f"$W_2$ = {row.w2:.3f}   ·   $r$ = {row.correlation:+.2f}"
        ax.set_title(method, color="#202435", fontsize=13, fontweight="bold", pad=22)
        ax.text(0.5, 1.012, metric, transform=ax.transAxes,
                ha="center", va="bottom", color="#596271", fontsize=10.5)
        ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
        ax.xaxis.set_major_locator(MultipleLocator(0.5))
        ax.yaxis.set_major_locator(MultipleLocator(0.5))
        ax.tick_params(length=3, width=0.7, labelsize=10)
        for spine in ax.spines.values():
            spine.set_color("#d1d5df")
            spine.set_linewidth(0.8)

    fig.supxlabel("Outcome 1", fontsize=12)
    fig.supylabel("Outcome 2", fontsize=12)
    bar = fig.colorbar(contours, ax=axes, shrink=0.80, fraction=0.041,
                       pad=0.025, spacing="proportional", ticks=MultipleLocator(1))
    bar.set_label("Probability density", fontsize=10.5)
    bar.outline.set_visible(False)
    truth_line = Line2D([], [], color="#a36a0d", linestyle="--",
                       linewidth=1.2, label="True density contour")
    fig.legend(handles=[truth_line], loc="outside upper center",
               frameon=False, fontsize=10.5)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "multivariate_response.pdf", bbox_inches="tight",
                pad_inches=0.035, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out / "multivariate_response.jpeg", dpi=450, bbox_inches="tight",
                pad_inches=0.035, pil_kwargs={"quality": 95, "subsampling": 0})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args()
    plot(args.source, args.out)
