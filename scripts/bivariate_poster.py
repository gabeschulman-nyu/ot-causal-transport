"""Poster KDEs for the bivariate design in notebooks/start_here.ipynb.

    uv run --frozen python scripts/bivariate_poster.py
    uv run --frozen python scripts/bivariate_poster.py --plot-only
"""
import argparse
import json
import platform
from importlib.metadata import version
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

from entropic_study import predictions, variance
from ottransport.cic import Ctx, tensorized_cic, w2
from ottransport.gp import gp_smoothed_ot
from ottransport.runlog import git_commit
from torous_sims import simulate

N, SEED = 3000, 0
BANDWIDTH = 0.04  # isotropic Gaussian kernel, in original outcome units
GRID_SIZE = 224
PANEL_ORDER = ("True counterfactual", "Coordinate-wise CiC", "Exact OT",
               "Entropic OT", "Debiased entropic OT", "GP-smoothed OT")


def fit(out):
    commit = git_commit()
    if commit == "unknown" or commit.endswith("-dirty"):
        raise RuntimeError("run the figure from a clean Git commit")

    a, b, target, truth = simulate("bivariate", 2, np.random.default_rng(SEED), n=N)
    ids = np.arange(N)
    maps, selected, cv, _ = predictions(a, b, target, ids, ids, False, SEED)

    def frame(y):
        return pd.DataFrame(y, columns=["y1", "y2"]).assign(one=1.0)

    ctx = Ctx(frame(a), frame(b), frame(target), ["y1", "y2"], ["one"], standardize=False)
    outcomes = {
        "True counterfactual": truth,
        "Coordinate-wise CiC": tensorized_cic(ctx),
        "Exact OT": maps["exact OT"],
        "Entropic OT": maps["entropic OT"],
        "Debiased entropic OT": maps["Sinkhorn map"],
        "GP-smoothed OT": gp_smoothed_ot(ctx, seed=SEED),
    }
    fractions = {"Entropic OT": selected["entropic OT"], "Debiased entropic OT": selected["Sinkhorn map"]}
    scale = variance(a)
    spread = np.sqrt(np.mean(np.sum((truth - truth.mean(0)) ** 2, axis=1)))
    rows = []
    for method, y in outcomes.items():
        if y.shape != truth.shape or not np.isfinite(y).all():
            raise ValueError(f"invalid counterfactual sample for {method}")
        rmse = np.sqrt(np.mean(np.sum((y - truth) ** 2, axis=1)))
        rows.append(dict(method=method, n=N, w2=0.0 if method == PANEL_ORDER[0] else w2(y, truth),
                         unit_rmse=rmse, normalized_unit_rmse=rmse / spread,
                         correlation=np.corrcoef(y.T)[0, 1], eps_fraction=fractions.get(method),
                         epsilon=fractions[method] * scale if method in fractions else None))
        print(rows[-1], flush=True)

    samples = pd.concat([pd.DataFrame(y, columns=["y1", "y2"]).assign(method=method, unit=ids)
                         for method, y in outcomes.items()], ignore_index=True)
    samples.to_csv(out / "outcomes.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    cv.to_csv(out / "cv.csv", index=False)
    metadata = dict(git_commit=commit, setting="bivariate", n=N, seed=SEED, standardize=False,
                    eps_fractions=fractions, eps_scale=scale, bandwidth=BANDWIDTH, grid_size=GRID_SIZE,
                    python=platform.python_version(), packages={name: version(name) for name in
                    ("numpy", "pandas", "scipy", "scikit-learn", "pot", "matplotlib")})
    (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def density(sample, query):
    """Gaussian KDE with one common kernel covariance h**2 I across all panels."""
    values = np.empty(len(query))
    for i in range(0, len(query), 512):
        block = cdist(query[i:i + 512], sample, metric="sqeuclidean")
        np.multiply(block, -0.5 / BANDWIDTH**2, out=block)
        np.exp(block, out=block)
        values[i:i + 512] = block.mean(1) / (2 * np.pi * BANDWIDTH**2)
    return values


def plot(out):
    data = pd.read_csv(out / "outcomes.csv.gz")
    scores = pd.read_csv(out / "summary.csv").set_index("method")
    all_y = data[["y1", "y2"]].to_numpy()
    lo = np.floor((all_y.min() - 3 * BANDWIDTH) * 10) / 10
    hi = np.ceil((all_y.max() + 3 * BANDWIDTH) * 10) / 10
    grid = np.linspace(lo, hi, GRID_SIZE)
    x, y = np.meshgrid(grid, grid)
    queries = np.column_stack([x.ravel(), y.ravel()])
    z = {method: density(data.loc[data.method == method, ["y1", "y2"]].to_numpy(), queries).reshape(x.shape)
         for method in PANEL_ORDER}
    peak = max(d.max() for d in z.values())
    levels = peak * np.array([0.02, 0.07, 0.14, 0.23, 0.34, 0.48, 0.64, 0.82, 1.001])
    reference = 0.20 * z[PANEL_ORDER[0]].max()
    cmap = LinearSegmentedColormap.from_list("poster", ["#f0ebfa", "#9d80cf", "#57068c", "#27104e"])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "pdf.fonttype": 42,
                         "axes.labelcolor": "#303746", "xtick.color": "#596271", "ytick.color": "#596271"})
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.7), sharex=True, sharey=True, layout="constrained")
    for i, (ax, method) in enumerate(zip(axes.flat, PANEL_ORDER)):
        contours = ax.contourf(x, y, z[method], levels=levels, cmap=cmap)
        ax.contour(x, y, z[method], levels=levels[1:-1], colors="#513479", linewidths=0.40, alpha=0.55)
        if i:
            ax.contour(x, y, z[PANEL_ORDER[0]], levels=[reference], colors="#a36a0d", linestyles="--",
                       linewidths=1.05)
        row = scores.loc[method]
        metric = f"$W_2$ = {row.w2:.3f}   ·   $r$ = {row.correlation:+.2f}"
        ax.set_title(method, color="#202435", fontsize=13, fontweight="semibold", pad=23)
        ax.text(0.5, 1.015, metric, transform=ax.transAxes, ha="center", va="bottom",
                color="#596271", fontsize=11)
        ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
        ax.xaxis.set_major_locator(MultipleLocator(0.5))
        ax.yaxis.set_major_locator(MultipleLocator(0.5))
        ax.tick_params(length=3, width=0.7, labelsize=10)
        for spine in ax.spines.values():
            spine.set_color("#d1d5df")
            spine.set_linewidth(0.8)
    fig.supxlabel("Outcome 1", fontsize=13)
    fig.supylabel("Outcome 2", fontsize=13)
    bar = fig.colorbar(contours, ax=axes, shrink=0.8, fraction=0.035, pad=0.025,
                       spacing="proportional", ticks=MultipleLocator(1.0))
    bar.set_label("Probability density", fontsize=11)
    bar.outline.set_visible(False)
    truth_line = Line2D([], [], color="#a36a0d", linestyle="--", linewidth=1.2, label="True density contour")
    fig.legend(handles=[truth_line], loc="outside lower center", frameon=False, fontsize=10.5)
    fig.savefig(out / "bivariate_poster.pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out / "bivariate_poster.png", dpi=450, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("results/bivariate_poster"))
    ap.add_argument("--plot-only", action="store_true", help="draw the figure from saved outcomes and scores")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        fit(args.out)
    plot(args.out)


if __name__ == "__main__":
    main()
