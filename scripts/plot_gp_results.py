"""Regenerate both GP figures from saved results; never fit estimators.

    uv run --frozen python scripts/plot_gp_results.py

The archive contains original run provenance in source_runs. Baseline Card–Krueger
values retain their saved three-decimal precision; no uncertainty is inferred.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator
import numpy as np
import pandas as pd

METHODS = ["OT map", "entropic map", "GP-smoothed OT"]
COLORS = ["#0072B2", "#D55E00", "#009E73"]


def synthetic_runs(data, study, experiment):
    """Return unit errors for complete, finite method triplets at each (n, seed)."""
    rows = data[(data.study == study) & (data.experiment == experiment)
                & data.method.isin(METHODS) & (data.n_train != 40)].copy()
    keys = ["n_train", "seed"]
    if rows.duplicated(keys + ["method"]).any():
        raise ValueError(f"Duplicate synthetic method results: {study}/{experiment}")
    config = "bivariate_affine" if study == "bivariate" else "fixed_pairs:[[0,1],[1,0]]"
    if not (rows.map_config.eq(config).all() and rows.eps_fraction.eq(0.03).all()
            and rows.n_train.eq(rows.n_target).all()):
        raise ValueError(f"Mixed synthetic configurations: {study}/{experiment}")
    rows["finite"] = np.isfinite(rows[["unit_error", "w2_ratio", "ecdf_mad"]]).all(axis=1)
    runs = rows.groupby(keys).agg(methods=("method", "nunique"), finite=("finite", "all"))
    eligible = runs.index[(runs.methods == len(METHODS)) & runs.finite]
    paired = rows.set_index(keys).loc[eligible].reset_index()
    wide = paired.pivot(index=keys, columns="method", values="unit_error")[METHODS]
    if wide.empty:
        raise ValueError(f"No complete finite runs: {study}/{experiment}")
    return wide


def plot_synthetic(data, output):
    panels = [("bivariate", "bivariate", "Bivariate scaling"),
              ("fixed_nonlinear", "convex", "Fixed nonlinear convex"),
              ("fixed_nonlinear", "convex-shifted", "Fixed nonlinear convex-shifted")]
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.8))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.75, bottom=0.28, wspace=0.27)
    for ax, (study, experiment, title), letter in zip(axes, panels, "abc"):
        wide = synthetic_runs(data, study, experiment)
        counts = wide.groupby(level="n_train").size()
        sizes = counts.index.to_numpy(dtype=int)
        for method, label, color, marker in zip(
                METHODS, ["Exact OT", "Entropic OT", "GP-smoothed OT"], COLORS, ["o", "s", "D"]):
            stats = wide[method].groupby(level="n_train").quantile([0.25, 0.5, 0.75]).unstack()
            ax.fill_between(sizes, stats[0.25], stats[0.75], color=color, alpha=0.14, linewidth=0)
            ax.plot(sizes, stats[0.5], color=color, marker=marker, markersize=5,
                    markeredgecolor="white", markeredgewidth=0.65, linewidth=2, label=label)
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(FixedLocator(sizes))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([f"{int(n):,}\n{k} seeds" for n, k in counts.items()], fontsize=9)
        ax.tick_params(axis="x", length=3, pad=7)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#E5E7EB", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.set_xlabel("Sample size per group, n", labelpad=10)
        ax.set_title(f"{letter}   {title}", loc="left", pad=15, fontweight="bold")
        print(f"{title}: paired seeds by n = {counts.to_dict()}")
    axes[0].set_ylabel("Normalized unit error", labelpad=10)
    fig.suptitle("GP comparison across bivariate and fixed nonlinear studies",
                 x=0.065, y=0.965, ha="left", fontsize=14, fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.52, 0.905),
               ncol=3, frameon=False, handlelength=2.7, columnspacing=2.4, fontsize=10.5)
    fig.text(0.065, 0.095, "Solid lines: medians. Shaded bands: 25th–75th percentiles across paired seeds (not confidence intervals).", fontsize=9)
    fig.text(0.065, 0.05, "Unit error = prediction RMSE / RMS spread of truth. Lower is better; x-axes use log spacing.", fontsize=9, color="#4B5563")
    fig.text(0.065, 0.01, "Complete, finite method triplets only. Single-seed n = 40 smoke runs excluded; nonlinear maps are fixed.", fontsize=9, color="#4B5563")
    fig.savefig(output, dpi=300)
    plt.close(fig)


def card_rows(data):
    """Select one saved estimate per method, including the supervised comparator."""
    methods = ["DiD", "CiC per coordinate", "OT map (Torous et al.)",
               "entropic map, eps 0.03", "entropic map, eps 0.3", "GP-smoothed OT", "paired GP"]
    rows = data[(data.experiment == "card_krueger") & data.method.isin(methods)]
    if rows.method.duplicated().any() or set(rows.method) != set(methods):
        raise ValueError("Expected exactly one saved Card–Krueger row per selected method")
    rows = rows.set_index("method").loc[methods]
    if not np.isfinite(rows[["ate_ft", "ate_pt", "pa_loo_error"]]).all().all():
        raise ValueError("Nonfinite Card–Krueger effects or prediction errors")
    return rows


def plot_card(data, output):
    rows = card_rows(data)
    labels = ["DiD", "Coordinate-wise CiC", "Exact OT", "Entropic OT, ε = 0.03",
              "Entropic OT, ε = 0.3", "GP-smoothed OT", "Paired GP regression\n(supervised; matched stores)"]
    colors = ["#64748B"] * 3 + [COLORS[1]] * 2 + [COLORS[2], "#7856A6"]
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 5.6), sharey=True)
    fig.subplots_adjust(left=0.255, right=0.98, top=0.76, bottom=0.23, wspace=0.28)
    positions = np.arange(len(rows))
    for ax, metric, title in zip(axes, ["ate_ft", "ate_pt", "pa_loo_error"],
                                 ["Full-time effect", "Part-time effect", "PA leave-one-out error"]):
        values = rows[metric].to_numpy()
        ax.axvline(0, color="#9CA3AF", linewidth=0.8)
        for y, value, color in zip(positions, values, colors):
            ax.scatter(value, y, color=color, marker="D" if y == len(rows) - 1 else "o", s=45, zorder=3)
            ax.annotate(f"{value:.3f}", (value, y), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=9, color=color)
        ax.set_xlim(min(0, values.min() * 1.25), max(0, values.max()) * 1.3 + 0.3)
        ax.set_yticks(positions, labels, fontsize=9.5)
        ax.tick_params(axis="y", length=0, pad=12)
        ax.grid(axis="y", color="#E5E7EB", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_title(title, loc="left", pad=15, fontweight="bold")
        ax.set_xlabel("Employees per store" if metric != "pa_loo_error" else "Mean Euclidean distance\nin (FT, PT) employee counts", labelpad=10)
    axes[0].invert_yaxis()
    fig.suptitle("Card–Krueger: effect point estimates and held-out prediction",
                 x=0.055, y=0.96, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.055, 0.87, "NJ effects: observed wave-2 mean minus predicted untreated mean. Point estimates only; no confidence intervals.", fontsize=9.5)
    fig.text(0.055, 0.105, "Paired GP is supervised: it uses actual PA restaurant matches across waves; OT methods match outcome distributions.", fontsize=9)
    fig.text(0.055, 0.06, "PA leave-one-out removes both waves of each held-out store. Lower prediction error does not validate NJ causal counterfactuals.", fontsize=9)
    fig.text(0.055, 0.015, "Entropic ε labels are fractions of PA wave-1 total variance. Baseline values retain their original saved three-decimal precision.", fontsize=9, color="#4B5563")
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 11, "axes.labelsize": 10.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9CA3AF", "axes.linewidth": 0.7,
                         "text.color": "#17212B", "savefig.facecolor": "white"})
    results = Path(__file__).resolve().parents[1] / "results"
    data = pd.read_csv(results / "gp_runs.csv.gz")
    plot_synthetic(data, results / "gp_comparison.png")
    plot_card(data, results / "gp_card_krueger.png")


if __name__ == "__main__":
    main()
