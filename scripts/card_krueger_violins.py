"""Render the Card–Krueger poster figure from the replication data.

    uv run --frozen --extra neural python scripts/card_krueger_violins.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from card_krueger import Y1, load_card_krueger, methods, run

ROOT = Path(__file__).resolve().parents[1]
METHODS = {
    "DiD": "DiD",
    "CiC per coordinate": "CiC per\ncoordinate",
    "OT map (Torous et al.)": "Exact\nOT",
    "entropic map, eps 0.01": "Entropic OT\n" r"$\epsilon=0.01$",
    "entropic map, eps 0.1": "Entropic OT\n" r"$\epsilon=0.1$",
}
PURPLE, GOLD = "#582985", "#986008"


def main():
    source = ROOT / "results/card_krueger"
    scores = pd.read_csv(source / "results.csv").set_index("method").loc[list(METHODS)]
    meta = pd.read_json(source / "run_metadata.json", typ="series")
    stores = load_card_krueger()
    observed = stores.loc[stores.nj == 1, Y1].to_numpy()
    fits = methods(include_neural=False)
    differences = {}
    for method in list(METHODS)[2:]:
        _, predicted = run(stores, fits[method], meta["eps_scale"])
        differences[method] = observed - predicted
        np.testing.assert_allclose(differences[method].mean(axis=0),
                                   scores.loc[method, ["ate_ft", "ate_pt"]],
                                   atol=0.00051, rtol=0)

    plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    # The original poster artwork is 2048 by 1242. Preserve its full canvas.
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(10.24, 6.21))
    fig.subplots_adjust(left=.085, right=.99, bottom=.15, top=.90, wspace=.065)
    for j, (ax, key, title) in enumerate(zip(axes, ("ft", "pt"), ("Full-time", "Part-time"))):
        low, high = scores.loc["DiD", [f"lo_{key}", f"hi_{key}"]]
        ax.axhspan(low, high, facecolor="#f5e6c6", zorder=0)
        for i, method in enumerate(METHODS):
            if method in differences:
                violin = ax.violinplot(differences[method][:, j], positions=[i],
                                       widths=.77, points=200, showextrema=False)
                violin["bodies"][0].set(facecolor="#ceb7de", edgecolor="#946fac",
                                        alpha=.8, linewidth=.9)
            mean, lo, hi = scores.loc[method, [f"ate_{key}", f"lo_{key}", f"hi_{key}"]]
            color = GOLD if method == "DiD" else PURPLE
            ax.errorbar(i, mean, yerr=[[mean - lo], [hi - mean]], fmt="o",
                        color=color, markersize=5, markeredgewidth=1.15,
                        elinewidth=1.8, capsize=4.5, zorder=4)
        ax.set_title(title, fontsize=16, fontweight="bold", color="#30253d", pad=10)
        ax.axhline(0, color="#827985", ls="--", lw=.9, zorder=1)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#ece9ee", lw=.7)
        ax.set_xlim(-.55, len(METHODS) - .45)
        ax.set_xticks(range(len(METHODS)), list(METHODS.values()), fontsize=10)
        ax.get_xticklabels()[0].set_color(GOLD)
        ax.tick_params(axis="x", length=0, pad=8)
        for side in ("bottom", "left"):
            ax.spines[side].set_color("#bcb6c0")
    axes[0].set_ylabel("Estimated effect (employees per store)", fontsize=12)
    axes[1].spines["left"].set_visible(False)
    axes[1].tick_params(axis="y", length=0)
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "Card_Krueger_results.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out / "Card_Krueger_results.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
