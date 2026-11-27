"""Figure of results/acs_mixed: relative TV of each method in each accuracy design, joint and within cells.

Relative TV = (TV - floor) / (no-change TV - floor): 0 recovers the whole change, 1 is no better than leaving the rows
unmoved.

    uv run python scripts/plot_mixed.py --out results/acs_mixed
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DESIGNS = ["rows", "states", "cells", "placebo", "pre"]
LABELS = {"rows": "rows", "states": "states", "cells": "people not seen\n(cells)", "placebo": "placebo",
          "pre": "pre-period\n(2011-13)"}
METHODS = {"OT map given covariates": "#9fb6d6", "OT map within cells": "#3d6fb0", "flow": "#d1495b"}


def relative(s, stat):
    t = s[s.stat.isin([stat, f"floor_{stat}"])].pivot_table(index=["design", "method"], columns="stat", values="mean")
    floor = t[f"floor_{stat}"].groupby("design").mean()
    base = t.xs("no change", level="method")[stat]
    return ((t[stat] - floor) / (base - floor)).unstack("method")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("results/acs_mixed"))
    args = ap.parse_args()
    s = pd.read_csv(args.out / "summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    x, width = np.arange(len(DESIGNS)), 0.26
    for ax, stat, title in zip(axes, ["tv_joint", "tv_cells"], ["Joint distribution", "Within the 12 demographic cells"]):
        r = relative(s, stat).loc[DESIGNS]
        for k, (m, color) in enumerate(METHODS.items()):
            ax.bar(x + (k - 1) * width, r[m], width - 0.03, color=color, label=m)
        ax.axhline(1, color="#555", lw=1, ls="--")
        ax.axhline(0, color="#555", lw=1)
        ax.text(-0.45, 1.03, "no change", ha="left", va="bottom", fontsize=9, color="#555")
        ax.set_xticks(x, [LABELS[d] for d in DESIGNS], fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("relative TV (0 = whole change recovered)")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(args.out / "relative_tv.png", dpi=200)


if __name__ == "__main__":
    main()
