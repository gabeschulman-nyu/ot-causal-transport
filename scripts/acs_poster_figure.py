"""Poster figure for the ACS application: relative joint TV in the held-out designs, and the Medicaid and earnings
effects on the treated states, from the committed results in results/acs_mixed.

    uv run --frozen python scripts/acs_poster_figure.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METHODS = ["OT map given covariates", "OT map within cells", "flow"]
LABELS = {"OT map given covariates": "exact OT given covariates", "OT map within cells": "exact OT within cells",
          "flow": "conditional flow", "difference in differences": "DiD"}
COLORS = {"OT map given covariates": "#a3b8d9", "OT map within cells": "#3d6fb0", "flow": "#d1495b",
          "difference in differences": "#8a8f98"}
DESIGNS = [("rows", "held-out\nrows"), ("states", "held-out\nstates"), ("cells", "held-out\ncells")]
EFFECTS = [("share_medicaid", 100, "Medicaid (points)", (0, 15)),
           ("mean_earnings", 1, "earnings ($1,000s)", (-1.5, 2.5))]


def main():
    source = ROOT / "results/acs_mixed"
    s = pd.read_csv(source / "summary.csv")
    e = pd.read_csv(source / "effects.csv")

    def tv(design, method, stat="tv_joint"):
        return s.query("design == @design and method == @method and stat == @stat")["mean"].item()

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, (a, spacer, b, c) = plt.subplots(1, 4, figsize=(11, 2.75),
                                          gridspec_kw={"width_ratios": [1.45, 0.62, 0.5, 0.5], "wspace": 0.1})
    spacer.axis("off")

    w = 0.26
    for i, m in enumerate(METHODS):
        rel = [(tv(d, m) - tv(d, m, "floor_tv_joint")) / (tv(d, "no change") - tv(d, m, "floor_tv_joint"))
               for d, _ in DESIGNS]
        a.bar(np.arange(len(DESIGNS)) + (i - 1) * w, rel, w * 0.92, color=COLORS[m], label=LABELS[m])
    a.axhline(1, color="#555", ls="--", lw=1)
    a.text(2.45, 0.97, "no change", ha="right", va="top", color="#555", fontsize=10)
    a.set_xticks(range(len(DESIGNS)), [label for _, label in DESIGNS], fontsize=10)
    a.set_ylabel("relative joint TV")
    a.set_ylim(0, 1.15)
    a.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=3, bbox_to_anchor=(0, 1.13), columnspacing=1,
             handlelength=1.2)
    a.text(-0.12, 1.05, "a", transform=a.transAxes, fontweight="bold", fontsize=13)

    rows = ["difference in differences", "OT map within cells", "OT map given covariates", "flow"]
    for ax, (stat, scale, title, lim) in zip((b, c), EFFECTS):
        for j, m in enumerate(rows):
            r = e.query("method == @m and evaluation == 'att' and stat == @stat").iloc[0]
            ax.errorbar(scale * r.estimate, len(rows) - 1 - j, xerr=2 * scale * r.boot_sd, fmt="o", color=COLORS[m],
                        ms=6, capsize=0, lw=1.6)
        ax.axvline(0, color="#555", lw=1)
        ax.set_title(title, fontsize=10, color="#333")
        ax.set_xlim(*lim)
        ax.set_ylim(-0.5, 3.5)
    b.set_yticks(range(len(rows)), [LABELS[m] for m in reversed(rows)], fontsize=10)
    c.set_yticks(range(len(rows)), [])
    c.tick_params(left=False)
    c.spines["left"].set_visible(False)
    b.text(-0.55, 1.05, "b", transform=b.transAxes, fontweight="bold", fontsize=13)

    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.2, top=0.88)
    out = ROOT / "figures"
    fig.savefig(out / "acs_results.pdf", bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})


if __name__ == "__main__":
    main()
