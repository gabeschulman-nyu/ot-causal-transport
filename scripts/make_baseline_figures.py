"""Schematic DiD and CiC illustrations for the L2MD poster.

    uv run --frozen python scripts/make_baseline_figures.py
"""
from pathlib import Path
from math import factorial

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

OUT = Path(__file__).resolve().parents[1] / "figures"
PURPLE = "#532D83"
CONTROL = "#536575"
GOLD = "#8E6627"
INK = "#28262B"
MUTED = "#77747B"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12.5,
    "mathtext.fontset": "stix",
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
    "savefig.transparent": True,
    "axes.linewidth": 0.8,
})

def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def did():
    fig = plt.figure(figsize=(4.6, 2.75))
    ax = fig.add_axes([0.15, 0.16, 0.82, 0.79])
    t = np.array([0, 1])
    control = np.array([2.0, 3.65])
    treated = np.array([3.65, 6.9])
    cf = treated[0] + control[1] - control[0]
    ax.plot(t, control, color=CONTROL, lw=2.0, marker="o", ms=4.5,
            solid_capstyle="round", zorder=3)
    ax.plot(t, treated, color=PURPLE, lw=2.0, marker="o", ms=4.5,
            solid_capstyle="round", zorder=3)
    ax.plot(t, [treated[0], cf], color=PURPLE, lw=1.8, ls=(0, (4, 2)), zorder=2)
    ax.scatter([1], [cf], s=28, facecolors="white", edgecolors=PURPLE, lw=1.3, zorder=4)
    ax.text(1.055, control[1], "Control", color=CONTROL, va="center", fontsize=12)
    ax.text(1.055, treated[1], "Treated", color=PURPLE, va="center", fontsize=12)
    ax.text(1.055, cf, "Without\ntreatment", color=PURPLE, va="center", fontsize=11.5)
    # Vertical gap between the observed and counterfactual treated means.
    x = 1.0
    ax.annotate("", xy=(x, treated[1]-0.16), xytext=(x, cf+0.12),
                arrowprops=dict(arrowstyle="<->", color=GOLD, lw=1.55, shrinkA=0, shrinkB=0))
    ax.text(x+0.055, (treated[1]+cf)/2, "ATT", color=GOLD, ha="left", va="center",
            fontweight="bold", fontsize=12)
    ax.set(xlim=(-0.1, 1.61), ylim=(1.25, 7.45), ylabel="Mean outcome",
           xticks=[0, 1], xticklabels=["Before", "After"], yticks=[])
    ax.tick_params(axis="x", length=3, pad=5)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "did_poster")


def beta_density(x, a, b):
    z = np.clip(x / 4, 0, 1)
    coef = factorial(a+b-1) / (factorial(a-1)*factorial(b-1))
    return coef * z**(a-1) * (1-z)**(b-1) / 4


def p(x):
    return 0.45 + 0.8*x + 0.15*x*x


def cic():
    # All four panels use the same outcome axis and density scale.
    # Post-period densities are exact pushforwards of the baseline densities.
    fig = plt.figure(figsize=(4.6, 2.75))
    fig.text(0.288, 0.94, "Before", ha="center", fontsize=13, weight="normal")
    fig.text(0.793, 0.94, "After", ha="center", fontsize=13, weight="normal")
    x = np.linspace(0, 4, 1001)
    xref = 2.0
    for i, (a, b, color, group, row_bottom) in enumerate([
        (3, 5, CONTROL, "C", 0.60),
        (5, 3, PURPLE, "T", 0.14),
    ]):
        f = beta_density(x, a, b)
        for j, left in enumerate([0.095, 0.600]):
            ax = fig.add_axes([left, row_bottom, 0.385, 0.255])
            xplot = x if j == 0 else p(x)
            dens = f if j == 0 else f / (0.8 + 0.3*x)
            mark = xref if j == 0 else p(xref)
            is_cf = i == 1 and j == 1
            ax.fill_between(xplot, 0, dens, color=color, alpha=0.075)
            ax.fill_between(xplot, 0, dens, where=x <= xref, color=color, alpha=0.20)
            ax.plot(xplot, dens, color=color, lw=1.7,
                    ls=(0, (4, 2)) if is_cf else "-", solid_capstyle="round")
            ax.vlines(mark, 0, np.interp(mark, xplot, dens), color=GOLD, lw=1.25)
            ax.set(xlim=(-0.04, 6.2), ylim=(0, 0.71), xticks=[mark],
                   xticklabels=[r"$y$" if j == 0 else r"$p(y)$"], yticks=[])
            ax.tick_params(axis="x", length=0, pad=2, labelsize=12, colors=GOLD)
            ax.spines[["top", "right", "left"]].set_visible(False)
            label = (r"$\mu_{T,1}^{(0)}$" if is_cf else rf"$\mu_{{{group},{j}}}$")
            ax.text(0.98, 0.98, label, transform=ax.transAxes, ha="right",
                    va="top", fontsize=14, color=color)
            if i == 0:
                # Both shaded left tails represent the same control quantile.
                pos = 1.05 if j == 0 else p(1.05)
                ax.text(pos, 0.06, "$q$", color=INK, fontsize=12, ha="center", va="bottom")
            if is_cf:
                ax.text(0.98, -0.10, "missing", transform=ax.transAxes, ha="right",
                        va="top", fontsize=9.5, color=PURPLE)
        fig.text(0.026, row_bottom+0.135, "Control" if i == 0 else "Treated",
                 rotation=90, ha="center", va="center", fontsize=12,
                 color=color, weight="normal")
        arrow_y = row_bottom + 0.15
        fig.add_artist(FancyArrowPatch((0.478, arrow_y), (0.596, arrow_y),
                                      transform=fig.transFigure, arrowstyle="-|>",
                                      mutation_scale=10, lw=1.2, color=PURPLE))
        fig.text(0.537, arrow_y+0.037, "learn" if i == 0 else "apply",
                 color=PURPLE, ha="center", va="bottom", fontsize=10)
        fig.text(0.537, arrow_y-0.023, "$p$", color=PURPLE,
                 ha="center", va="top", fontsize=13)
    save(fig, "cic_poster")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    did()
    cic()
