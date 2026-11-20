"""Summary figure: Torous et al. simulations (bivariate and shifted designs) and Card and Krueger estimates."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, MUTED, GRID = "#1f2328", "#59636e", "#d8dee4"
COLOR = {"DiD": "#8c959f", "CiC per coordinate": "#3f8f8a", "OT map (Torous et al.)": "#1f5fa8",
         "entropic map, eps 0.01": "#f0a35c", "entropic map, eps 0.03": "#e07b24", "entropic map, eps 0.1": "#b4520f",
         "entropic map, eps 0.3": "#7a3307", "Monge-gap map": "#8250df"}
SHORT = {"DiD": "DiD", "CiC per coordinate": "CiC per coordinate", "OT map (Torous et al.)": "exact OT map",
         "Monge-gap map": "Monge-gap map"}


def short(m):
    return SHORT.get(m, m.replace("entropic map, eps ", "entropic, ε "))


def load_sims(path):
    path = Path(path)
    if (path / "results.csv.gz").exists():
        return pd.read_csv(path / "results.csv.gz")
    return pd.concat([pd.read_csv(p) for p in sorted(path.glob("rows_*.csv"))], ignore_index=True)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5)
    ax.grid(color=GRID, lw=0.6, alpha=0.7)
    ax.set_axisbelow(True)


def bivariate_panel(ax, r):
    b = r[r.setting == "bivariate"]
    order = ["DiD", "CiC per coordinate", "OT map (Torous et al.)", "entropic map, eps 0.01", "entropic map, eps 0.03",
             "entropic map, eps 0.1", "Monge-gap map"]
    order = sorted(order, key=lambda m: -b.loc[b.method == m, "w2_ratio"].median())
    for y, m in enumerate(order):
        v = b.loc[b.method == m, "w2_ratio"]
        q1, med, q3 = v.quantile([0.25, 0.5, 0.75])
        ax.plot([q1, q3], [y, y], color=COLOR[m], lw=2, solid_capstyle="round")
        ax.plot(med, y, "o", ms=7, color=COLOR[m], mec="white", mew=1.2)
        ax.text(q3 * 1.12, y, f"{med:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(order)), [short(m) for m in order], fontsize=8.5, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(1, 60)
    ax.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    ax.axvline(1, color=MUTED, lw=0.8, ls=":")
    ax.set_xlabel("W2 to the true counterfactual / floor (log)", fontsize=8.5, color=MUTED)
    n = b.run.nunique()
    ax.set_title(f"A. Bivariate design of Torous et al. ({n} runs)\nmedian and interquartile range",
                 fontsize=9.5, color=INK, loc="left")


def shifted_panel(ax, r):
    s = r[r.setting == "convex-shifted"]
    lines = ["DiD", "CiC per coordinate", "OT map (Torous et al.)", "entropic map, eps 0.01", "entropic map, eps 0.1",
             "Monge-gap map"]
    ends = {}
    for m in lines:
        g = s[s.method == m].groupby("d").w2_ratio.median()
        ax.plot(g.index, g.values, "-o", color=COLOR[m], lw=2, ms=6, mec="white", mew=1.2)
        ends[m] = (g.index[-1], np.log(g.values[-1]))
    placed = []  # spread end labels at least 0.24 apart in log space, in order of their end values
    for m, (x, y) in sorted(ends.items(), key=lambda kv: kv[1][1]):
        y = max(y, placed[-1] + 0.24) if placed else y
        placed.append(y)
        ax.text(x * 1.15, np.exp(y), short(m), va="center", fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([2, 10, 50], ["2", "10", "50"])
    ax.set_xlim(1.6, 300)
    ax.set_yticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
    ax.axhline(1, color=MUTED, lw=0.8, ls=":")
    ax.set_xlabel("dimension d", fontsize=8.5, color=MUTED)
    ax.set_ylabel("median W2 / floor (log)", fontsize=8.5, color=MUTED)
    n = s.groupby("d").run.nunique().min()
    ax.set_title(f"B. Shifted design: treated units sit where controls are sparse\n({n} runs per d)",
                 fontsize=9.5, color=INK, loc="left")


def card_krueger_panel(axes, ck):
    order = ["DiD", "CiC per coordinate", "OT map (Torous et al.)", "entropic map, eps 0.01",
             "entropic map, eps 0.03", "entropic map, eps 0.1", "entropic map, eps 0.3"]
    for ax, out, label in zip(axes, ("ft", "pt"), ("full-time", "part-time")):
        for y, m in enumerate(order[::-1]):
            row = ck.set_index("method").loc[m]
            ax.plot([row[f"lo_{out}"], row[f"hi_{out}"]], [y, y], color=COLOR[m], lw=2, solid_capstyle="round")
            ax.plot(row[f"ate_{out}"], y, "o", ms=7, color=COLOR[m], mec="white", mew=1.2)
            if not np.isnan(row[f"published_{out}"]):
                ax.plot(row[f"published_{out}"], y + 0.32, "v", ms=5, color=INK, mfc="none", mew=1)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_yticks(range(len(order)), [short(m) for m in order[::-1]], fontsize=8.5, color=INK)
        ax.set_xlabel(f"effect on {label} employees per store", fontsize=8.5, color=MUTED)
    axes[1].set_yticklabels([])
    axes[0].set_title("C. Card and Krueger (1994): effects of the NJ minimum wage, 95% subsampling intervals\n"
                      "▽ = Torous et al., Table 2", fontsize=9.5, color=INK, loc="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=Path, default=Path("results/torous_sims"))
    ap.add_argument("--card-krueger", type=Path, default=Path("results/card_krueger/results.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/summary_figure.png"))
    args = ap.parse_args()
    r, ck = load_sims(args.sims), pd.read_csv(args.card_krueger)
    fig = plt.figure(figsize=(11, 8.2), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.85], hspace=0.5, wspace=0.42)
    a, b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    sub = gs[1, :].subgridspec(1, 2, wspace=0.06)
    c = [fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[0, 1])]
    for ax in (a, b, *c):
        style(ax)
    bivariate_panel(a, r)
    shifted_panel(b, r)
    card_krueger_panel(c, ck)
    fig.text(0.01, 0.005, "W2 / floor: Wasserstein-2 distance from the estimated to the true counterfactual sample (n = 3000), "
             "divided by the distance between two halves of the true sample; values below 1 are possible.\n"
             "ε is a fraction of the control sample's total variance.", fontsize=7.5, color=MUTED)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print(args.out)


if __name__ == "__main__":
    main()
