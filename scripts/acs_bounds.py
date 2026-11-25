"""Bounds on the ACS effects on weekly hours under the discrete changes-in-changes model (Athey and Imbens 2006).

Usual weekly hours are whole numbers. acs_cic.py breaks the ties with uniform(-1/2, 1/2) noise, which assumes that
the unobserved rank U is independent of the group given hours. Without that assumption the model identifies only
bounds on the counterfactual distribution (cic.discrete_cic_cdfs). Within each of the 48 cells of acs_cic.py, with
the same borrowing of the sex x age x education cell when a source cell has fewer than 20 rows in a year, the
weighted empirical distributions of hours in the source group's two years and the target's first year give a lower
and an upper bound on the target's counterfactual CDF and the point identified under that independence. The cells
are combined with the target's second-year cell shares, as acs_cic.py reweights the target's first-year rows.
Estimands: mean hours and the share working 35 hours or more. Effects as in acs_cic.py (att: treated second year
minus the counterfactual; atc: the counterfactual minus the control second year).

Runs: the runs of acs_cic.py with the same states drawn, with one full-sample run per design since the bounds use
no noise. summary.csv, per design, direction and estimand: the bounds and the point on the full sample, a 95%
interval for the identified set (2.5% quantile of the lower bound and 97.5% quantile of the upper bound over state
resamples), a 95% interval for the point, and over placebo splits the share of bounds that contain zero, the mean
width and the mean and sd of the point. within_bounds.csv: for each method in the --compare runs files, the share
of its runs whose effect lies within the bounds of the same run (all full-sample runs against the one full-sample
run).

    OT_DATA_DIR=<data> uv run python scripts/acs_bounds.py --out results/acs_bounds
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from acs_cic import DESIGNS, MIN_CELL, N_CELLS, RUNS, sample

from ottransport.acs import group_years
from ottransport.cic import discrete_cic_cdfs
from ottransport.runlog import git_commit

ESTIMANDS = ("mean_hours", "share_35_hours")
COMPARE = [Path("results/acs_cic/runs.csv.gz"), Path("results/acs_flow_x/runs_cic.csv.gz")]


def estimands(F):
    """Mean and share at 35 or more of the CDF F on the grid 0, 1, 2, ..."""
    return np.sum(np.arange(len(F)) * np.diff(np.r_[0.0, F])), 1 - F[34]


def run(d, design, kind, rep):
    s = DESIGNS[design]
    rng = np.random.default_rng(s["seed"] + rep + (kind != "point") * s["point"] + (kind == "placebo") * s["boot"])
    rng.uniform(-0.5, 0.5, len(d))  # the noise draw of acs_cic.run_task, so the same states are drawn
    ix = group_years(d, kind, rng)
    H, w, cell, coarse = d.hours.to_numpy(int), d.PWGTP.to_numpy(float), d.cell.to_numpy(), d.coarse.to_numpy()
    grid = max(100, H.max() + 1)
    pmf = lambda i: np.bincount(H[i], weights=w[i], minlength=grid)  # noqa: E731
    rows = []
    for direction, src, tgt0, tgt1 in (("att", ix[:2], ix[2], ix[3]), ("atc", ix[2:], ix[0], ix[1])):
        share = np.bincount(cell[tgt1], weights=w[tgt1], minlength=N_CELLS)
        F, total = np.zeros((3, grid)), 0.0
        for j in np.unique(cell[tgt0]):
            sj = [x[cell[x] == j] for x in src]
            if min(map(len, sj)) < MIN_CELL:
                sj = [x[coarse[x] == j // 4] for x in src]
            F += share[j] * np.array(discrete_cic_cdfs(pmf(sj[0]), pmf(sj[1]), pmf(tgt0[cell[tgt0] == j])))
            total += share[j]
        cf = np.array([estimands(f) for f in F / total])  # rows: lower CDF, point, upper CDF
        obs = np.average(H[tgt1], weights=w[tgt1]), np.average(H[tgt1] >= 35, weights=w[tgt1])
        sign = 1 if direction == "att" else -1
        for k, name in enumerate(ESTIMANDS):
            eff = sign * (obs[k] - cf[:, k])
            rows.append(dict(design=design, direction=direction, kind=kind, rep=rep, stat=f"effect_{name}",
                             lower=eff.min(), point=eff[1], upper=eff.max(), observed=obs[k]))
    return rows


def summarize(r):
    keys = ["design", "direction", "stat"]
    full = r[r.kind == "point"].set_index(keys)[["lower", "point", "upper"]]
    boot, pl = r[r.kind == "boot"].groupby(keys), r[r.kind == "placebo"].groupby(keys)
    return pd.concat([full, boot.lower.quantile(0.025).rename("set_lo"), boot.upper.quantile(0.975).rename("set_hi"),
                      boot.point.quantile(0.025).rename("point_lo"), boot.point.quantile(0.975).rename("point_hi"),
                      pl.apply(lambda x: ((x.lower <= 0) & (x.upper >= 0)).mean()).rename("placebo_covers_0"),
                      pl.apply(lambda x: (x.upper - x.lower).mean()).rename("placebo_width"),
                      pl.point.mean().rename("placebo_point_mean"), pl.point.std().rename("placebo_point_sd")],
                     axis=1).reset_index()


def within(r, paths):
    """Share of each method's runs whose effect lies within the bounds of the same run."""
    out = []
    for p in paths:
        m = pd.read_csv(p)
        m = m.melt(id_vars=["design", "direction", "kind", "rep", "method"], value_vars=[f"effect_{e}" for e in
                                                                                       ESTIMANDS], var_name="stat")
        m.loc[m.kind == "point", "rep"] = 0
        j = m.merge(r, on=["design", "direction", "kind", "rep", "stat"], validate="many_to_one")
        j["inside"] = (j.value >= j.lower - 1e-9) & (j.value <= j.upper + 1e-9)
        out.append(j.groupby(["design", "direction", "method", "stat", "kind"]).inside.mean().rename("share_within")
                   .reset_index().assign(source=str(p)))
    return pd.concat(out, ignore_index=True)


def meta_commits(p):
    m = json.loads((p.parent / "run_metadata.json").read_text())
    return m.get("git_commits") or m.get("git_commit")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("results/acs_bounds"))
    ap.add_argument("--compare", type=Path, nargs="*", default=COMPARE)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for design in DESIGNS:
        d = sample(design)
        for g, kind, rep in RUNS:
            if g == design and not (kind == "point" and rep > 0):
                rows += run(d, design, kind, rep)
        print(f"{design}: {len(d)} rows, {sum(x['design'] == design for x in rows) // 4} runs", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(args.out / "runs.csv.gz", index=False)
    summary = summarize(r)
    summary.round(5).to_csv(args.out / "summary.csv", index=False)
    compare = [p for p in args.compare if p.exists()]
    if compare:
        within(r, compare).round(4).to_csv(args.out / "within_bounds.csv", index=False)
    (args.out / "run_metadata.json").write_text(json.dumps(dict(
        git_commit=git_commit(), designs=DESIGNS, min_cell=MIN_CELL, compare={str(p): meta_commits(p) for p in compare}), indent=1))
    with pd.option_context("display.width", 200):
        print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
