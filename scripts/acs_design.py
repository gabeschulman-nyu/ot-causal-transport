"""Medicaid expansion in the ACS: sample sizes, the coverage and employment first stage, and the worker outcomes.

uv run python scripts/acs_design.py --out results/acs_design
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ottransport.acs import BINARY, EXPANDED_2014, EXPANDED_2014_LATE, EXPANDED_2015, analysis_sample, did
from ottransport.data import load_acs
from ottransport.runlog import git_commit


def weighted_quantiles(x, w, qs):
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return [x[o][np.searchsorted(cw, q)] for q in qs]


def worker_summary(d):
    rows = []
    for (g, p), x in d[d.worker == 1].groupby(["group", "period"]):
        w = x.PWGTP.to_numpy(float)
        row = dict(group=g, period=p, n=len(x), weighted=w.sum(), share_40_hours=np.average(x.hours == 40, weights=w),
                   corr_hours_log_wage=np.corrcoef(x.hours, x.log_wage)[0, 1])
        for v in ("hours", "log_wage"):
            row[f"{v}_mean"] = np.average(x[v], weights=w)
            for q, val in zip((0.1, 0.5, 0.9), weighted_quantiles(x[v].to_numpy(), w, (0.1, 0.5, 0.9))):
                row[f"{v}_q{int(q * 100)}"] = val
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("results/acs_design"))
    ap.add_argument("--reps", type=int, default=1000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    d = analysis_sample(load_acs(years=(2013, 2015)))
    sizes = d.groupby(["group", "period"]).agg(n=("PWGTP", "size"), weighted=("PWGTP", "sum"),
                                                workers=("worker", "sum"), states=("state", "nunique"))
    first_stage = pd.DataFrame([did(d, y, reps=args.reps) for y in [*BINARY, "worker"]])
    workers = worker_summary(d)
    sizes.to_csv(args.out / "sample_sizes.csv")
    first_stage.round(4).to_csv(args.out / "first_stage_did.csv", index=False)
    workers.round(4).to_csv(args.out / "worker_outcomes.csv", index=False)
    (args.out / "run_metadata.json").write_text(json.dumps(dict(
        git_commit=git_commit(), years=[2013, 2015], reps=args.reps, treated=EXPANDED_2014,
        dropped=EXPANDED_2014_LATE + EXPANDED_2015,
        sample="citizens aged 26-64, SCHL <= 17; workers have WKHP > 0 and WAGP > 0"), indent=1))
    with pd.option_context("display.width", 200):
        print(sizes, first_stage.round(4), workers.round(3), sep="\n\n")


if __name__ == "__main__":
    main()
