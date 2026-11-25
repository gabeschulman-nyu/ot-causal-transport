"""Held-out evaluation of the ACS methods: predict held-out rows of a group's second year from its own first year.

Each group's map (control or treated, 2013 to 2015) is learned on the rows that are not held out, in both years, and
applied to the held-out first-year rows; the prediction is scored against the held-out second-year rows. The map is
learned within the group, so the test needs no assumption about the effect of the expansion. It measures how well
each method's map generalizes to new rows; whether the groups share a map is what the placebo designs in acs_cic.py
test.

Kinds, 10 splits each:
  rows:   20% of the rows of each group and year, at random.
  states: 20% of each group's states, so the held-out rows come from states the map never saw.
Samples, methods, parts and scores as in acs_cic.py (--aggregate also keeps earlier rows of methods not rerun); the
held-out first-year rows are reweighted to the held-out second year's cell shares. error_* is the observed summary
minus the predicted one, so zero is a perfect prediction.

    OT_DATA_DIR=<data> uv run python scripts/acs_holdout.py --part base --task-id 0 --out results/acs_holdout
    OT_DATA_DIR=<data> uv run python scripts/acs_holdout.py --part entropic --task-id 0 --out results/acs_holdout
    uv run python scripts/acs_holdout.py --aggregate --out results/acs_holdout
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from acs_cic import (DEVICE, EPS, FEATURES, FLOW, METHODS, MIN_CELL, N_CELLS, N_DRAW, PARTS, YCOLS, predict, sample,
                     scores, with_previous)

from ottransport.acs import summaries
from ottransport.flow import fit_flow
from ottransport.runlog import git_commit

KINDS, SPLITS, HOLD, SEED = ("rows", "states"), 10, 0.2, 20_000
RUNS = [(k, r) for k in KINDS for r in range(SPLITS)]
GROUPS = ("control", "treated")


def held_out(d, kind, rng):
    """Boolean mask of the held-out rows."""
    if kind == "rows":
        return rng.random(len(d)) < HOLD
    held = [s for _, x in d.groupby("group") for s in
            rng.permutation(sorted(x.state.unique()))[:max(1, round(HOLD * x.state.nunique()))]]
    return d.state.isin(held).to_numpy()


def run_task(task_id, part):
    kind, rep = RUNS[task_id]
    seed = SEED + task_id
    rng = np.random.default_rng(seed)
    d = sample("main")
    w, cell, coarse = d.PWGTP.to_numpy(float), d.cell.to_numpy(), d.coarse.to_numpy()
    Y = d[YCOLS].to_numpy(float, copy=True)
    Y[:, 0] += rng.uniform(-0.5, 0.5, len(Y))
    held, period, grp = held_out(d, kind, rng), d.period.to_numpy(), (d.group == "treated").to_numpy().astype(int)
    ix = {(g, p, h): np.flatnonzero((grp == g) & (period == p) & (held == h)) for g in (0, 1) for p in (0, 1)
          for h in (False, True)}
    sd = Y[ix[0, 0, False]].std(0)
    Ys = Y / sd
    t = time.time()
    flow, flow_sec = None, np.nan
    if "flow given x and group" in PARTS[part]:
        ctx = np.column_stack([np.vstack([FEATURES, FEATURES]), np.repeat([0, 1], N_CELLS)])
        y0, y1 = np.r_[ix[0, 0, False], ix[1, 0, False]], np.r_[ix[0, 1, False], ix[1, 1, False]]
        flow, _ = fit_flow(Ys[y0], cell[y0] + N_CELLS * grp[y0], Ys[y1], cell[y1] + N_CELLS * grp[y1], ctx,
                           w0=w[y0], w1=w[y1], seed=seed, device=DEVICE, **FLOW)
        flow_sec = time.time() - t
    rows = []
    for g, group in enumerate(GROUPS):
        src, tgt0, tgt1 = (ix[g, 0, False], ix[g, 1, False]), ix[g, 0, True], ix[g, 1, True]
        share = [np.bincount(cell[i], weights=w[i], minlength=N_CELLS) for i in (tgt0, tgt1)]
        rw = w[tgt0] * (share[1] / share[1].sum() / np.maximum(share[0] / share[0].sum(), 1e-12))[cell[tgt0]]
        obs = summaries(Y[tgt1], w[tgt1], YCOLS)
        for method in PARTS[part]:
            mrng = np.random.default_rng([seed, g, METHODS.index(method)])
            t1 = time.time()
            cf = predict(method, Ys, w, cell, coarse, src, tgt0, flow, g, mrng)
            row = dict(kind=kind, rep=rep, group=group, method=method, sec=time.time() - t1,
                       n_held=len(tgt0) + len(tgt1), **scores(cf, rw, tgt0, tgt1, Ys, w, coarse, mrng))
            row.update({f"error_{k}": obs[k] - v for k, v in summaries(cf * sd, rw, YCOLS).items()})
            if method.startswith("flow"):
                row.update(flow_sec=flow_sec)
            rows.append(row)
    rows = pd.DataFrame(rows)
    print(f"{kind} {rep} {part}: {time.time() - t:.0f}s (flow fit {flow_sec:.0f}s); "
          + ", ".join(f"{m} {v:.0f}s" for m, v in rows.groupby("method", sort=False).sec.sum().items()), flush=True)
    return rows


def aggregate(out):
    metas = [json.loads(p.read_text()) for p in sorted(out.glob("run_metadata_*.json"))]
    r = pd.concat([pd.read_csv(p) for p in sorted(out.glob("rows_*.csv"))], ignore_index=True)
    r, method_commits, devices = with_previous(out, r, metas)
    done = r.groupby(["kind", "rep"]).method.nunique()
    if len(done) != len(RUNS) or (done != len(METHODS)).any():
        raise SystemExit(f"incomplete: {len(done)} of {len(RUNS)} runs, {int((done != len(METHODS)).sum())} partial")
    keys = ["kind", "group", "method"]
    stats = [c for c in r if c.startswith("error_")] + ["w2_ratio", "w2_cells"]
    long = r.melt(id_vars=keys + ["rep"], value_vars=stats, var_name="stat").dropna(subset=["value"])
    v = long.groupby(keys + ["stat"]).value
    summary = pd.concat([v.mean().rename("mean"), v.std().rename("sd"),
                         v.apply(lambda x: np.sqrt(np.mean(x ** 2))).rename("rmse")], axis=1).reset_index()
    r.to_csv(out / "runs.csv.gz", index=False)
    summary.round(5).to_csv(out / "summary.csv", index=False)
    meta = dict(metas[0], git_commits=sorted({c for v in method_commits.values() for c in v}),
                method_commits=method_commits, devices=devices, n_runs=len(done))
    for k in ("git_commit", "run", "part", "device"):
        meta.pop(k)
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=1))
    for p in list(out.glob("rows_*.csv")) + list(out.glob("run_metadata_*.json")):
        p.unlink()
    show = summary[summary.stat.isin(["error_mean_hours", "error_mean_log_wage", "error_share_35_hours", "w2_ratio",
                                      "w2_cells"])]
    with pd.option_context("display.width", 200):
        print(show.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("results/acs_holdout"))
    ap.add_argument("--task-id", type=int)
    ap.add_argument("--part", choices=PARTS)
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.aggregate:
        return aggregate(args.out)
    if args.part is None or args.task_id is None:
        ap.error("--part and --task-id are required unless --aggregate")
    tag = f"{args.part}_{args.task_id:03d}"
    run_task(args.task_id, args.part).to_csv(args.out / f"rows_{tag}.csv", index=False)
    (args.out / f"run_metadata_{tag}.json").write_text(json.dumps(dict(
        git_commit=git_commit(), run=RUNS[args.task_id], part=args.part, device=DEVICE, kinds=KINDS, splits=SPLITS,
        hold=HOLD, years=(2013, 2015), n_draw=N_DRAW, min_cell=MIN_CELL, eps=EPS, flow=FLOW), indent=1))


if __name__ == "__main__":
    main()
