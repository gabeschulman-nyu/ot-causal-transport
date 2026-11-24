"""Medicaid expansion in the ACS: conditional changes-in-changes on workers' (weekly hours, log wage income).

Same sample, groups, periods, hours noise, weighted draws and run kinds (point, state bootstrap, placebo) as
scripts/acs_transport.py, with outcomes in units of the source sd. Covariate cells: sex x age band (26-39, 40-54,
55-64) x education (less than high school; high school diploma or GED), 12 cells. Both directions:
  att: a map learned on the control states (2013 to 2015), applied to treated 2013; effect = treated 2015 minus it.
  atc: a map learned on the treated states, applied to control 2013; effect = it minus control 2015.
The rows the map is applied to are drawn with weights moved to the target's 2015 cell shares, so a change in
composition between the years is not read as an effect.

Methods: DiD given the cells (cell-mean shift); the OT map of Torous et al. without covariates; the OT map on the
residuals of a cell-mean model; entropic plan draws (eps 0.01) on the same residuals; and one OT conditional flow
in (cell, group), fit once per run on both groups, which gives both directions.

Scores: W2 from the counterfactual to the observed 2015 sample over the W2 between two draws of the observed sample
(overall and within cells, weighted by cell share), and differences in means, quantiles, correlation and the share
working 35 hours or more. In the placebo (control states split 10 and 10) the true effect is zero in both
directions.

    OT_DATA_DIR=<data> uv run python scripts/acs_condot.py --task-id 0 --out results/acs_condot     # one task of 80
    uv run python scripts/acs_condot.py --aggregate --out results/acs_condot
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from acs_transport import cells, draw, summaries, workers

from ottransport.cic import Ctx, _location, additive, entropic_draws, entropic_potential, ot_map, w2
from ottransport.flow import fit_flow, transport_rows
from ottransport.runlog import git_commit

YCOLS = ["hours", "log_wage"]
N_POINT, N_BOOT, N_PLACEBO, CHUNK = 10, 100, 50, 2
RUNS = N_POINT + N_BOOT + N_PLACEBO
TASKS = list(range(RUNS // CHUNK))
FLOW = dict(steps=4000, groups=24, batch=128, width=128, depth=3)
EPS = 0.01
N_CELLS = 12
DUMMIES = [f"c{j}" for j in range(1, N_CELLS)]
FEATURES = np.array([[j // 6, (j % 6) // 2 / 2, j % 2] for j in range(N_CELLS)], float)  # female, age band, HS


def add_cells(d):
    band = np.digitize(d.AGEP, [40, 55])
    d["cell"] = 6 * (d.SEX == 2).astype(int) + 2 * band + (d.SCHL >= 16).astype(int)
    for j in range(1, N_CELLS):
        d[f"c{j}"] = (d.cell == j).astype(float)
    return d


def shares(idx, cell, w):
    s = np.bincount(cell[idx], weights=w[idx], minlength=N_CELLS)
    return s / s.sum()


def methods(Y, d, w, src, tgt0, tgt1, n_fit, n_big, n_apply, flow, g_src, rng, seed):
    """Counterfactual draws for the target's 2015 from every method, and the cells of the rows they came from."""
    cell = d.cell.to_numpy()
    reweight = w * (shares(tgt1, cell, w) / np.maximum(shares(tgt0, cell, w), 1e-12))[cell]
    q = draw(tgt0, reweight, n_apply, rng)
    cols = ["y0", "y1", "one", *DUMMIES]
    frame = lambda i: pd.DataFrame(np.column_stack([Y[i], d[cols[2:]].to_numpy()[i]]), columns=cols)  # noqa: E731
    Tq = frame(q)
    ctx = lambda n, wc: Ctx(frame(draw(src[0], w, n, rng)), frame(draw(src[1], w, n, rng)), Tq,  # noqa: E731
                            ["y0", "y1"], wc, seed, True)
    out = {"DiD given x": additive(ctx(n_big, DUMMIES)), "OT map, no x (Torous et al.)": ot_map(ctx(n_fit, ["one"]))}
    c = ctx(n_fit, DUMMIES)
    out["OT map on residuals given x"] = ot_map(c)
    r0, r1, rt, mt = _location(c)
    e = EPS * float(np.trace(np.cov(r0.T)))
    out[f"entropic plan draws given x, eps {EPS}"] = c.out(mt + entropic_draws(r1, entropic_potential(r0, r1, e),
                                                                              e, rt, rng))
    fit, sd = flow
    feats = np.column_stack([FEATURES[cell[q]], np.full(len(q), g_src)])
    out["flow given x and group, OT pairs"] = transport_rows(fit, Y[q] / sd, feats) * sd
    return out, cell[q]


def scores(cf, cf_cell, obs_idx, Y, w, cell, sd, rng):
    a, b = (Y[draw(obs_idx, w, 3000, rng)] / sd for _ in range(2))
    ratio = w2(cf[rng.integers(len(cf), size=3000)] / sd, a) / w2(a, b)
    by_cell, wt = [], shares(obs_idx, cell, w)
    for j in range(N_CELLS):
        oj, cj = obs_idx[cell[obs_idx] == j], cf[cf_cell == j]
        aj, bj = (Y[draw(oj, w, 500, rng)] / sd for _ in range(2))
        by_cell.append(w2(cj[rng.integers(len(cj), size=500)] / sd, aj) / w2(aj, bj))
    return dict(w2_ratio=ratio, w2_cells=float(np.average(by_cell, weights=wt)))


def run_task(task_id, d, n_fit, n_big, n_apply, n_flow):
    d = add_cells(d.dropna(subset=YCOLS).reset_index(drop=True))
    w, cell = d.PWGTP.to_numpy(float), d.cell.to_numpy()
    rows = []
    for r in range(task_id * CHUNK, (task_id + 1) * CHUNK):
        kind, rep = (("point", r) if r < N_POINT else ("boot", r - N_POINT) if r < N_POINT + N_BOOT
                     else ("placebo", r - N_POINT - N_BOOT))
        seed = r
        rng = np.random.default_rng(seed)
        Y = d[YCOLS].to_numpy(float, copy=True)
        Y[:, 0] += rng.uniform(-0.5, 0.5, len(Y))
        ix = cells(d, kind, rng)  # control 2013, control 2015, treated 2013, treated 2015
        sd = Y[ix[0]].std(0)
        t = time.time()
        fl = [draw(i, w, n_flow, rng) for i in ix]
        g0, g1 = np.r_[cell[fl[0]], cell[fl[2]] + N_CELLS], np.r_[cell[fl[1]], cell[fl[3]] + N_CELLS]
        fit, diag = fit_flow(np.vstack([Y[fl[0]], Y[fl[2]]]) / sd, g0, np.vstack([Y[fl[1]], Y[fl[3]]]) / sd, g1,
                             np.column_stack([np.vstack([FEATURES, FEATURES]), np.repeat([0, 1], N_CELLS)]),
                             seed=seed, **FLOW)
        flow_sec = time.time() - t
        for direction, src, tgt0, tgt1, g_src in (("att", ix[:2], ix[2], ix[3], 0), ("atc", ix[2:], ix[0], ix[1], 1)):
            obs = summaries(Y[tgt1], w[tgt1], YCOLS)
            preds, cf_cell = methods(Y, d, w, src, tgt0, tgt1, n_fit, n_big, n_apply, (fit, sd), g_src, rng, seed)
            for method, cf in preds.items():
                sign = 1 if direction == "att" else -1
                row = dict(direction=direction, kind=kind, rep=rep, method=method,
                           **scores(cf, cf_cell, tgt1, Y, w, cell, sd, rng))
                row.update({f"effect_{k}": sign * (obs[k] - v) for k, v in summaries(cf, None, YCOLS).items()})
                row.update({f"observed_{k}": v for k, v in obs.items()})
                if method.startswith("flow"):
                    row.update(flow_sec=flow_sec, flow_best_step=diag["best_step"])
                rows.append(row)
        print(f"{kind} {rep}: {time.time() - t:.0f}s (flow {flow_sec:.0f}s, best step {diag['best_step']})",
              flush=True)
    return pd.DataFrame(rows)


def aggregate(out):
    r = pd.concat([pd.read_csv(p) for p in sorted(out.glob("rows_*.csv"))], ignore_index=True)
    commits = sorted({json.loads(p.read_text())["git_commit"] for p in out.glob("run_metadata_*.json")})
    keys = ["direction", "method"]
    stats = [c for c in r if c.startswith("effect_")] + ["w2_ratio", "w2_cells"]
    long = r.melt(id_vars=keys + ["kind", "rep"], value_vars=stats, var_name="stat").dropna(subset=["value"])
    point = long[long.kind == "point"].groupby(keys + ["stat"]).value.mean().rename("estimate")
    boot = long[long.kind == "boot"].groupby(keys + ["stat"]).value
    pl = long[long.kind == "placebo"].groupby(keys + ["stat"]).value
    summary = pd.concat([point, boot.quantile(0.025).rename("lo"), boot.quantile(0.975).rename("hi"),
                         pl.mean().rename("placebo_mean"), pl.std().rename("placebo_sd"),
                         pl.apply(lambda v: np.sqrt(np.mean(v ** 2))).rename("placebo_rmse"),
                         pl.median().rename("placebo_median")], axis=1).reset_index()
    r.to_csv(out / "runs.csv.gz", index=False)
    summary.round(5).to_csv(out / "summary.csv", index=False)
    meta = json.loads(next(out.glob("run_metadata_*.json")).read_text())
    meta.update(git_commits=commits, n_tasks=len(TASKS))
    meta.pop("git_commit"), meta.pop("task")
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=1))
    for p in list(out.glob("rows_*.csv")) + list(out.glob("run_metadata_*.json")):
        p.unlink()
    show = summary[summary.stat.isin(["effect_mean_hours", "effect_mean_log_wage", "effect_share_35_hours",
                                      "w2_ratio", "w2_cells"])]
    with pd.option_context("display.width", 200):
        print(show.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("results/acs_condot"))
    ap.add_argument("--task-id", type=int)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--n-fit", type=int, default=3000, help="draws per source group-year for the OT maps")
    ap.add_argument("--n-big", type=int, default=50000, help="draws per source group-year for DiD")
    ap.add_argument("--n-apply", type=int, default=20000, help="draws from the target's 2013")
    ap.add_argument("--n-flow", type=int, default=12000, help="draws per group-year for the flow")
    ap.add_argument("--cache", type=Path, help="pickle of load_acs(years=(2013, 2015)), to skip reading the zips")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.aggregate:
        return aggregate(args.out)
    rows = run_task(args.task_id, workers(args.cache), args.n_fit, args.n_big, args.n_apply, args.n_flow)
    rows.to_csv(args.out / f"rows_{args.task_id:03d}.csv", index=False)
    (args.out / f"run_metadata_{args.task_id:03d}.json").write_text(json.dumps(dict(
        git_commit=git_commit(), task=args.task_id, n_fit=args.n_fit, n_big=args.n_big, n_apply=args.n_apply,
        n_flow=args.n_flow, eps=EPS, flow=FLOW, runs=dict(point=N_POINT, boot=N_BOOT, placebo=N_PLACEBO)),
        indent=1))


if __name__ == "__main__":
    main()
