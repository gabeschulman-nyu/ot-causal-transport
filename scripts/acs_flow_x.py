"""The OT conditional flow given each worker's own covariates, on the samples of acs_cic.py and acs_holdout.py.

The flow in acs_cic.py conditions on 48 covariate cells. Here the condition is a row's own covariates, all fixed
before 2014: age in years, sex, detailed education (SCHL), Hispanic and Mexican origin, race (Black, Asian, American
Indian or Alaska Native, other or several), citizenship type (born in Puerto Rico or a territory, born abroad to US
parents, naturalized) and the group. Minibatches are drawn within the 12 sex x age band x education cells of each
group and paired by exact OT on outcomes and standardized covariates (flow.fit_flow_x, weight LAM on the covariates),
so a pair can cross the finer cells. One fit per task gives both directions (acs_cic tasks) or both groups
(acs_holdout tasks).

Tasks 0 to 219 repeat acs_cic.py's runs (same samples, same scores, effect_* columns); tasks 220 to 239 repeat
acs_holdout.py's splits (error_* columns). --aggregate writes runs and summaries in the formats of those scripts
(rerun on an aggregated folder, it rebuilds the summaries). Compare with results/acs_cic and results/acs_holdout.

    OT_DATA_DIR=<data> uv run python scripts/acs_flow_x.py --task-id 0 --out results/acs_flow_x
    uv run python scripts/acs_flow_x.py --aggregate --out results/acs_flow_x
"""
import argparse
import json
import time
from pathlib import Path

import acs_cic as C
import acs_holdout as H
import numpy as np
import pandas as pd

from ottransport.acs import group_years, summaries
from ottransport.flow import fit_flow_x, transport_rows
from ottransport.runlog import git_commit

METHOD = "flow given covariates"
LAM = 1.0
FLOW_X = dict(steps=4000, groups=8, batch=256, width=128, depth=3)
TASKS = [("cic", t) for t in range(len(C.RUNS))] + [("holdout", t) for t in range(len(H.RUNS))]


def covariates(d, grp):
    """Standardized row covariates (see the docstring), then the group (0 control, 1 treated) as the last column."""
    r, h = d.RAC1P.to_numpy(), d.HISP.to_numpy()
    x = np.column_stack([d.AGEP, d.SEX == 2, d.SCHL, d.SCHL >= 16, h > 1, h == 2, r == 2, r == 6, np.isin(r, [3, 4, 5]),
                         np.isin(r, [7, 8, 9]), d.CIT == 2, d.CIT == 3, d.CIT == 4]).astype(float)
    return np.column_stack([(x - x.mean(0)) / x.std(0).clip(1e-9), grp])


def fit(Ys, X, w, coarse, grp, src0, src1, seed):
    b = coarse + C.N_COARSE * grp
    f, diag = fit_flow_x(Ys[src0], X[src0], b[src0], Ys[src1], X[src1], b[src1], lam=LAM, w0=w[src0], w1=w[src1],
                         seed=seed, device=C.DEVICE, **FLOW_X)
    return f, diag


def push(f, Ys, X, q):
    return np.vstack([transport_rows(f, Ys[i], X[i]) for i in np.array_split(q, 10)])


def reweight(w, cell, tgt0, tgt1):
    share = [np.bincount(cell[i], weights=w[i], minlength=C.N_CELLS) for i in (tgt0, tgt1)]
    return w[tgt0] * (share[1] / share[1].sum() / np.maximum(share[0] / share[0].sum(), 1e-12))[cell[tgt0]]


def run_cic(task_id):
    """acs_cic.run_task's samples, with the covariate flow in place of the methods."""
    design, kind, rep = C.RUNS[task_id]
    s = C.DESIGNS[design]
    seed = s["seed"] + rep + (kind != "point") * s["point"] + (kind == "placebo") * s["boot"]
    rng = np.random.default_rng(seed)
    d = C.sample(design)
    w, cell, coarse = d.PWGTP.to_numpy(float), d.cell.to_numpy(), d.coarse.to_numpy()
    Y = d[C.YCOLS].to_numpy(float, copy=True)
    Y[:, 0] += rng.uniform(-0.5, 0.5, len(Y))
    ix = group_years(d, kind, rng)
    sd = Y[ix[0]].std(0)
    grp = np.zeros(len(d), int)
    grp[np.r_[ix[2], ix[3]]] = 1  # the task's treated rows (pseudo-treated control states in a placebo)
    Ys, X = Y / sd, covariates(d, grp)
    t = time.time()
    f, diag = fit(Ys, X, w, coarse, grp, np.r_[ix[0], ix[2]], np.r_[ix[1], ix[3]], seed)
    fit_sec = time.time() - t
    rows = []
    for di, (direction, tgt0, tgt1, g_src) in enumerate((("att", ix[2], ix[3], 0), ("atc", ix[0], ix[1], 1))):
        rw = reweight(w, cell, tgt0, tgt1)
        Xq = X.copy()
        Xq[:, -1] = g_src  # push the target's rows through the source group's flow
        cf = push(f, Ys, Xq, tgt0)
        mrng = np.random.default_rng([seed, di, len(C.METHODS)])
        obs = summaries(Y[tgt1], w[tgt1], C.YCOLS)
        row = dict(design=design, direction=direction, kind=kind, rep=rep, method=METHOD, flow_sec=fit_sec,
                   flow_best_step=diag["best_step"], **C.scores(cf, rw, tgt0, tgt1, Ys, w, coarse, mrng))
        sign = 1 if direction == "att" else -1
        row.update({f"effect_{k}": sign * (obs[k] - v) for k, v in summaries(cf * sd, rw, C.YCOLS).items()})
        row.update({f"observed_{k}": v for k, v in obs.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def run_holdout(task_id):
    """acs_holdout.run_task's samples, with the covariate flow."""
    kind, rep = H.RUNS[task_id]
    seed = H.SEED + task_id
    rng = np.random.default_rng(seed)
    d = C.sample("main")
    w, cell, coarse = d.PWGTP.to_numpy(float), d.cell.to_numpy(), d.coarse.to_numpy()
    Y = d[C.YCOLS].to_numpy(float, copy=True)
    Y[:, 0] += rng.uniform(-0.5, 0.5, len(Y))
    held, period, grp = H.held_out(d, kind, rng), d.period.to_numpy(), (d.group == "treated").to_numpy().astype(int)
    ix = {(g, p, h): np.flatnonzero((grp == g) & (period == p) & (held == h)) for g in (0, 1) for p in (0, 1)
          for h in (False, True)}
    sd = Y[ix[0, 0, False]].std(0)
    Ys, X = Y / sd, covariates(d, grp)
    t = time.time()
    f, diag = fit(Ys, X, w, coarse, grp, np.r_[ix[0, 0, False], ix[1, 0, False]],
                  np.r_[ix[0, 1, False], ix[1, 1, False]], seed)
    fit_sec = time.time() - t
    rows = []
    for g, group in enumerate(H.GROUPS):
        tgt0, tgt1 = ix[g, 0, True], ix[g, 1, True]
        rw = reweight(w, cell, tgt0, tgt1)
        cf = push(f, Ys, X, tgt0)
        mrng = np.random.default_rng([seed, g, len(C.METHODS)])
        obs = summaries(Y[tgt1], w[tgt1], C.YCOLS)
        row = dict(kind=kind, rep=rep, group=group, method=METHOD, n_held=len(tgt0) + len(tgt1), flow_sec=fit_sec,
                   flow_best_step=diag["best_step"], **C.scores(cf, rw, tgt0, tgt1, Ys, w, coarse, mrng))
        row.update({f"error_{k}": obs[k] - v for k, v in summaries(cf * sd, rw, C.YCOLS).items()})
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(out):
    """summary_cic.csv and summary_holdout.csv, in the formats of acs_cic.py and acs_holdout.py."""
    r = pd.read_csv(out / "runs_cic.csv.gz")
    keys = ["design", "direction", "method"]
    stats = [c for c in r if c.startswith("effect_")] + ["w2_ratio", "w2_cells"]
    long = r.melt(id_vars=keys + ["kind", "rep"], value_vars=stats, var_name="stat").dropna(subset=["value"])
    g = {k: long[long.kind == k].groupby(keys + ["stat"]).value for k in ("point", "boot", "placebo")}
    pd.concat([g["point"].mean().rename("estimate"), g["boot"].quantile(0.025).rename("lo"),
               g["boot"].quantile(0.975).rename("hi"), g["placebo"].mean().rename("placebo_mean"),
               g["placebo"].std().rename("placebo_sd"),
               g["placebo"].apply(lambda v: np.sqrt(np.mean(v ** 2))).rename("placebo_rmse"),
               g["placebo"].median().rename("placebo_median")], axis=1).reset_index().round(5).to_csv(
        out / "summary_cic.csv", index=False)
    r = pd.read_csv(out / "runs_holdout.csv.gz")
    keys = ["kind", "group", "method"]
    stats = [c for c in r if c.startswith("error_")] + ["w2_ratio", "w2_cells"]
    v = r.melt(id_vars=keys + ["rep"], value_vars=stats, var_name="stat").groupby(keys + ["stat"]).value
    pd.concat([v.mean().rename("mean"), v.std().rename("sd"), v.apply(lambda x: np.sqrt(np.mean(x ** 2))).rename(
        "rmse")], axis=1).reset_index().round(5).to_csv(out / "summary_holdout.csv", index=False)
    meta = json.loads((out / "run_metadata.json").read_text())
    (out / "run_metadata.json").write_text(json.dumps(dict(meta, summary_commit=git_commit()), indent=1))


def aggregate(out):
    files = sorted(out.glob("rows_*.csv"))
    if not files and (out / "runs_cic.csv.gz").exists():
        return summarize(out)
    if len(files) != len(TASKS):
        raise SystemExit(f"incomplete: {len(files)} of {len(TASKS)} tasks")
    metas = [json.loads(p.read_text()) for p in sorted(out.glob("run_metadata_*.json"))]
    for part in ("cic", "holdout"):
        r = pd.concat([pd.read_csv(p) for p in files if p.name.startswith(f"rows_{part}_")], ignore_index=True)
        r.to_csv(out / f"runs_{part}.csv.gz", index=False)
    meta = dict(metas[0], git_commits=sorted({m["git_commit"] for m in metas}), n_tasks=len(files))
    for k in ("git_commit", "task"):
        meta.pop(k)
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=1))
    for p in files + list(out.glob("run_metadata_*.json")):
        p.unlink()
    summarize(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("results/acs_flow_x"))
    ap.add_argument("--task-id", type=int)
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.aggregate:
        return aggregate(args.out)
    part, t = TASKS[args.task_id]
    t0 = time.time()
    rows = run_cic(t) if part == "cic" else run_holdout(t)
    rows.to_csv(args.out / f"rows_{part}_{t:03d}.csv", index=False)
    (args.out / f"run_metadata_{part}_{t:03d}.json").write_text(json.dumps(dict(
        git_commit=git_commit(), task=TASKS[args.task_id], device=C.DEVICE, lam=LAM, flow=FLOW_X), indent=1))
    print(f"{part} {t}: {time.time() - t0:.0f}s, flow fit {rows.flow_sec.iloc[0]:.0f}s", flush=True)


if __name__ == "__main__":
    main()
