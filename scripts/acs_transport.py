"""Medicaid expansion in the ACS: changes-in-changes estimators on workers' (weekly hours, log wage income).

Group = state's expansion status (treated: expanded by 1 January 2014; control: not by the end of 2015), period =
2013 and 2015, sample = workers in the design of scripts/acs_design.py. Each estimator learns a map from control
2013 to control 2015 and applies it to treated 2013; the effect on the treated is treated 2015 minus the
counterfactual. Person weights enter through weighted draws: maps are fit on draws of --n-fit workers per control
cell (with replacement, probability proportional to PWGTP) and applied to --n-apply draws from treated 2013;
treated 2015 statistics use every worker with weights.

Weekly hours are integers, and 52% of workers report 40; every run adds uniform noise on (-0.5, 0.5) to hours, which
orders workers at random within each value. Specifications cross three choices:
  outcomes: (hours, log wage) or (log wage, log personal income), the second with no atoms;
  scale: outcomes in their own units ("raw") or divided by the source sd ("std"), which changes the OT cost;
  covariates: none, or a linear location model in age, sex, race and ethnicity, marital status and education
  (the map acts on residuals).

Each specification has three kinds of runs:
  point:   the full sample, --point draws; the estimate is their mean.
  boot:    states resampled with replacement within each group, one draw each; 95% percentile intervals. Each
           bootstrap run also has draw noise, which the point estimate averages over, so the intervals are wide.
  placebo: the 20 control states split at random into 10 pseudo-treated and 10 pseudo-control states. The true
           effect is zero, and the W2 distance from the counterfactual to the observed 2015 sample, divided by the
           W2 distance between two draws of the observed sample, measures how well each method transports.

    uv run python scripts/acs_transport.py --task-id 0 --out results/acs_transport     # one task of 208
    uv run python scripts/acs_transport.py --aggregate --out results/acs_transport
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ottransport.acs import analysis_sample
from ottransport.cic import (Ctx, _location, additive, entropic_draws, entropic_map, entropic_potential, ot_map,
                             tensorized_cic, w2)
from ottransport.data import load_acs
from ottransport.runlog import git_commit

PAIRS = {"hours_wage": ["hours", "log_wage"], "wage_income": ["log_wage", "log_income"]}
SPECS = list(itertools.product(PAIRS, ("raw", "std"), ("none", "linear")))
N_POINT, N_BOOT, N_PLACEBO, CHUNK = 10, 200, 50, 10
RUNS = N_POINT + N_BOOT + N_PLACEBO
TASKS = [(s, k) for s in range(len(SPECS)) for k in range(RUNS // CHUNK)]
EPS = (0.01, 0.1)  # entropic regularization, as a fraction of the total variance of the control 2013 residuals
COVARIATES = ["age", "age2", "female", "hispanic", "black", "asian", "other_race", "married", "hs_diploma", "ged"]
QS = (0.1, 0.5, 0.9)


def workers(cache=None):
    d = pd.read_pickle(cache) if cache else load_acs(years=(2013, 2015))
    d = analysis_sample(d)
    d = d[d.worker == 1].copy()
    d["log_income"] = np.log(d.PINCP.where(d.PINCP > 0))
    d["age"] = (d.AGEP - 45) / 10
    d["age2"] = d.age ** 2
    d["female"] = (d.SEX == 2).astype(float)
    d["hispanic"] = (d.HISP > 1).astype(float)
    nh = d.HISP == 1
    d["black"] = (nh & (d.RAC1P == 2)).astype(float)
    d["asian"] = (nh & (d.RAC1P == 6)).astype(float)
    d["other_race"] = (nh & ~d.RAC1P.isin([1, 2, 6])).astype(float)
    d["married"] = (d.MAR == 1).astype(float)
    d["hs_diploma"] = (d.SCHL == 16).astype(float)
    d["ged"] = (d.SCHL == 17).astype(float)
    d["one"] = 1.0
    return d.reset_index(drop=True)


def cells(d, kind, rng):
    """Row indices (with repeats under the bootstrap) of control 2013, control 2015, treated 2013, treated 2015."""
    by_state = {s: x for s, x in d.groupby("state").groups.items()}
    states = {g: sorted(x.state.unique()) for g, x in d.groupby("group")}
    if kind == "boot":
        states = {g: list(rng.choice(s, len(s))) for g, s in states.items()}
    elif kind == "placebo":
        s = list(rng.permutation(states["control"]))
        states = {"treated": s[:len(s) // 2], "control": s[len(s) // 2:]}
    period = d.period.to_numpy()
    out = []
    for g, p in (("control", 0), ("control", 1), ("treated", 0), ("treated", 1)):
        idx = np.concatenate([np.asarray(by_state[s]) for s in states[g]])
        out.append(idx[period[idx] == p])
    return out


def draw(idx, w, n, rng):
    return rng.choice(idx, n, p=w[idx] / w[idx].sum())


def wquantile(x, w, q):
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return x[o][np.minimum(np.searchsorted(cw, q), len(x) - 1)]


def summaries(Y, w, ycols):
    """Means and quantiles of each outcome, the correlation, and the share working 35 hours or more."""
    w = np.ones(len(Y)) if w is None else w
    s = {}
    for j, v in enumerate(ycols):
        s[f"mean_{v}"] = np.average(Y[:, j], weights=w)
        for q in QS:
            s[f"q{int(q * 100)}_{v}"] = wquantile(Y[:, j], w, q)
    m = np.average(Y, axis=0, weights=w)
    cov = np.cov((Y - m).T, aweights=w)
    s["corr"] = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
    if "hours" in ycols:
        s["share_35_hours"] = np.average(Y[:, ycols.index("hours")] >= 34.5, weights=w)
    return s


def estimates(d, Y, wcols, standardize, n_fit, n_big, n_apply, ix, rng, seed):
    """Counterfactual draws for treated 2015 from every method."""
    w = d.PWGTP.to_numpy(float)
    frame = lambda i: pd.DataFrame(np.column_stack([Y[i], d[wcols].to_numpy()[i]]), columns=["y0", "y1", *wcols])
    c0, c1, t0, _ = ix
    Tc = frame(draw(t0, w, n_apply, rng))
    big = Ctx(frame(draw(c0, w, n_big, rng)), frame(draw(c1, w, n_big, rng)), Tc, ["y0", "y1"], wcols, seed,
              standardize)
    fit = Ctx(frame(draw(c0, w, n_fit, rng)), frame(draw(c1, w, n_fit, rng)), Tc, ["y0", "y1"], wcols, seed,
              standardize)
    out = {"DiD": additive(big), "CiC per coordinate": tensorized_cic(big), "OT map (Torous et al.)": ot_map(fit)}
    r0, r1, rt, mt = _location(fit)
    scale = float(np.trace(np.cov(r0.T)))
    for e in EPS:
        g = entropic_potential(r0, r1, e * scale)
        out[f"entropic map, eps {e}"] = fit.out(mt + entropic_map(r1, g, e * scale, rt))
        out[f"entropic plan draws, eps {e}"] = fit.out(mt + entropic_draws(r1, g, e * scale, rt, rng))
    return out


def run_task(task_id, d, n_fit, n_big, n_apply):
    s, k = TASKS[task_id]
    pair, scale, cov = SPECS[s]
    ycols = PAIRS[pair]
    d = d.dropna(subset=ycols).reset_index(drop=True)
    wcols = COVARIATES if cov == "linear" else ["one"]
    w = d.PWGTP.to_numpy(float)
    rows = []
    for r in range(k * CHUNK, (k + 1) * CHUNK):
        kind, rep = (("point", r) if r < N_POINT else ("boot", r - N_POINT) if r < N_POINT + N_BOOT
                     else ("placebo", r - N_POINT - N_BOOT))
        seed = 1000 * s + r
        rng = np.random.default_rng(seed)
        Y = d[ycols].to_numpy(float, copy=True)
        if "hours" in ycols:
            Y[:, ycols.index("hours")] += rng.uniform(-0.5, 0.5, len(Y))
        ix = cells(d, kind, rng)
        obs = summaries(Y[ix[3]], w[ix[3]], ycols)
        sd = Y[ix[0]].std(0)
        a, b = (Y[draw(ix[3], w, 3000, rng)] / sd for _ in range(2))
        floor = w2(a, b)
        t = time.time()
        for method, cf in estimates(d, Y, wcols, scale == "std", n_fit, n_big, n_apply, ix, rng, seed).items():
            row = dict(pair=pair, scale=scale, covariates=cov, kind=kind, rep=rep, method=method,
                       w2_ratio=w2(cf[rng.integers(len(cf), size=3000)] / sd, a) / floor)
            row.update({f"effect_{name}": obs[name] - v for name, v in summaries(cf, None, ycols).items()})
            row.update({f"observed_{name}": v for name, v in obs.items()})
            rows.append(row)
        print(f"{pair} {scale} {cov} {kind} {rep}: {time.time() - t:.0f}s", flush=True)
    return pd.DataFrame(rows)


def aggregate(out):
    r = pd.concat([pd.read_csv(p) for p in sorted(out.glob("rows_*.csv"))], ignore_index=True)
    commits = sorted({json.loads(p.read_text())["git_commit"] for p in out.glob("run_metadata_*.json")})
    keys = ["pair", "scale", "covariates", "method"]
    stats = [c for c in r if c.startswith("effect_")] + ["w2_ratio"]
    long = r.melt(id_vars=keys + ["kind", "rep"], value_vars=stats, var_name="stat").dropna(subset=["value"])
    g = long.groupby(keys + ["stat"])
    point = long[long.kind == "point"].groupby(keys + ["stat"]).value.mean().rename("estimate")
    boot = long[long.kind == "boot"].groupby(keys + ["stat"]).value
    pl = long[long.kind == "placebo"].groupby(keys + ["stat"]).value
    summary = pd.concat([point, boot.quantile(0.025).rename("lo"), boot.quantile(0.975).rename("hi"),
                         pl.mean().rename("placebo_mean"), pl.std().rename("placebo_sd"),
                         pl.apply(lambda v: np.sqrt(np.mean(v ** 2))).rename("placebo_rmse"),
                         pl.median().rename("placebo_median")], axis=1).reset_index()
    assert g.ngroups == len(summary)
    r.to_csv(out / "runs.csv.gz", index=False)
    summary.round(5).to_csv(out / "summary.csv", index=False)
    meta = json.loads(next(out.glob("run_metadata_*.json")).read_text())
    meta.update(git_commits=commits, n_tasks=len(TASKS))
    meta.pop("git_commit"), meta.pop("task")
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=1))
    for p in list(out.glob("rows_*.csv")) + list(out.glob("run_metadata_*.json")):
        p.unlink()
    print(summary[summary.stat.str.startswith("effect_mean")].round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("results/acs_transport"))
    ap.add_argument("--task-id", type=int)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--n-fit", type=int, default=3000, help="draws per control cell for the OT and entropic maps")
    ap.add_argument("--n-big", type=int, default=50000, help="draws per control cell for DiD and CiC")
    ap.add_argument("--n-apply", type=int, default=20000, help="draws from treated 2013")
    ap.add_argument("--cache", type=Path, help="pickle of load_acs(years=(2013, 2015)), to skip reading the zips")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.aggregate:
        return aggregate(args.out)
    rows = run_task(args.task_id, workers(args.cache), args.n_fit, args.n_big, args.n_apply)
    rows.to_csv(args.out / f"rows_{args.task_id:03d}.csv", index=False)
    pair, scale, cov = SPECS[TASKS[args.task_id][0]]
    (args.out / f"run_metadata_{args.task_id:03d}.json").write_text(json.dumps(dict(
        git_commit=git_commit(), task=TASKS[args.task_id], spec=dict(pair=pair, scale=scale, covariates=cov),
        n_fit=args.n_fit, n_big=args.n_big, n_apply=args.n_apply, eps=EPS, covariate_columns=COVARIATES,
        runs=dict(point=N_POINT, boot=N_BOOT, placebo=N_PLACEBO)), indent=1))


if __name__ == "__main__":
    main()
