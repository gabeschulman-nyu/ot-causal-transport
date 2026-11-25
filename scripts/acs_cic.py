"""Medicaid expansion in the ACS: conditional changes-in-changes on workers' weekly hours and log wage income.

Groups: treated states expanded Medicaid by 1 January 2014; control states had not by the end of 2015
(ottransport.acs). Sample: workers (positive usual hours and wage income) among citizens aged 26 to 64 with a high
school diploma, GED or less. Outcomes: usual weekly hours plus uniform(-1/2, 1/2) noise, which breaks the ties at
whole hours (Machado and Santos Silva 2005), and log wage income, in units of the control group's first-year sd.
Covariate cells (48), all fixed before 2014: sex x age band (26-39, 40-54, 55-64) x education (less than high school;
diploma or GED) x race and ethnicity (Hispanic; non-Hispanic white, Black, other).

Designs:
  main: 2013 to 2015. 10 full-sample runs, 100 state resamples (states drawn with replacement within each group) and
        50 placebo splits of the 20 control states into halves of 10, where the true effect is zero.
  pre:  2011 to 2013, both before the expansion, with the main design's groups. 10 full-sample runs and 50 state
        resamples. The effect of the 2014 expansion is zero, but some treated states (for example California,
        Connecticut, the District of Columbia, Minnesota, New Jersey and Washington) covered low-income adults earlier.
Directions:
  att: a map learned on the control group (first year to second) and applied to the treated group's first year;
       effect = treated second year minus the counterfactual.
  atc: a map learned on the treated group and applied to the control group's first year; effect = the counterfactual
       minus the control second year.
The target's first-year rows are reweighted to its second-year cell shares, so a change in composition between the
years is not read as an effect.

Methods, each using every row of the source group:
  DiD given x: the target's outcome plus the source group's change in the mean of its cell.
  OT map, no x (Torous et al.): the exact OT map between the source years, with nearest-neighbour extension. Exact OT
      runs on independent weighted draws of 3,000 rows per year, as many draws as the larger year has rows / 3,000;
      each target row goes through the map of one draw chosen at random.
  OT map within cells: the same within each cell, on draws of up to 3,000 rows.
  entropic map within cells: the entropic map of Pooladian and Niles-Weed (cic.entropic_map) on the same draws, with
      eps 0.01 times the total variance of the draw's first year, as in card_krueger.py and torous_sims.py.
  flow given x and group: one OT conditional flow (flow.py) with conditions (cell, group), fit on both groups with
      person weights in its minibatch draws; one fit gives both directions.
A cell with fewer than 20 source rows in either year borrows its sex x age x education cell for the cell methods.
Each method draws from its own random stream (seeded by the run and the method), so a method's numbers do not depend
on which other methods run with it. The methods run in three parts with the same samples: --part base (DiD and both
exact OT maps), --part flow and --part entropic; the flow and the entropic map use a GPU when one is available.
--aggregate keeps the rows of an earlier runs.csv.gz for every method that the new rows files do not include, so
one part can be rerun alone.

Scores: W2 from the counterfactual to the target's observed second year over the W2 between two draws of the
observed sample (3,000 each), overall and within the 12 sex x age x education cells (500 each, averaged with weights
by share); differences in means, quantiles, correlation and the share working 35 hours or more.

    OT_DATA_DIR=<data> uv run python scripts/acs_cic.py --part base --task-id 0 --out results/acs_cic  # 1 of 220
    OT_DATA_DIR=<data> uv run python scripts/acs_cic.py --part flow --task-id 0 --out results/acs_cic
    OT_DATA_DIR=<data> uv run python scripts/acs_cic.py --part entropic --task-id 0 --out results/acs_cic
    uv run python scripts/acs_cic.py --aggregate --out results/acs_cic
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ottransport.acs import analysis_sample, draw, expansion_group, group_years, summaries
from ottransport.cic import _exact_ot_map, _nn_extend, entropic_map, entropic_potential, w2
from ottransport.data import load_acs
from ottransport.flow import fit_flow, transport_rows
from ottransport.runlog import git_commit

YCOLS = ["hours", "log_wage"]
DESIGNS = {"main": dict(years=(2013, 2015), point=10, boot=100, placebo=50, seed=0),
           "pre": dict(years=(2011, 2013), point=10, boot=50, placebo=0, seed=10_000)}
RUNS = [(g, k, r) for g, s in DESIGNS.items() for k in ("point", "boot", "placebo") for r in range(s[k])]
N_DRAW, MIN_CELL, EPS = 3000, 20, 0.01
FLOW = dict(steps=4000, groups=32, batch=128, width=128, depth=3)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # the flow and Sinkhorn; exact OT runs on the CPU
N_COARSE, N_CELLS = 12, 48
METHODS = ["DiD given x", "OT map, no x (Torous et al.)", "OT map within cells", "entropic map within cells",
           "flow given x and group"]
PARTS = {"base": METHODS[:3], "flow": ["flow given x and group"], "entropic": ["entropic map within cells"]}
# cell = 4 * (6 female + 2 age band + diploma or GED) + race and ethnicity (0 white, 1 Hispanic, 2 Black, 3 other)
FEATURES = np.array([[c // 6, (c % 6) // 2 / 2, c % 2, r == 1, r == 2, r == 3] for c in range(N_COARSE)
                     for r in range(4)], float)


def sample(design):
    pre, post = DESIGNS[design]["years"]
    d = analysis_sample(load_acs(years=(pre, post)), pre=pre, post=post)
    d["group"] = d.state.map(expansion_group)  # status at the end of 2015 in both designs
    d = d[(d.group != "dropped") & (d.worker == 1)].dropna(subset=YCOLS).reset_index(drop=True)
    coarse = 6 * (d.SEX == 2).to_numpy() + 2 * np.digitize(d.AGEP, [40, 55]) + (d.SCHL >= 16).to_numpy()
    nh = d.HISP == 1
    race = np.select([d.HISP > 1, nh & (d.RAC1P == 1), nh & (d.RAC1P == 2)], [1, 0, 2], 3)
    d["coarse"], d["cell"] = coarse.astype(int), (4 * coarse + race).astype(int)
    return d


def by_draws(s0, s1, q, Y, w, rng, fit):
    """Each row of q through the map fit on one of k independent weighted draws of m rows per source year."""
    m = min(N_DRAW, len(s0), len(s1))
    pick = rng.integers(-(-max(len(s0), len(s1)) // m), size=len(q))
    out = np.empty((len(q), Y.shape[1]))
    for j in np.unique(pick):
        i = pick == j
        out[i] = fit(Y[draw(s0, w, m, rng)], Y[draw(s1, w, m, rng)], Y[q[i]])
    return out


def exact(a, b, x):
    return _nn_extend(a, _exact_ot_map(a, b), x)


def entropic(a, b, x):
    e = EPS * float(np.trace(np.cov(a.T)))
    return entropic_map(b, entropic_potential(a, b, e, device=DEVICE), e, x, device=DEVICE)


def per_cell(src, q, cell, coarse, fit):
    """fit(source rows of year 0, of year 1, target rows) within each cell of the target rows."""
    out = np.empty((len(q), len(YCOLS)))
    for j in np.unique(cell[q]):
        i = cell[q] == j
        s = [x[cell[x] == j] for x in src]
        if min(map(len, s)) < MIN_CELL:
            s = [x[coarse[x] == j // 4] for x in src]
        out[i] = fit(*s, q[i])
    return out


def predict(method, Y, w, cell, coarse, src, q, flow, g_src, rng):
    """Counterfactual second-year outcomes for the target rows q from one method, in the units of Y."""
    mean = lambda s: np.average(Y[s], axis=0, weights=w[s])  # noqa: E731
    if method == "DiD given x":
        return per_cell(src, q, cell, coarse, lambda s0, s1, i: Y[i] + mean(s1) - mean(s0))
    if method == "OT map, no x (Torous et al.)":
        return by_draws(*src, q, Y, w, rng, exact)
    if method == "OT map within cells":
        return per_cell(src, q, cell, coarse, lambda s0, s1, i: by_draws(s0, s1, i, Y, w, rng, exact))
    if method == "entropic map within cells":
        return per_cell(src, q, cell, coarse, lambda s0, s1, i: by_draws(s0, s1, i, Y, w, rng, entropic))
    feats = np.column_stack([FEATURES[cell[q]], np.full(len(q), g_src)])
    return np.vstack([transport_rows(flow, Y[q[i]], feats[i]) for i in np.array_split(np.arange(len(q)), 10)])


def scores(cf, rw, q, obs, Y, w, coarse, rng):
    """W2 ratios of the counterfactual (rows q, weights rw) to the observed rows obs, overall and within cells."""
    take = lambda i, n: i[rng.choice(len(i), n, p=rw[i] / rw[i].sum())]  # noqa: E731
    a, b = (Y[draw(obs, w, 3000, rng)] for _ in range(2))
    ratio = w2(cf[take(np.arange(len(q)), 3000)], a) / w2(a, b)
    by_cell = []
    for j in range(N_COARSE):
        oj, i = obs[coarse[obs] == j], np.flatnonzero(coarse[q] == j)
        aj, bj = (Y[draw(oj, w, 500, rng)] for _ in range(2))
        by_cell.append(w2(cf[take(i, 500)], aj) / w2(aj, bj))
    share = np.bincount(coarse[obs], weights=w[obs], minlength=N_COARSE)
    return dict(w2_ratio=ratio, w2_cells=float(np.average(by_cell, weights=share)))


def run_task(task_id, part):
    design, kind, rep = RUNS[task_id]
    s = DESIGNS[design]
    seed = s["seed"] + rep + (kind != "point") * s["point"] + (kind == "placebo") * s["boot"]
    rng = np.random.default_rng(seed)
    d = sample(design)
    w, cell, coarse = d.PWGTP.to_numpy(float), d.cell.to_numpy(), d.coarse.to_numpy()
    Y = d[YCOLS].to_numpy(float, copy=True)
    Y[:, 0] += rng.uniform(-0.5, 0.5, len(Y))
    ix = group_years(d, kind, rng)  # control year 0, control year 1, treated year 0, treated year 1
    sd = Y[ix[0]].std(0)
    Ys = Y / sd
    t = time.time()
    flow, diag, flow_sec = None, {}, np.nan
    if "flow given x and group" in PARTS[part]:
        ctx = np.column_stack([np.vstack([FEATURES, FEATURES]), np.repeat([0, 1], N_CELLS)])
        flow, diag = fit_flow(Ys[np.r_[ix[0], ix[2]]], np.r_[cell[ix[0]], cell[ix[2]] + N_CELLS],
                              Ys[np.r_[ix[1], ix[3]]], np.r_[cell[ix[1]], cell[ix[3]] + N_CELLS], ctx,
                              w0=w[np.r_[ix[0], ix[2]]], w1=w[np.r_[ix[1], ix[3]]], seed=seed, device=DEVICE, **FLOW)
        flow_sec = time.time() - t
    rows = []
    for di, (direction, src, tgt0, tgt1, g_src) in enumerate((("att", ix[:2], ix[2], ix[3], 0),
                                                             ("atc", ix[2:], ix[0], ix[1], 1))):
        share = [np.bincount(cell[i], weights=w[i], minlength=N_CELLS) for i in (tgt0, tgt1)]
        rw = w[tgt0] * (share[1] / share[1].sum() / np.maximum(share[0] / share[0].sum(), 1e-12))[cell[tgt0]]
        obs = summaries(Y[tgt1], w[tgt1], YCOLS)
        sign = 1 if direction == "att" else -1
        for method in PARTS[part]:
            mrng = np.random.default_rng([seed, di, METHODS.index(method)])
            t1 = time.time()
            cf = predict(method, Ys, w, cell, coarse, src, tgt0, flow, g_src, mrng)
            row = dict(design=design, direction=direction, kind=kind, rep=rep, method=method, sec=time.time() - t1,
                       **scores(cf, rw, tgt0, tgt1, Ys, w, coarse, mrng))
            row.update({f"effect_{k}": sign * (obs[k] - v) for k, v in summaries(cf * sd, rw, YCOLS).items()})
            row.update({f"observed_{k}": v for k, v in obs.items()})
            if method.startswith("flow"):
                row.update(flow_sec=flow_sec, flow_best_step=diag["best_step"])
            rows.append(row)
    rows = pd.DataFrame(rows)
    print(f"{design} {kind} {rep} {part}: {time.time() - t:.0f}s (flow fit {flow_sec:.0f}s); "
          + ", ".join(f"{m} {v:.0f}s" for m, v in rows.groupby("method", sort=False).sec.sum().items()), flush=True)
    return rows


def with_previous(out, r, metas):
    """The new rows r plus the rows of out/runs.csv.gz for methods that r does not include, the git commits behind
    each method, and the devices of each part."""
    new = {m: sorted({x["git_commit"] for x in metas}) for m in r.method.unique()}
    devices = {x["part"]: x["device"] for x in metas}
    if not (out / "runs.csv.gz").exists():
        return r, new, devices
    prev = pd.read_csv(out / "runs.csv.gz")
    old = json.loads((out / "run_metadata.json").read_text())
    commits = old.get("method_commits") or {m: old["git_commits"] for m in prev.method.unique()}
    keep = prev[~prev.method.isin(new)]
    return (pd.concat([keep, r], ignore_index=True), {**{m: commits[m] for m in keep.method.unique()}, **new},
            {**old.get("devices", {}), **devices})


def aggregate(out):
    metas = [json.loads(p.read_text()) for p in out.glob("run_metadata_*.json")]
    r = pd.concat([pd.read_csv(p) for p in sorted(out.glob("rows_*.csv"))], ignore_index=True)
    r, method_commits, devices = with_previous(out, r, metas)
    done = r.groupby(["design", "kind", "rep"]).method.nunique()
    if len(done) != len(RUNS) or (done != len(METHODS)).any():
        raise SystemExit(f"incomplete: {len(done)} of {len(RUNS)} runs, {int((done != len(METHODS)).sum())} partial")
    keys = ["design", "direction", "method"]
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
    meta = dict(metas[0])
    commits = sorted({c for v in method_commits.values() for c in v})
    meta.update(git_commits=commits, method_commits=method_commits, devices=devices,
                n_runs=len(done), n_tasks=len(RUNS))
    for k in ("git_commit", "run", "part", "device"):
        meta.pop(k)
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=1))
    for p in list(out.glob("rows_*.csv")) + list(out.glob("run_metadata_*.json")):
        p.unlink()
    show = summary[summary.stat.isin(["effect_mean_hours", "effect_mean_log_wage", "effect_share_35_hours",
                                      "w2_ratio", "w2_cells"])]
    with pd.option_context("display.width", 200):
        print(show.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("results/acs_cic"))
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
        git_commit=git_commit(), run=RUNS[args.task_id], part=args.part, device=DEVICE, designs=DESIGNS,
        n_draw=N_DRAW, min_cell=MIN_CELL, eps=EPS, flow=FLOW), indent=1))


if __name__ == "__main__":
    main()
