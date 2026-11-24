"""Two checks on scripts/acs_condot.py, with the same sample, cells, methods and scores.

within: the exact OT map of Torous et al. within each of the 12 cells (1,000 weighted draws per cell and year from
        the source group, nearest-neighbour extension), on the same runs as acs_condot (the same seeds, so the same
        state resamples and placebo splits).
pre:    a pre-period placebo on the real groups. Periods 2011 and 2013, both before the 2014 expansion, so the
        effect of 2014 is zero in both directions; groups as in the main design (expansion status by 2015). Every
        method of acs_condot plus the within-cell map; 10 full-sample runs and 100 state resamples. Some treated
        states extended Medicaid to low-income adults before 2014 (for example California, Connecticut, the
        District of Columbia, Minnesota, New Jersey and Washington), so the treated group's change from 2011 to 2013
        may include an early effect.

    OT_DATA_DIR=<data> uv run python scripts/acs_condot_checks.py --task-id 0 --out results/acs_condot_checks
    uv run python scripts/acs_condot_checks.py --aggregate --out results/acs_condot_checks
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from acs_condot import (DUMMIES, EPS, FEATURES, FLOW, N_BOOT, N_CELLS, N_PLACEBO, N_POINT, YCOLS, add_cells, scores,
                        shares)
from acs_transport import cells, draw, summaries, workers

from ottransport.acs import analysis_sample, expansion_group
from ottransport.cic import (Ctx, _exact_ot_map, _location, _nn_extend, additive, entropic_draws, entropic_potential,
                             ot_map)
from ottransport.data import load_acs
from ottransport.flow import fit_flow, transport_rows
from ottransport.runlog import git_commit

WITHIN_CHUNK, PRE_CHUNK = 20, 2
PRE_POINT, PRE_BOOT = 10, 100
TASKS = ([("within", k) for k in range((N_POINT + N_BOOT + N_PLACEBO) // WITHIN_CHUNK)]
         + [("pre", k) for k in range((PRE_POINT + PRE_BOOT) // PRE_CHUNK)])
N_CELL = 1000
WITHIN = "OT map within cells"


def pre_workers():
    """Workers in 2011 (period 0) and 2013 (period 1), with the main design's groups."""
    d = analysis_sample(load_acs(years=(2011, 2013)), pre=2011, post=2013)
    d["group"] = d.state.map(expansion_group)
    d["one"] = 1.0
    return d[(d.group != "dropped") & (d.worker == 1)].reset_index(drop=True)


def within_cells(Y, w, cell, src, q, sd, rng):
    out = np.empty((len(q), 2))
    for j in range(N_CELLS):
        a, b = (Y[draw(s[cell[s] == j], w, N_CELL, rng)] / sd for s in src)
        i = cell[q] == j
        out[i] = _nn_extend(a, _exact_ot_map(a, b), Y[q[i]] / sd) * sd
    return out


def predictions(Y, d, w, src, tgt0, tgt1, sd, rng, seed, args, flow=None, g_src=0, only_within=False):
    """Counterfactual draws for the target's 2015 (or 2013) from each method, as in acs_condot.methods, plus the
    within-cell map; the cells of the rows they came from."""
    cell = d.cell.to_numpy()
    reweight = w * (shares(tgt1, cell, w) / np.maximum(shares(tgt0, cell, w), 1e-12))[cell]
    q = draw(tgt0, reweight, args.n_apply, rng)
    out = {WITHIN: within_cells(Y, w, cell, src, q, sd, rng)}
    if only_within:
        return out, cell[q]
    cols = ["y0", "y1", "one", *DUMMIES]
    frame = lambda i: pd.DataFrame(np.column_stack([Y[i], d[cols[2:]].to_numpy()[i]]), columns=cols)  # noqa: E731
    Tq = frame(q)
    ctx = lambda n, wc: Ctx(frame(draw(src[0], w, n, rng)), frame(draw(src[1], w, n, rng)), Tq,  # noqa: E731
                            ["y0", "y1"], wc, seed, True)
    out["DiD given x"] = additive(ctx(args.n_big, DUMMIES))
    out["OT map, no x (Torous et al.)"] = ot_map(ctx(args.n_fit, ["one"]))
    c = ctx(args.n_fit, DUMMIES)
    out["OT map on residuals given x"] = ot_map(c)
    r0, r1, rt, mt = _location(c)
    e = EPS * float(np.trace(np.cov(r0.T)))
    out[f"entropic plan draws given x, eps {EPS}"] = c.out(mt + entropic_draws(r1, entropic_potential(r0, r1, e),
                                                                              e, rt, rng))
    feats = np.column_stack([FEATURES[cell[q]], np.full(len(q), g_src)])
    out["flow given x and group, OT pairs"] = transport_rows(flow, Y[q] / sd, feats) * sd
    return out, cell[q]


def run_task(task_id, args):
    part, k = TASKS[task_id]
    d = workers(args.cache) if part == "within" else pre_workers()
    d = add_cells(d.dropna(subset=YCOLS).reset_index(drop=True))
    w, cell = d.PWGTP.to_numpy(float), d.cell.to_numpy()
    chunk = WITHIN_CHUNK if part == "within" else PRE_CHUNK
    rows = []
    for r in range(k * chunk, (k + 1) * chunk):
        if part == "within":
            kind, rep = (("point", r) if r < N_POINT else ("boot", r - N_POINT) if r < N_POINT + N_BOOT
                         else ("placebo", r - N_POINT - N_BOOT))
            seed = r  # as in acs_condot, so the resampled states and placebo splits match
        else:
            kind, rep = ("point", r) if r < PRE_POINT else ("boot", r - PRE_POINT)
            seed = 10_000 + r
        rng = np.random.default_rng(seed)
        Y = d[YCOLS].to_numpy(float, copy=True)
        Y[:, 0] += rng.uniform(-0.5, 0.5, len(Y))
        ix = cells(d, kind, rng)  # control period 0, control period 1, treated period 0, treated period 1
        sd = Y[ix[0]].std(0)
        t = time.time()
        fit, diag, flow_sec = None, {}, None
        if part == "pre":
            fl = [draw(i, w, args.n_flow, rng) for i in ix]
            g0, g1 = np.r_[cell[fl[0]], cell[fl[2]] + N_CELLS], np.r_[cell[fl[1]], cell[fl[3]] + N_CELLS]
            fit, diag = fit_flow(np.vstack([Y[fl[0]], Y[fl[2]]]) / sd, g0, np.vstack([Y[fl[1]], Y[fl[3]]]) / sd, g1,
                                 np.column_stack([np.vstack([FEATURES, FEATURES]), np.repeat([0, 1], N_CELLS)]),
                                 seed=seed, **FLOW)
            flow_sec = time.time() - t
        for direction, src, tgt0, tgt1, g_src in (("att", ix[:2], ix[2], ix[3], 0), ("atc", ix[2:], ix[0], ix[1], 1)):
            obs = summaries(Y[tgt1], w[tgt1], YCOLS)
            preds, cf_cell = predictions(Y, d, w, src, tgt0, tgt1, sd, rng, seed, args, fit, g_src,
                                         only_within=part == "within")
            sign = 1 if direction == "att" else -1
            for method, cf in preds.items():
                row = dict(check=part, direction=direction, kind=kind, rep=rep, method=method,
                           **scores(cf, cf_cell, tgt1, Y, w, cell, sd, rng))
                row.update({f"effect_{s}": sign * (obs[s] - v) for s, v in summaries(cf, None, YCOLS).items()})
                row.update({f"observed_{s}": v for s, v in obs.items()})
                if method.startswith("flow"):
                    row.update(flow_sec=flow_sec, flow_best_step=diag["best_step"])
                rows.append(row)
        print(f"{part} {kind} {rep}: {time.time() - t:.0f}s", flush=True)
    return pd.DataFrame(rows)


def aggregate(out):
    r = pd.concat([pd.read_csv(p) for p in sorted(out.glob("rows_*.csv"))], ignore_index=True)
    commits = sorted({json.loads(p.read_text())["git_commit"] for p in out.glob("run_metadata_*.json")})
    keys = ["check", "direction", "method"]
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
    ap.add_argument("--out", type=Path, default=Path("results/acs_condot_checks"))
    ap.add_argument("--task-id", type=int)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--n-fit", type=int, default=3000, help="draws per source group-year for the OT maps")
    ap.add_argument("--n-big", type=int, default=50000, help="draws per source group-year for DiD")
    ap.add_argument("--n-apply", type=int, default=20000, help="draws from the target's first year")
    ap.add_argument("--n-flow", type=int, default=12000, help="draws per group-year for the flow")
    ap.add_argument("--cache", type=Path, help="pickle of load_acs(years=(2013, 2015)) for the within check")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.aggregate:
        return aggregate(args.out)
    run_task(args.task_id, args).to_csv(args.out / f"rows_{args.task_id:03d}.csv", index=False)
    (args.out / f"run_metadata_{args.task_id:03d}.json").write_text(json.dumps(dict(
        git_commit=git_commit(), task=TASKS[args.task_id], n_fit=args.n_fit, n_big=args.n_big,
        n_apply=args.n_apply, n_flow=args.n_flow, n_cell=N_CELL, eps=EPS, flow=FLOW,
        runs=dict(within=N_POINT + N_BOOT + N_PLACEBO, pre_point=PRE_POINT, pre_boot=PRE_BOOT)), indent=1))


if __name__ == "__main__":
    main()
