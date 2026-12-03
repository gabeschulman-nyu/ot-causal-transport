"""Transporting four mixed outcomes of the ACS Medicaid-expansion sample, working or not: the OT conditional flow on
embedded outcomes with a classifier decoder, against exact OT maps, scored where the truth is observed, and the ATT and
ATC of the 2014 expansion.

Sample (ottransport.acs.analysis_sample_all): citizens aged 26 to 64 with a high school diploma, GED or less, in states
that expanded Medicaid by 1 January 2014 (treated) or had not by the end of 2015 (control), working or not. Outcomes
over the last 12 months: usual weekly hours (0 if not working), annual earnings (wages plus self-employment income, 0
if not working), weeks worked (0 if not working, then 6 bins) and insurance type (uninsured, Medicaid, other coverage).
Covariates of each row, standardized: age, sex, detailed education, Hispanic and Mexican origin, race, citizenship
type, then the group.

Embedding (ottransport.mixed): hours and weeks are ordered levels and earnings a ranked amount, each level embedded at
the middle of its slice of standard normal quantiles plus Gaussian noise; each insurance type is one of three equally
spaced points plus noise.
Decoding: a classifier draw for hours, weeks and insurance, the slice for earnings; 0 hours means not working, which
sets weeks and earnings to 0, and working rows draw weeks from the worked bins.

Methods, all fit only on rows that are never scored:
  no change: the target's first-year rows as they are; the scale of the change to recover.
  OT map within cells: exact OT on the embedded outcomes within each of the 48 sex x age band x education x race and
      ethnicity cells (a cell under 20 source rows uses its sex x age x education cell), on weighted draws of up to
      3,000 rows per year, nearest-neighbour extension; each row takes its match's observed outcomes.
  OT map given covariates: exact OT on (embedded outcomes, covariates) within the 12 sex x age x education cells.
  flow: the OT conditional flow given covariates (ottransport.mixed.fit_embedded_flow; minibatches within the 12
      cells of each group, paired by exact OT on the same joint cost, embedded with fresh noise at each step), decoded
      as above.

Accuracy designs, 10 repetitions each; the target is observed:
  rows, states, cells: hold out 20% of the rows of each group and year, 20% of each group's states, or 3 of the 12
      sex x age x education cells. Each group's own change (2013 to 2015) is learned on the rest, by one fit on both
      groups' training rows, and applied to its held-out 2013 rows; the truth is its held-out 2015 rows.
  placebo: control states split at random into a pseudo-treated and a control half, 2013 to 2015; ATT and ATC
      directions, true effect zero.
  pre: 2011 to 2013 with the expansion groups, states resampled within each group; ATT and ATC directions.
  In placebo and pre each direction fits on its source group alone.
Effect design, 20 repetitions: 2013 to 2015 with the expansion groups; repetition 0 uses the states as they are,
  repetitions 1 to 19 resample states within each group. ATT: observed treated 2015 minus treated 2013 through the
  control change; ATC: control 2013 through the treated change minus observed control 2015. The difference in
  differences of each summary is the reference.
The target's first-year rows are reweighted to its second-year shares of the 48 cells. Errors are observed minus
predicted summaries. TV of the joint law of (hours band, weeks bin, insurance, earnings band), overall and averaged
within the 12 sex x age x education cells, each with the TV of a same-size draw of the true rows as its floor.

One task = one design repetition (70).

    OT_DATA_DIR=<data> uv run python scripts/acs_mixed.py --task-id 0 --out results/acs_mixed  # 1 of 70
    uv run python scripts/acs_mixed.py --aggregate --out results/acs_mixed
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ottransport.acs import analysis_sample_all, draw, expansion_group, group_years, wquantile
from ottransport.data import load_acs
from ottransport.mixed import Decoder, OutcomeEmbedding, fit_embedded_flow, ot_match
from ottransport.runlog import git_commit

YCOLS = ["hours", "earnings", "weeks", "insurance"]
KINDS = ["ordered", "ranked", "ordered", "categorical"]
WORK = (0, [1, 2], [2])  # 0 hours = not working: earnings and weeks 0; working rows draw weeks from bins 1 to 6
DESIGNS = {"rows": (2013, 2015), "states": (2013, 2015), "cells": (2013, 2015), "placebo": (2013, 2015),
           "pre": (2011, 2013), "effect": (2013, 2015)}
ACCURACY = ["rows", "states", "cells", "placebo", "pre"]
REPS = {dz: 20 if dz == "effect" else 10 for dz in DESIGNS}
TASKS = [(dz, r) for dz in DESIGNS for r in range(REPS[dz])]
HOLD, HOLD_CELLS, SEED, LAM = 0.2, 3, 40_000, 1.0
N_DRAW, MIN_CELL = 3000, 20
FLOW_X = dict(steps=4000, groups=8, batch=256, width=128, depth=3)
DECODER = dict(steps=3000, batch=4096)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_COARSE, N_CELLS = 12, 48
GROUPS = ("control", "treated")
STATS = ["share_working", "mean_hours", "share_40_hours", "share_50_weeks", "mean_earnings", "median_earnings_workers",
         "share_uninsured", "share_medicaid"]
TVS = ["tv_joint", "tv_cells"]
METHODS = ["no change", "OT map within cells", "OT map given covariates", "flow"]
EFFECT_STATS = ["share_medicaid", "share_uninsured", "share_working", "mean_hours", "mean_earnings", "share_40_hours"]


def sample(years):
    pre, post = years
    d = analysis_sample_all(load_acs(years=years), pre=pre, post=post)
    d["group"] = d.state.map(expansion_group)  # status at the end of 2015 in every design
    d = d[d.group != "dropped"].reset_index(drop=True)
    coarse = 6 * (d.SEX == 2).to_numpy() + 2 * np.digitize(d.AGEP, [40, 55]) + (d.SCHL >= 16).to_numpy()
    nh = d.HISP == 1
    race = np.select([d.HISP > 1, nh & (d.RAC1P == 1), nh & (d.RAC1P == 2)], [1, 0, 2], 3)
    d["coarse"], d["cell"] = coarse.astype(int), (4 * coarse + race).astype(int)
    return d


def covariates(d, grp):
    r, h = d.RAC1P.to_numpy(), d.HISP.to_numpy()
    x = np.column_stack([d.AGEP, d.SEX == 2, d.SCHL, d.SCHL >= 16, h > 1, h == 2, r == 2, r == 6, np.isin(r, [3, 4, 5]),
                         np.isin(r, [7, 8, 9]), d.CIT == 2, d.CIT == 3, d.CIT == 4]).astype(float)
    x = (x - x.mean(0)) / x.std(0).clip(1e-9)
    return np.column_stack([x, grp])


def held_out(d, kind, rng):
    if kind == "rows":
        return rng.random(len(d)) < HOLD
    if kind == "cells":
        return np.isin(d.coarse.to_numpy(), rng.choice(N_COARSE, HOLD_CELLS, replace=False))
    held = [s for _, x in d.groupby("group") for s in
            rng.permutation(sorted(x.state.unique()))[:max(1, round(HOLD * x.state.nunique()))]]
    return d.state.isin(held).to_numpy()


def splits(design, rep, d, rng):
    """Training rows by (group, period); evaluations (label, source group, source rows of periods 0 and 1, target
    rows of periods 0 and 1); and each row's group (the pseudo-treated half in the placebo)."""
    period = d.period.to_numpy()
    if design in ("rows", "states", "cells"):
        held, grp = held_out(d, design, rng), (d.group == "treated").to_numpy().astype(int)
        ix = {(g, p, h): np.flatnonzero((grp == g) & (period == p) & (held == h)) for g in (0, 1) for p in (0, 1)
              for h in (False, True)}
        train = {(g, p): ix[g, p, False] for g in (0, 1) for p in (0, 1)}
        evals = [(GROUPS[g], g, (ix[g, 0, False], ix[g, 1, False]), (ix[g, 0, True], ix[g, 1, True])) for g in (0, 1)]
        return train, evals, grp
    kind = "placebo" if design == "placebo" else "full" if design == "effect" and rep == 0 else "boot"
    c0, c1, t0, t1 = group_years(d, kind, rng)
    grp = np.zeros(len(d), int)
    grp[np.r_[t0, t1]] = 1
    train = {(0, 0): c0, (0, 1): c1, (1, 0): t0, (1, 1): t1}
    return train, [("att", 0, (c0, c1), (t0, t1)), ("atc", 1, (t0, t1), (c0, c1))], grp


def match_by_draws(s0, s1, Q, J, w, rng):
    """For each row of Q, the source period-1 row it is sent to by the exact OT map of one of k independent weighted
    draws of m rows per source period (J: the coordinates of every row)."""
    m = min(N_DRAW, len(s0), len(s1))
    pick = rng.integers(-(-max(len(s0), len(s1)) // m), size=len(Q))
    out = np.empty(len(Q), int)
    for k in np.unique(pick):
        i = pick == k
        a, b = draw(s0, w, m, rng), draw(s1, w, m, rng)
        out[i] = b[ot_match(J[a], J[b], Q[i])]
    return out


def match_in_levels(src, q, J, Jq, w, levels, rng):
    """Exact OT matches of the query rows q within nested labels `levels` (finest first): each query's finest label
    with at least MIN_CELL source rows in both periods, or all source rows if none has. Queries that land on the same
    source rows are matched together."""
    lev, val = np.full(len(q), len(levels)), np.zeros(len(q), int)  # resolved level (len(levels): all) and label
    for j in np.unique(levels[0][q]):
        i = levels[0][q] == j
        for k, lab in enumerate(levels):
            if min(np.sum(lab[x] == lab[q[i][0]]) for x in src) >= MIN_CELL:
                lev[i], val[i] = k, lab[q[i][0]]
                break
    out = np.empty(len(q), int)
    for k, v in sorted(set(zip(lev.tolist(), val.tolist()))):
        i = (lev == k) & (val == v)
        s = [x[levels[k][x] == v] for x in src] if k < len(levels) else list(src)
        out[i] = match_by_draws(*s, Jq[i], J, w, rng)
    return out


def reweight(w, cell, tgt0, tgt1):
    share = [np.bincount(cell[i], weights=w[i], minlength=N_CELLS) for i in (tgt0, tgt1)]
    return w[tgt0] * (share[1] / share[1].sum() / np.maximum(share[0] / share[0].sum(), 1e-12))[cell[tgt0]]


def summaries(Y, w):
    h, e, wk, ins = Y.T
    avg = lambda v: float(np.average(v, weights=w))  # noqa: E731
    work = h > 0
    return dict(share_working=avg(work), mean_hours=avg(h), share_40_hours=avg(h == 40), share_50_weeks=avg(wk == 6),
                mean_earnings=avg(e) / 1000, median_earnings_workers=float(wquantile(e[work], w[work], 0.5)) / 1000,
                share_uninsured=avg(ins == 0), share_medicaid=avg(ins == 1))


def joint(Y, w):
    """Weighted law of hours band (0, 1-34, 35-39, 40, 41-49, 50+) x weeks (7) x insurance (3) x earnings band
    (zero or less, up to $20k, up to $40k, more), 504 cells."""
    hb = np.digitize(Y[:, 0], [0.5, 34.5, 39.5, 40.5, 49.5])
    eb = np.digitize(Y[:, 1], [0.5, 20_000, 40_000])
    k = ((hb * 7 + np.rint(Y[:, 2]).astype(int)) * 3 + np.rint(Y[:, 3]).astype(int)) * 4 + eb
    p = np.bincount(k, weights=w, minlength=504)
    return p / p.sum()


def tv(Yp, wp, Yo, wo):
    return 0.5 * np.abs(joint(Yp, wp) - joint(Yo, wo)).sum()


def tv_within(Yp, wp, gp, Yo, wo, go):
    """TV of the joint law within each label, averaged with the observed rows' weights."""
    out, tot = 0.0, 0.0
    for k in np.unique(go):
        i, j = gp == k, go == k
        if i.any() and wp[i].sum() > 0:
            out += wo[j].sum() * tv(Yp[i], wp[i], Yo[j], wo[j])
            tot += wo[j].sum()
    return out / tot


def scores(cf, rw, Y, w, tgt0, tgt1, coarse, rng):
    f = draw(tgt1, w, len(tgt0), rng)
    one = np.ones(len(f))
    return dict(tv_joint=tv(cf, rw, Y[tgt1], w[tgt1]), floor_tv_joint=tv(Y[f], one, Y[tgt1], w[tgt1]),
                tv_cells=tv_within(cf, rw, coarse[tgt0], Y[tgt1], w[tgt1], coarse[tgt1]),
                floor_tv_cells=tv_within(Y[f], one, coarse[f], Y[tgt1], w[tgt1], coarse[tgt1]))


def run_task(task_id):
    design, rep = TASKS[task_id]
    seed = SEED + 100 * list(DESIGNS).index(design) + rep
    rng = np.random.default_rng(seed)
    d = sample(DESIGNS[design])
    w, cell, coarse = d.PWGTP.to_numpy(float), d.cell.to_numpy(), d.coarse.to_numpy()
    Y = d[YCOLS].to_numpy(float)
    train, evals, grp = splits(design, rep, d, rng)
    X = covariates(d, grp)
    block = coarse + N_COARSE * grp
    fits = {}
    keys = {g: (0, 1) for g in (0, 1)} if design in ("rows", "states", "cells") else {g: (g,) for g in (0, 1)}
    for gs in sorted(set(keys.values())):
        y0, y1 = (np.concatenate([train[g, p] for g in gs]) for p in (0, 1))
        tr, ref = np.r_[y0, y1], np.arange(len(train[gs[0], 0]))
        embeddings = {"flow": OutcomeEmbedding(Y[tr], KINDS, w=w[tr], ref=ref, work=WORK, seed=seed)}
        fit = dict(embeddings=embeddings, flows={}, ex={})
        for name, emb in embeddings.items():
            t = time.time()
            flow, diag = fit_embedded_flow(Y[y0], X[y0], block[y0], Y[y1], X[y1], block[y1], embed=emb.encode,
                                           lam=LAM, w0=w[y0], w1=w[y1], seed=seed + 7 * gs[0], device=DEVICE, **FLOW_X)
            fit["flows"][name] = flow
            fit["ex"][name] = dict(flow_sec=time.time() - t, flow_best_step=diag["best_step"],
                                   flow_best_val=diag["best_val"], flow_blocks=diag["n_blocks"])
        t = time.time()
        fit["decoder"] = Decoder(embeddings["flow"], Y[y1], X[y1], w=w[y1], seed=seed, device=DEVICE, **DECODER)
        for ex in fit["ex"].values():
            ex.update(decoder_sec=time.time() - t, decoder_loss=fit["decoder"].trace[-1][1])
        fit["Z"] = {n: c.encode(Y, np.random.default_rng([seed, 1, *gs])) for n, c in embeddings.items()}
        fits[gs] = fit
    rows = []
    for label, g_src, src, (tgt0, tgt1) in evals:
        fit = fits[keys[g_src]]
        Z = fit["Z"]["flow"]
        rw = reweight(w, cell, tgt0, tgt1)
        obs = summaries(Y[tgt1], w[tgt1])
        Xq = X[tgt0].copy()
        Xq[:, -1] = g_src  # the target's rows go through the source group's change
        mrng = lambda k: np.random.default_rng([seed, g_src, k])  # noqa: E731
        preds, secs = {"no change": Y[tgt0]}, {"no change": 0.0}
        t = time.time()
        preds["OT map within cells"] = Y[match_in_levels(src, tgt0, Z, Z[tgt0], w, [cell, coarse], mrng(0))]
        secs["OT map within cells"], t = time.time() - t, time.time()
        J, Jq = np.hstack([Z, np.sqrt(LAM) * X]), np.hstack([Z[tgt0], np.sqrt(LAM) * Xq])
        preds["OT map given covariates"] = Y[match_in_levels(src, tgt0, J, Jq, w, [coarse], mrng(1))]
        secs["OT map given covariates"] = time.time() - t
        for k, (name, emb) in enumerate(fit["embeddings"].items()):
            t = time.time()
            L = fit["flows"][name].transport(fit["Z"][name][tgt0], Xq)
            preds[name] = emb.decode(L, fit["decoder"], Xq, mrng(2 + k))
            secs[name] = time.time() - t
        for method, cf in preds.items():
            row = dict(design=design, rep=rep, evaluation=label, method=method, n_target=len(tgt0), sec=secs[method],
                       **scores(cf, rw, Y, w, tgt0, tgt1, coarse, mrng(9)))
            row.update({f"error_{k}": obs[k] - v for k, v in summaries(cf, rw).items()})
            row.update({f"observed_{k}": v for k, v in obs.items()})
            row.update(fit["ex"].get(method, {}))
            rows.append(row)
    rows = pd.DataFrame(rows)
    secs = rows.groupby("method", sort=False).sec.sum()
    flows = [e["flow_sec"] for f in fits.values() for e in f["ex"].values()]
    print(f"{design} {rep}: " + ", ".join(f"{m} {v:.0f}s" for m, v in secs.items())
          + "; flows " + ", ".join(f"{v:.0f}s" for v in flows), flush=True)
    return rows


def aggregate(out):
    files = sorted(out.glob("rows_*.csv"))
    if len(files) != len(TASKS):
        raise SystemExit(f"incomplete: {len(files)} of {len(TASKS)} tasks")
    r = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    keys = ["design", "method"]
    long = r.melt(id_vars=keys + ["rep", "evaluation"],
                  value_vars=[f"error_{k}" for k in STATS] + TVS + [f"floor_{k}" for k in TVS], var_name="stat")
    v = long.groupby(keys + ["stat"]).value
    summary = pd.concat([v.mean().rename("mean"), v.std().rename("sd"),
                         v.apply(lambda x: np.sqrt(np.mean(x ** 2))).rename("rmse")], axis=1).reset_index()
    r.to_csv(out / "runs.csv.gz", index=False)
    summary.round(5).to_csv(out / "summary.csv", index=False)
    metas = [json.loads(p.read_text()) for p in sorted(out.glob("run_metadata_*.json"))]
    meta = dict(metas[0], git_commits=sorted({m["git_commit"] for m in metas}),
                devices=sorted({m["device"] for m in metas}), n_tasks=len(files))
    for k in ("git_commit", "task", "device", "sec"):
        meta.pop(k)
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=1))
    for p in files + list(out.glob("run_metadata_*.json")):
        p.unlink()
    note = ("RMSE over repetitions and evaluations for the summaries (earnings in $1,000s); mean TV. "
            "rel. = (TV - floor) / (no-change TV - floor).")
    lines = ["# Accuracy designs", "", note, ""]
    for design in ACCURACY:
        lines += accuracy_table(summary[summary.design == design], design) + [""]
    eff = effects(r[r.design == "effect"])
    eff.round(5).to_csv(out / "effects.csv", index=False)
    lines += ["# Effects, 2013 to 2015", "",
              "Estimate on the actual states (bootstrap sd over 19 state resamples).", ""]
    lines += effects_table(eff)
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


def accuracy_table(s, design):
    s = s.assign(value=np.where(s.stat.str.startswith("error"), s.rmse, s["mean"]),
                 stat=s.stat.str.replace("error_", "", regex=False))
    t = s.pivot_table(index="method", columns="stat", values="value").loc[METHODS]
    floors = {k: t[f"floor_{k}"].mean() for k in TVS}
    rel = {k: (t[k] - floors[k]) / (t.loc["no change", k] - floors[k]) for k in TVS}
    head = STATS + TVS + [f"{k} rel." for k in TVS]
    out = [f"## {design} (sampling floors: " + ", ".join(f"{k} {v:.4f}" for k, v in floors.items()) + ")", "",
           "| method | " + " | ".join(head) + " |", "| --- |" + " ---: |" * len(head)]
    for m in METHODS:
        vals = [t.loc[m, k] for k in STATS + TVS] + [rel[k].loc[m] for k in TVS]
        out.append(f"| {m} | " + " | ".join(f"{x:.4f}" for x in vals) + " |")
    return out


def effects(r):
    """ATT and ATC of each summary by method on the actual states (repetition 0) with the bootstrap sd, and the
    difference in differences of the cell-reweighted summaries (from the no-change rows: treated change minus control
    change)."""
    rows = []
    sign = {"att": 1.0, "atc": -1.0}
    nc = r[r.method == "no change"].set_index(["rep", "evaluation"])
    for k in EFFECT_STATS:
        did = (nc.loc[(slice(None), "att"), f"error_{k}"].droplevel(1)
               - nc.loc[(slice(None), "atc"), f"error_{k}"].droplevel(1))
        for ev in ("att", "atc"):
            rows.append(dict(method="difference in differences", evaluation=ev, stat=k, estimate=did.loc[0],
                             boot_sd=did.drop(0).std()))
        for (m, ev), g in r[r.method != "no change"].groupby(["method", "evaluation"]):
            e = sign[ev] * g.set_index("rep")[f"error_{k}"]
            rows.append(dict(method=m, evaluation=ev, stat=k, estimate=e.loc[0], boot_sd=e.drop(0).std()))
    return pd.DataFrame(rows)


def effects_table(eff):
    out = []
    order = ["difference in differences"] + METHODS[1:]
    for ev in ("att", "atc"):
        e = eff[eff.evaluation == ev]
        t = e.assign(cell=[f"{a:+.4f} ({b:.4f})" for a, b in zip(e.estimate, e.boot_sd)]).pivot_table(
            index="method", columns="stat", values="cell", aggfunc="first").loc[order, EFFECT_STATS]
        out += [f"## {ev.upper()}", "", "| method | " + " | ".join(EFFECT_STATS) + " |",
                "| --- |" + " ---: |" * len(EFFECT_STATS)]
        out += [f"| {m} | " + " | ".join(t.loc[m]) + " |" for m in order] + [""]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("results/acs_mixed"))
    ap.add_argument("--task-id", type=int)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--quick", action="store_true", help="short flow and decoder fits, for a pilot run")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.aggregate:
        return aggregate(args.out)
    if args.task_id is None:
        ap.error("--task-id is required unless --aggregate")
    if args.quick:
        FLOW_X.update(steps=100, eval_every=50)
        DECODER.update(steps=100)
    t = time.time()
    run_task(args.task_id).to_csv(args.out / f"rows_{args.task_id:03d}.csv", index=False)
    (args.out / f"run_metadata_{args.task_id:03d}.json").write_text(json.dumps(dict(
        git_commit=git_commit(), task=TASKS[args.task_id], device=DEVICE, designs=DESIGNS, reps=REPS, hold=HOLD,
        hold_cells=HOLD_CELLS, lam=LAM, n_draw=N_DRAW, min_cell=MIN_CELL, flow=FLOW_X, decoder=DECODER,
        sec=time.time() - t), indent=1))


if __name__ == "__main__":
    main()
