"""Conditional changes-in-changes on a simulation where the map changes with a discrete covariate.

Covariate cells x = (x1, x2), x1 in {0, 1}, x2 in {0, 1, 2}. Groups differ in their cell composition and, within a
cell, in the law of the latent U in R^2. Untreated outcomes are Y(0) = U in period 0 and Y(0) = k_x(U) in period 1,
with
    k_x(y) = M(x) y + c(x) + s(x) tanh(2 y),
M(x) symmetric positive definite (its rotation and eigenvalues depend on x) and s(x) >= 0, so k_x is the gradient of
a convex function and is the OT map between the period-0 and period-1 laws given x, in each group. Treated outcomes
in period 1 are Y(1) = k_x(U) + tau(x, U) with tau(x, u) = (0.5 + 0.5 x1 + 0.3 u1, -0.3 + 0.2 x2), shared by both
groups, so k_x + tau is also an OT map and the effect on the controls is identified from the treated group's map.

Designs: "mirrored" (control latents Beta(3, 2) x Beta(2, 3), treated latents the mirror image, as in the bivariate
design of Torous et al.) and "shifted" (treated latents Beta(4, 1.5) in both coordinates, where controls are sparse).
Latents are rescaled to [-1, 1] and shifted by (0.3 x2, -0.3 x1).

Targets: ATT, the law of the treated group's period-1 Y(0), predicted from its period-0 outcomes with a map learned
on the controls; ATC, the law of the control group's period-1 Y(1), from the treated group's map. Scores: W2 to the
true counterfactual sample over a split-half floor, the same within each cell (weighted by cell size), and the
error in the mean over the spread.

    uv run python scripts/condot_sims.py --task-id 0 --out results/condot_sims     # one task of 40
    uv run python scripts/condot_sims.py --aggregate --out results/condot_sims
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ottransport.cic import Ctx, _exact_ot_map, _nn_extend, additive, ot_map, split_floor, w2
from ottransport.flow import fit_flow, transport_rows
from ottransport.runlog import git_commit

CELLS = [(a, b) for a in (0, 1) for b in (0, 1, 2)]
FEATURES = np.array([[a, b / 2] for a, b in CELLS])
DESIGNS, SIZES, SEEDS = ("mirrored", "shifted"), (1500, 6000), range(10)
TASKS = list(itertools.product(DESIGNS, SIZES, SEEDS))
FLOW = dict(steps=4000, groups=12, batch=128, width=128, depth=3)


def k_map(u, x1, x2):
    theta = 0.6 * x2 - 0.4 * x1
    lam = np.column_stack([1.5 - 0.5 * x1, 0.6 + 0.2 * x2])
    cos, sin = np.cos(theta), np.sin(theta)
    a = cos * u[:, 0] + sin * u[:, 1]  # coordinates in the rotated basis
    b = -sin * u[:, 0] + cos * u[:, 1]
    a, b = lam[:, 0] * a, lam[:, 1] * b
    lin = np.column_stack([cos * a - sin * b, sin * a + cos * b])
    return lin + np.column_stack([0.5 * x1, -0.3 * x2]) + (0.4 * x1)[:, None] * np.tanh(2 * u)


def tau(u, x1, x2):
    return np.column_stack([0.5 + 0.5 * x1 + 0.3 * u[:, 0], -0.3 + 0.2 * x2])


def simulate(design, n, rng):
    """One sample of n units per group and period; columns g (0 control, 1 treated), t, cell, y, and cf (the
    counterfactual for the period-1 samples: Y(0) for treated, Y(1) for controls)."""
    frames = []
    for g, t in itertools.product((0, 1), (0, 1)):
        w = np.ones(len(CELLS)) if g == 0 else np.exp(0.8 * FEATURES[:, 0] + 1.0 * FEATURES[:, 1])
        cell = rng.choice(len(CELLS), n, p=w / w.sum())
        x1, x2 = np.array(CELLS)[cell].T
        if g == 0:
            u = np.column_stack([rng.beta(3, 2, n), rng.beta(2, 3, n)])
        elif design == "mirrored":
            u = np.column_stack([rng.beta(2, 3, n), rng.beta(3, 2, n)])
        else:
            u = rng.beta(4, 1.5, (n, 2))
        u = 2 * u - 1 + np.column_stack([0.3 * x2, -0.3 * x1])
        y0, y1 = (u, k_map(u, x1, x2)) if t == 1 else (u, None)
        if t == 0:
            y, cf = u, np.full_like(u, np.nan)
        elif g == 0:
            y, cf = y1, y1 + tau(u, x1, x2)
        else:
            y, cf = y1 + tau(u, x1, x2), y1
        frames.append(pd.DataFrame(dict(g=g, t=t, cell=cell, x1=x1, x2=x2 / 2, y1=y[:, 0], y2=y[:, 1],
                                        cf1=cf[:, 0], cf2=cf[:, 1])))
    d = pd.concat(frames, ignore_index=True)
    for j in range(1, len(CELLS)):
        d[f"c{j}"] = (d.cell == j).astype(float)
    d["one"] = 1.0
    return d


Y = ["y1", "y2"]
DUMMIES = [f"c{j}" for j in range(1, len(CELLS))]


def within_cells(src0, src1, tgt):
    """Exact OT map between the source periods within each cell, extended to the target by nearest neighbour."""
    out = np.empty((len(tgt), 2))
    for j in range(len(CELLS)):
        a, b, q = (x[x.cell == j][Y].to_numpy() for x in (src0, src1, tgt))
        if len(q):
            out[(tgt.cell == j).to_numpy()] = _nn_extend(a, _exact_ot_map(a, b), q)
    return out


def flow_fit(src0, src1, cond, features, coupling, seed):
    return fit_flow(src0[Y].to_numpy(), cond(src0), src1[Y].to_numpy(), cond(src1), features, seed=seed,
                    coupling=coupling, **FLOW)[0]


def predictions(d, direction, seed, joint_fit):
    """Counterfactual draws for the target of one direction from every method; also the method's fit time."""
    src, tgt = (0, 1) if direction == "att" else (1, 0)
    s0, s1 = d[(d.g == src) & (d.t == 0)], d[(d.g == src) & (d.t == 1)]
    q = d[(d.g == tgt) & (d.t == 0)]
    out = {}

    def timed(name, fn):
        t = time.time()
        out[name] = (fn(), time.time() - t)

    timed("DiD given x", lambda: additive(Ctx(s0, s1, q, Y, DUMMIES, seed, standardize=False)))
    timed("OT map, no x", lambda: ot_map(Ctx(s0, s1, q, Y, ["one"], seed, standardize=False)))
    timed("OT map on residuals given x", lambda: ot_map(Ctx(s0, s1, q, Y, DUMMIES, seed, standardize=False)))
    timed("OT map within cells", lambda: within_cells(s0, s1, q))
    none = lambda x: np.zeros(len(x), int)  # noqa: E731
    cell = lambda x: x.cell.to_numpy()  # noqa: E731
    timed("flow, no x", lambda: transport_rows(flow_fit(s0, s1, none, np.zeros((1, 1)), "minibatch", seed),
                                              q[Y].to_numpy(), np.zeros((len(q), 1))))
    timed("flow given x, OT pairs", lambda: transport_rows(flow_fit(s0, s1, cell, FEATURES, "minibatch", seed),
                                                          q[Y].to_numpy(), FEATURES[q.cell]))
    timed("flow given x, random pairs", lambda: transport_rows(
        flow_fit(s0, s1, cell, FEATURES, "independent", seed), q[Y].to_numpy(), FEATURES[q.cell]))
    ctx = np.column_stack([FEATURES[q.cell], np.full(len(q), src)])
    timed("flow given x and group, OT pairs", lambda: transport_rows(joint_fit, q[Y].to_numpy(), ctx))
    return out


def scores(pred, truth, cells, rng):
    floor = split_floor(truth, rng)[0]
    spread = np.sqrt(((truth - truth.mean(0)) ** 2).sum(1).mean())
    by_cell, weight = [], []
    for j in range(len(CELLS)):
        pj, tj = pred[cells[0] == j], truth[cells[1] == j]
        if min(len(pj), len(tj)) > 20:
            by_cell.append(w2(pj, tj) / split_floor(tj, rng)[0])
            weight.append(len(tj))
    return dict(w2_ratio=w2(pred, truth) / floor, w2_cells=float(np.average(by_cell, weights=weight)),
                mean_error=float(np.linalg.norm(pred.mean(0) - truth.mean(0)) / spread))


def run_task(task_id):
    design, n, seed = TASKS[task_id]
    rng = np.random.default_rng(seed)
    d = simulate(design, n, rng)
    t = time.time()
    both0, both1 = d[d.t == 0], d[d.t == 1]
    joint = fit_flow(both0[Y].to_numpy(), (both0.cell + len(CELLS) * both0.g).to_numpy(), both1[Y].to_numpy(),
                     (both1.cell + len(CELLS) * both1.g).to_numpy(),
                     np.column_stack([np.vstack([FEATURES, FEATURES]), np.repeat([0, 1], len(CELLS))]),
                     seed=seed, **FLOW)[0]
    joint_sec = time.time() - t
    rows = []
    for direction in ("att", "atc"):
        tgt = 1 if direction == "att" else 0
        q, obs = d[(d.g == tgt) & (d.t == 0)], d[(d.g == tgt) & (d.t == 1)]
        truth = obs[["cf1", "cf2"]].to_numpy()
        for method, (pred, sec) in predictions(d, direction, seed, joint).items():
            sec += joint_sec if "group" in method else 0
            rows.append(dict(design=design, n=n, seed=seed, direction=direction, method=method, sec=sec,
                             **scores(pred, truth, (q.cell.to_numpy(), obs.cell.to_numpy()), rng)))
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def aggregate(out):
    r = pd.concat([pd.read_csv(p) for p in sorted(out.glob("rows_*.csv"))], ignore_index=True)
    commits = sorted({json.loads(p.read_text())["git_commit"] for p in out.glob("run_metadata_*.json")})
    r.to_csv(out / "results.csv.gz", index=False)
    (out / "run_metadata.json").write_text(json.dumps(dict(git_commits=commits, n_tasks=len(TASKS), flow=FLOW),
                                                      indent=1))
    for p in list(out.glob("rows_*.csv")) + list(out.glob("run_metadata_*.json")):
        p.unlink()
    with pd.option_context("display.width", 200):
        print(r.groupby(["design", "n", "direction", "method"])[["w2_ratio", "w2_cells", "mean_error", "sec"]]
              .median().round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("results/condot_sims"))
    ap.add_argument("--task-id", type=int)
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.aggregate:
        return aggregate(args.out)
    run_task(args.task_id).to_csv(args.out / f"rows_{args.task_id:03d}.csv", index=False)
    (args.out / f"run_metadata_{args.task_id:03d}.json").write_text(json.dumps(dict(
        git_commit=git_commit(), task=TASKS[args.task_id], flow=FLOW), indent=1))


if __name__ == "__main__":
    main()
