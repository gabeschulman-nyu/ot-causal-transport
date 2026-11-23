"""The simulations of Torous, Gunsilius and Rigollet (2024, Sec. 4.1-4.2 and App. C), with the entropic and Monge-gap
maps added beside their estimator.

Two groups, two periods, n = 3,000 units per sample. Outcomes are Y = h_t(U); the control group's latents are drawn
afresh in each period, and the treated group's latents U* are fixed across periods, so its true counterfactual is
known unit by unit: Y_T,0 = h_0(U*) and Y+_T,1 = h_1(U*). The target is the law of Y+_T,1, and each estimator maps
Y_T,0 with a map learned between the control group's two periods.

- bivariate: d = 2, h_0 = [[1, a], [a, 1]], h_1 = [[1, -a], [-a, 1]], a = 0.5; control latents (Beta(3,2), Beta(2,3)),
  treated latents (Beta(2,3), Beta(3,2)) (App. C.1).
- convex: h_0 = identity, h_1 = grad g with g(x) = sum_i x_{i1}^2 / x_{i2} over d random coordinate pairs; latents
  Beta(2,3) in both groups (App. C.2).
- convex-shifted: as convex, with treated latents Beta(3,2), so the treated group sits where the control group is
  sparse and the extension from the control sample matters.

Scores per run: the eCDF error of Torous et al. (mean absolute difference between the true and estimated
counterfactual eCDFs on a 100 x 100 mesh over one random coordinate pair), W2 to the true counterfactual sample
over its split-half noise floor, and the unit-level error (root mean squared distance between each unit's predicted
and true counterfactual, over the root mean squared spread of the truth). Outcomes stay in their units, as in the
paper; the Monge-gap map is fit on standardized outcomes.

    uv run python scripts/torous_sims.py --task-id 0 --out results/torous_sims
    uv run python scripts/torous_sims.py --aggregate --out results/torous_sims
"""
import argparse
import functools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ottransport.cic import Ctx, additive, entropic, ot_map, split_floor, tensorized_cic, w2
from ottransport.runlog import git_commit

N, RUNS, ALPHA = 3000, 20, 0.5
EPS = (0.003, 0.01, 0.03, 0.1)  # entropic regularization, as a fraction of the control sample's total variance
SETTINGS = [("bivariate", 2)] + [("convex", d) for d in (2, 10, 20, 50, 100)] + \
           [("convex-shifted", d) for d in (2, 10, 50)]
TASKS = [(s, d, r) for s, d in SETTINGS for r in range(RUNS)]


def simulate(setting, d, rng, n=N, pairs=None):
    """Return control samples, treated baseline and true counterfactual.

    Optional coordinate pairs fix the convex potential; otherwise draw them as before.
    """
    if setting == "bivariate":
        if pairs is not None:
            raise ValueError("coordinate pairs apply only to convex settings")
        h0, h1 = np.array([[1, ALPHA], [ALPHA, 1]]), np.array([[1, -ALPHA], [-ALPHA, 1]])
        ctrl = lambda: np.column_stack([rng.beta(3, 2, n), rng.beta(2, 3, n)])  # noqa: E731
        u_t = np.column_stack([rng.beta(2, 3, n), rng.beta(3, 2, n)])
        return ctrl() @ h0.T, ctrl() @ h1.T, u_t @ h0.T, u_t @ h1.T
    if pairs is None:
        pairs = rng.integers(0, d, size=(d, 2))

    def grad_g(x):
        out = np.zeros_like(x)
        for i, j in pairs:
            out[:, i] += 2 * x[:, i] / x[:, j]
            out[:, j] -= x[:, i] ** 2 / x[:, j] ** 2
        return out

    u_t = rng.beta(3, 2, (n, d)) if setting == "convex-shifted" else rng.beta(2, 3, (n, d))
    return rng.beta(2, 3, (n, d)), grad_g(rng.beta(2, 3, (n, d))), u_t, grad_g(u_t)


def ecdf_mad(truth, pred, rng, mesh=100):
    """Torous et al.'s score on one random coordinate pair: mean |F_true - F_pred| over a uniform mesh."""
    i, j = rng.choice(truth.shape[1], 2, replace=False) if truth.shape[1] > 2 else (0, 1)
    lo, hi = truth[:, [i, j]].min(0), truth[:, [i, j]].max(0)
    a, b = np.meshgrid(np.linspace(lo[0], hi[0], mesh), np.linspace(lo[1], hi[1], mesh))
    pts = np.column_stack([a.ravel(), b.ravel()])

    def F(x):
        return ((x[None, :, 0] <= pts[:, None, 0]) & (x[None, :, 1] <= pts[:, None, 1])).mean(1)
    return float(np.abs(F(truth[:, [i, j]]) - F(pred[:, [i, j]])).mean())


def methods(scale):
    m = {"DiD": additive, "CiC per coordinate": tensorized_cic, "OT map (Torous et al.)": ot_map}
    m.update({f"entropic map, eps {e}": functools.partial(entropic, eps=e * scale) for e in EPS})
    return m


def run_task(task_id):
    setting, d, r = TASKS[task_id]
    rng = np.random.default_rng(1000 * d + r + (7 if setting != "convex" else 0))
    y0, y1, yt, truth = simulate(setting, d, rng)
    cols = [f"y{k}" for k in range(d)]
    frame = lambda y: pd.DataFrame(y, columns=cols).assign(one=1.0, group=0)  # noqa: E731
    Sc, St, Tc = frame(y0), frame(y1), frame(yt)
    floor = split_floor(truth, np.random.default_rng(r))[0]
    spread = np.sqrt(((truth - truth.mean(0)) ** 2).sum(1).mean())
    scale = float(np.trace(np.cov(y0.T)))
    runs = list(methods(scale).items())
    from ottransport.monge_gap import monge_gap
    runs.append(("Monge-gap map", functools.partial(monge_gap, group="group", steps=1000, seed=r)))
    rows = []
    for name, fn in runs:
        t0 = time.time()
        c = Ctx(Sc, St, Tc, cols, ["one"], seed=r, standardize=(name == "Monge-gap map"))
        pred = fn(c)
        sec = time.time() - t0
        rows.append(dict(setting=setting, d=d, run=r, method=name, sec=sec,
                         ecdf_mad=ecdf_mad(truth, pred, np.random.default_rng(r)),
                         w2_ratio=w2(pred, truth) / floor,
                         unit_error=np.sqrt(((pred - truth) ** 2).sum(1).mean()) / spread))
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def aggregate(out):
    r = pd.concat([pd.read_csv(p) for p in sorted(out.glob("rows_*.csv"))], ignore_index=True)
    commits = sorted({json.loads(p.read_text())["git_commit"] for p in out.glob("run_metadata_*.json")})
    s = r.groupby(["setting", "d", "method"], sort=False).agg(
        ecdf_mad=("ecdf_mad", "mean"), ecdf_mad_sd=("ecdf_mad", "std"), w2_ratio=("w2_ratio", "median"),
        unit_error=("unit_error", "median"), sec=("sec", "median"), runs=("run", "size")).reset_index()
    s.round(4).to_csv(out / "summary.csv", index=False)
    r.to_csv(out / "results.csv.gz", index=False)
    (out / "run_metadata.json").write_text(json.dumps(dict(git_commits=commits, n_tasks=len(TASKS)), indent=1))
    for p in list(out.glob("rows_*.csv")) + list(out.glob("run_metadata_*.json")):
        p.unlink()
    print(f"commits {commits}")
    print(s.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results/torous_sims"))
    ap.add_argument("--task-id", type=int)
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.aggregate:
        return aggregate(args.out)
    run_task(args.task_id).to_csv(args.out / f"rows_{args.task_id:03d}.csv", index=False)
    (args.out / f"run_metadata_{args.task_id:03d}.json").write_text(json.dumps(dict(
        git_commit=git_commit(), task=TASKS[args.task_id]), indent=1))


if __name__ == "__main__":
    main()
