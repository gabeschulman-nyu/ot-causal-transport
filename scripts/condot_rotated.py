"""Conditional changes-in-changes on Gaussian cells where random pairing converges to the wrong map.

Same six covariate cells, cell composition, effect tau and methods as `condot_sims.py`. Within a cell, control
latents are Gaussian with covariance A = diag(1.5, 1/6), long along the first axis, and treated latents are a
tighter Gaussian moved by (1.0, 0.3) along that axis. The period-1 map is affine, k_x(u) = K(x) u + c(x), with K(x)
symmetric positive definite and its eigenvectors turned by 0.8 + 0.3 x1 - 0.2 x2 radians from the axes of A, so
k_x is the OT map. Because K(x) A K(x) and A do not commute, the flow that plain conditional flow matching converges
to (random pairs) pushes the control laws onto each other with a rotation that the OT map does not have; applied to
the treated latents, it misses the counterfactual. The method "random-pair limit (oracle)" applies that population
flow, computed from the true Gaussian laws, and shows where random pairing lands with unlimited data.

    uv run python scripts/condot_rotated.py --task-id 0 --out results/condot_rotated     # one task of 20
    uv run python scripts/condot_rotated.py --aggregate --out results/condot_rotated
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from condot_sims import CELLS, FEATURES, FLOW, Y, predictions, scores
from scipy.integrate import solve_ivp

from ottransport.flow import fit_flow
from ottransport.runlog import git_commit

SIZES, SEEDS = (1500, 6000), range(10)
TASKS = list(itertools.product(SIZES, SEEDS))
A = np.diag([1.5, 1 / 6])
A_TREATED = np.diag([0.25, 0.5]) @ A
OFFSET = np.array([1.0, 0.3])


def rotation(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def cell_law(j):
    """Control mean, linear part K and shift c of the map, and the effect's intercept and slope in cell j."""
    x1, x2 = CELLS[j]
    r = rotation(0.8 + 0.3 * x1 - 0.2 * x2)
    K = r @ np.diag([1.6 - 0.3 * x1, 0.6 + 0.1 * x2]) @ r.T
    return (np.array([0.3 * x2, -0.3 * x1]), K, np.array([0.5 * x1, -0.3 * x2]),
            np.array([0.5 + 0.5 * x1, -0.3 + 0.2 * x2]), np.diag([0.3, 0.0]))


def simulate(n, rng):
    frames = []
    for g, t in itertools.product((0, 1), (0, 1)):
        w = np.ones(len(CELLS)) if g == 0 else np.exp(0.8 * FEATURES[:, 0] + 1.0 * FEATURES[:, 1])
        cell = rng.choice(len(CELLS), n, p=w / w.sum())
        u, y, cf = (np.empty((n, 2)) for _ in range(3))
        for j in range(len(CELLS)):
            m, K, c, t0, D = cell_law(j)
            i = cell == j
            u[i] = rng.multivariate_normal(m + g * OFFSET, A_TREATED if g else A, i.sum())
            y0, y1 = u[i] @ K.T + c, u[i] @ (K + D).T + c + t0
            y[i], cf[i] = (u[i], np.nan) if t == 0 else ((y0, y1) if g == 0 else (y1, y0))
        x1, x2 = np.array(CELLS)[cell].T
        frames.append(pd.DataFrame(dict(g=g, t=t, cell=cell, x1=x1, x2=x2 / 2, y1=y[:, 0], y2=y[:, 1],
                                        cf1=cf[:, 0], cf2=cf[:, 1])))
    d = pd.concat(frames, ignore_index=True)
    for j in range(1, len(CELLS)):
        d[f"c{j}"] = (d.cell == j).astype(float)
    d["one"] = 1.0
    return d


def random_pair_flow(m0, S0, L, b):
    """Affine map (F, f) of the population flow under independent pairs from N(m0, S0) to its image under u -> L u
    + b: the velocity E[y1 - y0 | y_s] is affine in y_s for Gaussian end points."""
    S1, dm = L @ S0 @ L.T, L @ m0 + b - m0

    def rhs(s, z):
        M = (s * S1 - (1 - s) * S0) @ np.linalg.inv((1 - s) ** 2 * S0 + s ** 2 * S1)
        return np.concatenate([(M @ z[:4].reshape(2, 2)).ravel(), M @ z[4:] + dm - s * M @ dm])

    z = solve_ivp(rhs, (0, 1), np.r_[np.eye(2).ravel(), 0, 0], rtol=1e-10, atol=1e-12).y[:, -1]
    F = z[:4].reshape(2, 2)
    return F, m0 + z[4:] - F @ m0


def oracle(q, direction):
    out = np.empty((len(q), 2))
    for j in range(len(CELLS)):
        m, K, c, t0, D = cell_law(j)
        args = (m, A, K, c) if direction == "att" else (m + OFFSET, A_TREATED, K + D, c + t0)
        F, f = random_pair_flow(*args)
        i = (q.cell == j).to_numpy()
        out[i] = q[Y].to_numpy()[i] @ F.T + f
    return out


def run_task(task_id):
    n, seed = TASKS[task_id]
    rng = np.random.default_rng(seed)
    d = simulate(n, rng)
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
        preds = predictions(d, direction, seed, joint)
        preds["random-pair limit (oracle)"] = (oracle(q, direction), 0.0)
        for method, (pred, sec) in preds.items():
            sec += joint_sec if "group" in method else 0
            rows.append(dict(design="rotated", n=n, seed=seed, direction=direction, method=method, sec=sec,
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
        print(r.groupby(["n", "direction", "method"])[["w2_ratio", "w2_cells", "mean_error", "sec"]]
              .median().round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("results/condot_rotated"))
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
