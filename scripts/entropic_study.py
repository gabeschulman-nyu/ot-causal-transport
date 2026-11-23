"""Select entropic regularization in controls and compare maps and intervals."""
import argparse
import itertools
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ottransport.runlog import git_commit
from ottransport.sinkhorn import KERNEL_BYTES, SinkhornConvergenceError, SinkhornMap
from torous_sims import simulate

FRACTIONS = (1.0, 0.3, 0.1, 0.03, 0.01, 0.003)
RESCUE_FRACTIONS = (3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)
SIZES = (300, 1000, 3000, 10000, 30000)
SETTINGS = ("bivariate", "convex", "convex-shifted")
METHODS = ("exact OT", "entropic OT", "Sinkhorn map")
EFFECT = np.array([0.3, -0.2])
PAIRS = [(0, 1), (1, 0)]
REPS = 199
TASKS = {
    "scaling": list(itertools.product(SETTINGS, SIZES, range(20))),
    "coverage": list(itertools.product(("bivariate", "convex-shifted"), (300,), range(100))),
    "card_krueger": [("card_krueger", None, 0)],
}
ANGLES = np.pi * np.arange(64) / 64
DIRECTIONS = np.array([np.cos(ANGLES), np.sin(ANGLES)])


def projections(x):
    return np.sort(x @ DIRECTIONS, axis=0)


def sliced_w2(a, b):
    """W2 of sorted one-dimensional projections, averaged in squared units."""
    if len(a) == len(b):
        return float(np.sqrt(np.mean((a - b) ** 2)))
    edges = np.union1d(np.arange(len(a) + 1) / len(a), np.arange(len(b) + 1) / len(b))
    mid = (edges[:-1] + edges[1:]) / 2
    diff = a[(mid * len(a)).astype(int)] - b[(mid * len(b)).astype(int)]
    return float(np.sqrt(np.diff(edges) @ (diff ** 2).mean(1)))


def halves(ids, rng):
    """Keep all copies of a resampled observation on the same side of the split."""
    units = rng.permutation(np.unique(ids))
    return np.isin(ids, units[:len(units) // 2])


def variance(x):
    return max(float(x.var(axis=0).sum()), np.finfo(float).eps)


def fit_grid(a, b, fractions):
    kernel_bytes = int(os.getenv("OT_SINKHORN_KERNEL_MIB", KERNEL_BYTES // 1024**2)) * 1024**2
    solver = SinkhornMap(a, b, kernel_bytes=kernel_bytes)
    scale = variance(a)
    warm = None
    for fraction in fractions:
        eps = fraction * scale
        try:
            warm = solver.fit(eps, warm)
        except SinkhornConvergenceError as err:
            yield fraction, eps, None, str(err)
        else:
            yield fraction, eps, warm, ""


def select_fractions(a, b, ids_a, ids_b, paired, seed):
    """Two-fold CV using only the pre- and post-period control samples."""
    rng = np.random.default_rng(seed)
    ha = halves(ids_a, rng)
    hb = ha if paired else halves(ids_b, rng)
    folds = [(a[ta], b[tb], a[~ta], projections(b[~tb])) for ta, tb in ((ha, hb), (~ha, ~hb))]
    rows = []
    grids = [FRACTIONS] + [(fraction,) for fraction in RESCUE_FRACTIONS]
    for grid in grids:
        for fold, (train_a, train_b, val_a, val_b) in enumerate(folds):
            for fraction, eps, fit, failure in fit_grid(train_a, train_b, grid):
                errors = (np.nan, np.nan) if fit is None else [
                    sliced_w2(projections(pred), val_b) for pred in fit.maps(val_a)
                ]
                for method, score in zip(METHODS[1:], errors):
                    rows.append(dict(fold=fold, method=method, fraction=fraction, eps=eps,
                                     score=score, failure=failure))
        cv = pd.DataFrame(rows)
        selected = {}
        for method, g in cv.groupby("method", sort=False):
            means = g.pivot(index="fraction", columns="fold", values="score").dropna().mean(axis=1)
            if not means.empty:
                selected[method] = float(means.idxmin())
        if len(selected) == len(METHODS) - 1:
            return selected, cv
    raise SinkhornConvergenceError("no candidate converged in both control folds")


def predictions(a, b, target, ids_a, ids_b, paired, seed):
    from ottransport.cic import _exact_ot_map, _nn_extend

    start = time.perf_counter()
    matched = _exact_ot_map(a, b)
    exact = _nn_extend(a, matched, target) if paired else matched[cKDTree(a).query(target)[1]]
    pred = {"exact OT": exact}
    exact_sec = time.perf_counter() - start
    start = time.perf_counter()
    selected, cv = select_fractions(a, b, ids_a, ids_b, paired, seed)
    required = set(selected.values())
    fitted = set()
    grid = sorted({f for f in (*FRACTIONS, *required) if f >= min(required)}, reverse=True)
    for fraction, eps, fit, failure in fit_grid(a, b, grid):
        if fraction not in required:
            continue
        if fit is None:
            raise SinkhornConvergenceError(f"selected fraction {fraction}: {failure}")
        fitted.add(fraction)
        for method, values in zip(METHODS[1:], fit.maps(target)):
            if fraction == selected[method]:
                pred[method] = values
    assert fitted == required
    return pred, selected, cv, {"exact_sec": exact_sec, "entropic_sec": time.perf_counter() - start}


def synthetic(setting, n, seed):
    pairs = None if setting == "bivariate" else PAIRS
    return simulate(setting, 2, np.random.default_rng(seed), n=n, pairs=pairs)


def scaling(setting, n, seed):
    a, b, target, truth = synthetic(setting, n, seed)
    ids = np.arange(n)
    pred, selected, cv, times = predictions(a, b, target, ids, ids, False, seed)
    ref = projections(truth)
    spread = np.sqrt(np.sum(truth.var(axis=0)))
    rows = []
    for method, values in pred.items():
        fraction = selected.get(method)
        rows.append(dict(method=method, fraction=fraction, eps=None if fraction is None else fraction * variance(a),
                         sliced_w2=sliced_w2(projections(values), ref),
                         unit_rmse=float(np.sqrt(np.mean(np.sum((values - truth) ** 2, axis=1)))),
                         spread=float(spread), **times))
    return {"estimates": rows, "cv": json.loads(cv.to_json(orient="records"))}


def resample_indices(n, b, reps, rng, replace):
    return (rng.choice(n, size=b, replace=replace) for _ in range(reps))


def interval_rows(point, replicates, ratio):
    """Symmetric centered 95% intervals with a common root-n scaling convention."""
    return np.quantile(np.abs(replicates - point), 0.95, axis=0) * np.sqrt(ratio)


def inference(a, b, target, observed, paired_controls, block_a, block_target, reps, seed, truth=None):
    ids_a, ids_b = np.arange(len(a)), np.arange(len(b))
    if len(a) != len(b):
        raise ValueError("inference requires equally sized control periods")
    pred, selected, cv, _ = predictions(a, b, target, ids_a, ids_b, paired_controls, seed)
    point = np.array([observed.mean(0) - pred[m].mean(0) for m in METHODS])
    rows = []
    rng = np.random.default_rng(seed + 2**20)
    for interval, replace, nc, nt in (
        ("subsampling", False, block_a, block_target),
        ("bootstrap", True, len(a), len(target)),
    ):
        estimates = []
        rescued = dict.fromkeys(METHODS, 0)
        ia = resample_indices(len(a), nc, reps, rng, replace)
        ib = resample_indices(len(b), nc, reps, rng, replace)
        it = resample_indices(len(target), nt, reps, rng, replace)
        for li, ri, ti in zip(ia, ib, it):
            ri = li if paired_controls else ri
            draw, choices, _, _ = predictions(a[li], b[ri], target[ti], li, ri, paired_controls,
                                               int(rng.integers(2**31)))
            for method, fraction in choices.items():
                rescued[method] += fraction > FRACTIONS[0]
            estimates.append([observed[ti].mean(0) - draw[m].mean(0) for m in METHODS])
        ratio = (nc + nt) / (len(a) + len(target))
        widths = interval_rows(point, np.asarray(estimates), ratio)
        for j, method in enumerate(METHODS):
            for k, (est, width) in enumerate(zip(point[j], widths[j])):
                lo, hi = float(est - width), float(est + width)
                rows.append(dict(method=method, interval=interval, coordinate=k, estimate=float(est),
                                 lo=lo, hi=hi, width=2 * float(width),
                                 covered=None if truth is None else bool(lo <= truth[k] <= hi),
                                 fraction=selected.get(method), rescued_resamples=rescued[method]))
    return {"intervals": rows, "cv": json.loads(cv.to_json(orient="records"))}


def run_task(study, task_id, reps):
    setting, n, seed = TASKS[study][task_id]
    meta = dict(commit=git_commit(), study=study, task_id=task_id, setting=setting, n=n, seed=seed)
    if meta["commit"].endswith("-dirty") or meta["commit"] == "unknown":
        raise RuntimeError("run the study from a clean Git commit")
    if study == "scaling":
        result = scaling(setting, n, seed)
    elif study == "coverage":
        a, b, target, truth = synthetic(setting, n, seed)
        block = round(n**0.7)
        result = inference(a, b, target, truth + EFFECT, False, block, block, reps, seed, EFFECT)
        meta.update(reps=reps, block_control=block, block_target=block, truth=EFFECT.tolist())
    else:
        from card_krueger import Y0, Y1, load_card_krueger

        d = load_card_krueger()
        pa, nj = d[d.nj == 0], d[d.nj == 1]
        nc, nt = round(300 * len(pa) / len(d)), 300 - round(300 * len(pa) / len(d))
        result = inference(pa[Y0].to_numpy(), pa[Y1].to_numpy(), nj[Y0].to_numpy(), nj[Y1].to_numpy(),
                           True, nc, nt, reps, seed)
        meta.update(n=len(d), reps=reps, block_control=nc, block_target=nt)
    return {"metadata": meta, **result}


def aggregate(study, out, allow_partial=False):
    tasks = [json.loads(p.read_text()) for p in sorted((out / "tasks").glob("*.json"))]
    metadata = [task["metadata"] for task in tasks]
    expected = set(range(len(TASKS[study])))
    seen = {m["task_id"] for m in metadata}
    if not tasks or len(seen) != len(tasks) or not seen <= expected or any(m["study"] != study for m in metadata):
        raise ValueError(f"invalid or missing {study} task files")
    if seen != expected and not allow_partial:
        raise ValueError(f"found {len(seen)} of {len(expected)} tasks for {study}")
    commits = {m["commit"] for m in metadata}
    reps = {m.get("reps") for m in metadata}
    if len(commits) != 1 or len(reps) != 1 or any(c == "unknown" or c.endswith("-dirty") for c in commits):
        raise ValueError("aggregate one clean Git commit and one resampling configuration at a time")
    for table in ("cv", "estimates", "intervals"):
        rows = [dict(r, **task["metadata"]) for task in tasks for r in task.get(table, [])]
        if not rows:
            continue
        data = pd.DataFrame(rows)
        data.to_csv(out / f"{table}.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
        if table == "estimates":
            data["normalized_unit_rmse"] = data["unit_rmse"] / data["spread"]
            keys = ["setting", "n", "method"]
            summary = data.groupby(keys).agg(
                runs=("method", "size"), sliced_w2=("sliced_w2", "median"),
                unit_rmse=("unit_rmse", "median"), normalized_unit_rmse=("normalized_unit_rmse", "median"),
                fraction=("fraction", "median"), eps=("eps", "median"),
                exact_sec=("exact_sec", "median"), entropic_sec=("entropic_sec", "median"),
            )
            summary.to_csv(out / "summary.csv")
        elif table == "intervals":
            keys = ["setting", "n", "method", "interval", "coordinate"]
            summary = data.groupby(keys).agg(
                runs=("estimate", "size"), mean_estimate=("estimate", "mean"),
                mean_width=("width", "mean"), coverage=("covered", "mean"),
                lo=("lo", "mean"), hi=("hi", "mean"), rescued_resamples=("rescued_resamples", "sum"),
            )
            summary.to_csv(out / "summary.csv")
    meta = dict(study=study, git_commit=commits.pop(), n_tasks=len(tasks), expected_tasks=len(expected),
                complete=seen == expected, resamples=reps.pop(), candidate_fractions=FRACTIONS, rescue_fractions=RESCUE_FRACTIONS, tasks=sorted(seen))
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", choices=TASKS, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/entropic_study"))
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--task-id", type=int)
    mode.add_argument("--aggregate", action="store_true")
    ap.add_argument("--allow-partial", action="store_true", help="aggregate a pilot with missing tasks")
    ap.add_argument("--reps", type=int, default=REPS)
    args = ap.parse_args()
    out = args.out / args.study
    if args.aggregate:
        return aggregate(args.study, out, args.allow_partial)
    if not 0 <= args.task_id < len(TASKS[args.study]):
        ap.error("task ID is outside the study grid")
    if args.reps < 1:
        ap.error("--reps must be positive")
    print(args.study, args.task_id, TASKS[args.study][args.task_id], flush=True)
    task = run_task(args.study, args.task_id, args.reps)
    (out / "tasks").mkdir(parents=True, exist_ok=True)
    path = out / "tasks" / f"{args.task_id:03d}.json"
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, suffix=".tmp", delete=False) as tmp:
        json.dump(task, tmp, allow_nan=False)
        tmp.write("\n")
    Path(tmp.name).replace(path)


if __name__ == "__main__":
    main()
