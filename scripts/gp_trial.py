"""Fixed-setting GP pilot: python scripts/gp_trial.py --n 400 --seed 0.

No counterfactual outcomes enter fitting or hyperparameter selection. PA LOO
errors assess individual prediction, not causal identification or NJ validity.
"""
import argparse
import functools
import hashlib
import platform
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from card_krueger import Y0, Y1, YCOLS, frames
from torous_sims import ecdf_mad, simulate
from ottransport.cic import Ctx, entropic, ot_map, split_floor, w2
from ottransport.data import CK_SHA256, load_card_krueger
from ottransport.gp import gp_smoothed_ot, paired_gp
from ottransport.runlog import git_commit


def simulation(n, seed, eps_fraction, setting="bivariate", fixed_nonlinear_map=False):
    if fixed_nonlinear_map and setting not in ("convex", "convex-shifted"):
        raise ValueError("fixed nonlinear map requires convex or convex-shifted")
    pairs = [(0, 1), (1, 0)] if fixed_nonlinear_map else None
    y0, y1, yt, truth = simulate(setting, 2, np.random.default_rng(seed), n=n, pairs=pairs)
    def frame(y):
        return pd.DataFrame(y, columns=YCOLS).assign(one=1.0)
    floor = split_floor(truth, np.random.default_rng(seed))[0]
    spread = np.sqrt(((truth - truth.mean(0)) ** 2).sum(1).mean())
    eps = eps_fraction * float(np.trace(np.cov(y0.T)))
    methods = {"OT map": ot_map, "entropic map": functools.partial(entropic, eps=eps),
               "GP-smoothed OT": functools.partial(gp_smoothed_ot, seed=seed)}
    rows = []
    for name, fn in methods.items():
        start = time.perf_counter()
        pred = fn(Ctx(frame(y0), frame(y1), frame(yt), YCOLS, ["one"],
                      seed=seed, standardize=False))
        rows.append(dict(experiment=setting, method=name, n_train=n, n_target=n,
                         eps=eps if name == "entropic map" else np.nan,
                         sec=time.perf_counter() - start,
                         w2_ratio=w2(pred, truth) / floor,
                         unit_error=np.sqrt(((pred - truth) ** 2).sum(1).mean()) / spread,
                         ecdf_mad=ecdf_mad(truth, pred, np.random.default_rng(seed))))
    return rows


def card_prediction(train, target, method, seed):
    """Train on PA only; target wave-2 outcomes never enter either fit."""
    if method == "paired GP":
        return paired_gp(train, target, seed=seed)
    if method != "GP-smoothed OT":
        raise ValueError(method)
    Sc, St, _, _ = frames(train)
    Tc = target[Y0].set_axis(YCOLS, axis=1).assign(one=1.0)
    return gp_smoothed_ot(Ctx(Sc, St, Tc, YCOLS, ["one"], seed=seed,
                              standardize=False), seed=seed)


def pa_loo(pa, method, seed):
    """Remove the whole restaurant row (both waves) before every refit."""
    pa = pa.reset_index(drop=True)
    return np.vstack([card_prediction(pa.drop(index=i), pa.iloc[[i]], method, seed)[0]
                      for i in range(len(pa))])


def card_trial(seed):
    d = load_card_krueger()
    pa, nj = d[d.nj == 0], d[d.nj == 1]
    rows = []
    for method in ("GP-smoothed OT", "paired GP"):
        start = time.perf_counter()
        pred = card_prediction(pa, nj, method, seed)
        effect = nj[Y1].to_numpy().mean(0) - pred.mean(0)
        errors = pa_loo(pa, method, seed) - pa[Y1].to_numpy()
        rmse = np.sqrt((errors ** 2).mean(0))
        mae = np.abs(errors).mean(0)
        rows.append(dict(experiment="card_krueger", method=method, n_train=len(pa), n_target=len(nj),
                         ate_ft=effect[0], ate_pt=effect[1],
                         pa_loo_error=np.linalg.norm(errors, axis=1).mean(),
                         pa_loo_rmse_ft=rmse[0], pa_loo_rmse_pt=rmse[1],
                         pa_loo_mae_ft=mae[0], pa_loo_mae_pt=mae[1],
                         sec=time.perf_counter() - start))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--setting", choices=("bivariate", "convex", "convex-shifted"), default="bivariate")
    ap.add_argument("--synthetic-only", action="store_true", help="skip Card–Krueger fits and LOO checks")
    ap.add_argument("--fixed-nonlinear-map", action="store_true",
                    help="use coordinate pairs (0,1), (1,0) for convex settings")
    ap.add_argument("--eps-fraction", type=float, default=0.03)
    ap.add_argument("--out", type=Path, default=Path("results/gp_trial"))
    args = ap.parse_args()
    if args.n < 4 or args.eps_fraction <= 0:
        ap.error("n must be at least 4 and eps-fraction must be positive")
    if args.fixed_nonlinear_map and args.setting == "bivariate":
        ap.error("--fixed-nonlinear-map requires --setting convex or convex-shifted")
    rows = simulation(args.n, args.seed, args.eps_fraction, setting=args.setting,
                      fixed_nonlinear_map=args.fixed_nonlinear_map)
    if not args.synthetic_only:
        rows += card_trial(args.seed)
    root = Path(__file__).resolve().parents[1]
    # Include uncommitted/new pilot code in provenance, beyond git's dirty flag.
    sources = ["scripts/gp_trial.py", "scripts/torous_sims.py", "scripts/card_krueger.py",
               "src/ottransport/gp.py", "src/ottransport/cic.py", "src/ottransport/data.py"]
    digest = hashlib.sha256()
    for source in sources:
        digest.update(source.encode())
        digest.update((root / source).read_bytes())
    # Keep the same CSV columns even when Card–Krueger is skipped.
    result = pd.DataFrame(rows).reindex(columns=[
        "experiment", "method", "n_train", "n_target", "eps", "sec", "w2_ratio", "unit_error", "ecdf_mad",
        "ate_ft", "ate_pt", "pa_loo_error", "pa_loo_rmse_ft", "pa_loo_rmse_pt", "pa_loo_mae_ft", "pa_loo_mae_pt",
    ]).assign(
        seed=args.seed, git_commit=git_commit(), sklearn_version=sklearn.__version__,
        source_sha256=digest.hexdigest(),
        lock_sha256=hashlib.sha256((root / "uv.lock").read_bytes()).hexdigest(),
        python_version=platform.python_version(), pot_version=version("POT"),
        torch_version=version("torch"), pandas_version=pd.__version__,
        numpy_version=np.__version__, ck_sha256=CK_SHA256,
        gp_kernel="RBF(length=1) + WhiteKernel(noise_variance=0.1)",
        gp_optimizer="none", gp_normalize_y=True, gp_input_scaling="training StandardScaler",
        eps_fraction=args.eps_fraction, standardize=False,
        fixed_nonlinear_map=args.fixed_nonlinear_map,
        map_config=("fixed_pairs:[[0,1],[1,0]]" if args.fixed_nonlinear_map else
                    "bivariate_affine" if args.setting == "bivariate" else "random_pairs"),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out / "results.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
