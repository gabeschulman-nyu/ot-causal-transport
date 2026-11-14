"""Card and Krueger (1994) with the changes-in-changes estimators: a replication of Torous et al. (Sec. 4.3, Table 2)
and the entropic and Monge-gap maps beside it.

Group = state (Pennsylvania is the control group, New Jersey raised its minimum wage), period = survey wave (Feb
and Nov 1992), outcome = (full-time, part-time) employees per store, in their own units. Each estimator maps a New
Jersey store's wave-1 outcome to its counterfactual wave-2 outcome with a map learned on Pennsylvania stores; the
effect on the treated is New Jersey's wave-2 mean minus the counterfactual mean. Intervals are symmetric subsampling
intervals (Politis and Romano): stores are drawn without replacement in blocks of --block, the statistic is
sqrt(b) |theta_b - theta|, and the interval is theta +/- its 95% quantile / sqrt(n).

The panel also allows a check that Torous et al. could not run on repeated cross-sections: within Pennsylvania each
store's wave-2 outcome is observed, so a map fit on the other Pennsylvania stores (leave-one-out) can be compared
with the store's own wave-2 outcome. This checks the coupling, which the effect on the treated depends on only
through the map applied to New Jersey's stores.

    uv run python scripts/card_krueger.py --out results/card_krueger
"""
import argparse
import functools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ottransport.cic import Ctx, additive, entropic, ot_map, tensorized_cic
from ottransport.data import load_card_krueger
from ottransport.runlog import git_commit

Y0, Y1, YCOLS = ["empft", "emppt"], ["empft2", "emppt2"], ["ft", "pt"]
EPS = (0.01, 0.03, 0.1, 0.3)  # entropic regularization, as a fraction of the source controls' total variance
PUBLISHED = {"OT map (Torous et al.)": (3.07, -1.79), "CiC per coordinate": (2.61, -1.52), "DiD": (3.45, -1.00)}


def methods(include_neural):
    m = {"DiD": additive, "CiC per coordinate": tensorized_cic, "OT map (Torous et al.)": ot_map}
    m.update({f"entropic map, eps {e}": functools.partial(entropic, eps=e) for e in EPS})
    if include_neural:
        from ottransport.monge_gap import monge_gap
        m["Monge-gap map"] = functools.partial(monge_gap, group="state", eps=0.025, steps=600,
                                                    eval_every=50, batch=64)
    return m


def frames(d):
    """Long frames for Ctx: Pennsylvania wave 1 (source controls), Pennsylvania wave 2 (source treated), New Jersey
    wave 1 (target controls)."""
    def take(rows, cols):
        return rows[cols].set_axis(YCOLS, axis=1).assign(one=1.0, state=0)
    pa, nj = d[d.nj == 0], d[d.nj == 1]
    return take(pa, Y0), take(pa, Y1), take(nj, Y0), nj[Y1].to_numpy()


def scaled(fn, eps_scale):
    """Outcomes stay in their units, so a relative eps is converted to the units of the cost."""
    if isinstance(fn, functools.partial) and "eps" in fn.keywords:
        return functools.partial(fn.func, **{**fn.keywords, "eps": fn.keywords["eps"] * eps_scale})
    return fn


def run(d, fn, eps_scale, seed=0):
    Sc, St, Tc, obs = frames(d)
    c = Ctx(Sc, St, Tc, YCOLS, ["one"], seed=seed, standardize=False)
    cf = scaled(fn, eps_scale)(c)
    return obs.mean(0) - cf.mean(0), cf


def pa_check(d, fn, eps_scale):
    """Leave-one-out within Pennsylvania: mean distance between each store's predicted and observed wave-2 outcome."""
    pa = d[d.nj == 0].reset_index(drop=True)
    err = []
    for i in range(len(pa)):
        rest, me = pa.drop(index=i), pa.iloc[[i]]
        Sc, St, _, _ = frames(rest.assign(nj=0))
        Tc = me[Y0].set_axis(YCOLS, axis=1).assign(one=1.0, state=0)
        c = Ctx(Sc, St, Tc, YCOLS, ["one"], standardize=False)
        err.append(np.linalg.norm(scaled(fn, eps_scale)(c)[0] - me[Y1].to_numpy()[0]))
    return float(np.mean(err))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results/card_krueger"))
    ap.add_argument("--block", type=int, default=300)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--neural", action="store_true", help="add the Monge-gap map (slow under subsampling)")
    args = ap.parse_args()
    d = load_card_krueger()
    pa0 = d[d.nj == 0][Y0].to_numpy()
    eps_scale = float(np.trace(np.cov(pa0.T)))  # total variance of Pennsylvania wave 1
    n, rng = len(d), np.random.default_rng(0)
    rows = []
    for name, fn in methods(args.neural).items():
        est, _ = run(d, fn, eps_scale)
        reps = 0 if name == "Monge-gap map" else args.reps
        dev = []
        for _ in range(reps):
            sub = d.iloc[rng.choice(n, args.block, replace=False)]
            dev.append(np.sqrt(args.block) * np.abs(run(sub, fn, eps_scale)[0] - est))
        half = np.quantile(np.array(dev), 0.95, axis=0) / np.sqrt(n) if reps else [np.nan, np.nan]
        pub = PUBLISHED.get(name, (np.nan, np.nan))
        rows.append(dict(method=name, ate_ft=est[0], lo_ft=est[0] - half[0], hi_ft=est[0] + half[0],
                         ate_pt=est[1], lo_pt=est[1] - half[1], hi_pt=est[1] + half[1],
                         published_ft=pub[0], published_pt=pub[1],
                         pa_loo_error=np.nan if name == "Monge-gap map" else pa_check(d, fn, eps_scale)))
        print(rows[-1], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    r = pd.DataFrame(rows)
    r.round(3).to_csv(args.out / "results.csv", index=False)
    (args.out / "run_metadata.json").write_text(json.dumps(dict(
        git_commit=git_commit(), n_stores=n, n_pa=int((d.nj == 0).sum()), n_nj=int((d.nj == 1).sum()),
        block=args.block, reps=args.reps, eps_scale=eps_scale), indent=1))
    print(r.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
