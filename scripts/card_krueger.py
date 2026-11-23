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
    uv run --extra neural python scripts/card_krueger.py --extended-outcomes

The extended outcome vector also includes starting wages, soda and entree prices, and daily opening hours.
For that analysis, distances use PA standard deviations and effects are reported in the original units.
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
EMPLOYMENT = (Y0, Y1, YCOLS)
EXTENDED_Y0 = Y0 + ["wage_st", "psoda", "pentree", "hrsopen"]
EXTENDED = (EXTENDED_Y0, [f"{col}2" for col in EXTENDED_Y0], YCOLS + ["wage", "soda", "entree", "hours"])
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


def frames(d, outcomes=EMPLOYMENT):
    """Long frames for Ctx: Pennsylvania wave 1 (source controls), Pennsylvania wave 2 (source treated), New Jersey
    wave 1 (target controls)."""
    y0, y1, labels = outcomes

    def take(rows, cols):
        return rows[cols].set_axis(labels, axis=1).assign(one=1.0, state=0)

    pa, nj = d[d.nj == 0], d[d.nj == 1]
    return take(pa, y0), take(pa, y1), take(nj, y0), nj[y1].to_numpy()


def total_variance(y):
    return float(np.var(y, axis=0, ddof=1).sum())


def predict(c, fn, eps_scale):
    """Scale relative eps to the units of the fit's transport cost."""
    if isinstance(fn, functools.partial) and "eps" in fn.keywords:
        if eps_scale is None:
            eps_scale = total_variance(c.y(c.Sc))
        return fn(c, eps=fn.keywords["eps"] * eps_scale)
    return fn(c)


def run(d, fn, eps_scale, seed=0, *, outcomes=EMPLOYMENT, standardize=False):
    Sc, St, Tc, obs = frames(d, outcomes)
    c = Ctx(Sc, St, Tc, outcomes[2], ["one"], seed=seed, standardize=standardize)
    cf = predict(c, fn, eps_scale)
    return obs.mean(0) - cf.mean(0), cf


def pa_check(d, fn, eps_scale, *, outcomes=EMPLOYMENT, standardize=False):
    """Leave-one-out within Pennsylvania: mean distance between each store's predicted and observed wave-2 outcome."""
    pa = d[d.nj == 0].reset_index(drop=True)
    y0, y1, labels = outcomes
    err = []
    for i in range(len(pa)):
        rest, me = pa.drop(index=i), pa.iloc[[i]]
        Sc, St, _, _ = frames(rest, outcomes)
        Tc = me[y0].set_axis(labels, axis=1).assign(one=1.0, state=0)
        c = Ctx(Sc, St, Tc, labels, ["one"], standardize=standardize)
        err.append(np.linalg.norm((predict(c, fn, eps_scale) - me[y1].to_numpy()) / c.ysd))
    return float(np.mean(err))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--block", type=int, default=300)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--neural", action="store_true", help="add the Monge-gap map (slow under subsampling)")
    ap.add_argument("--extended-outcomes", action="store_true",
                    help="add starting wage, soda and entree prices, and daily opening hours")
    args = ap.parse_args()
    outcomes = EXTENDED if args.extended_outcomes else EMPLOYMENT
    y0, y1, labels = outcomes
    out = args.out or Path("results/card_krueger_extended" if args.extended_outcomes else "results/card_krueger")
    d = load_card_krueger()
    if args.extended_outcomes:
        d = d.dropna(subset=y0 + y1)
    Sc, St, Tc, _ = frames(d, outcomes)
    c = Ctx(Sc, St, Tc, labels, ["one"], standardize=args.extended_outcomes)
    eps_scale = total_variance(c.y(Sc))
    fit_options = dict(outcomes=outcomes, standardize=args.extended_outcomes,
                       eps_scale=None if args.extended_outcomes else eps_scale)
    n, rng = len(d), np.random.default_rng(0)
    rows = []
    for name, fn in methods(args.neural).items():
        est, _ = run(d, fn, **fit_options)
        reps = 0 if name == "Monge-gap map" else args.reps
        dev = []
        for _ in range(reps):
            sub = d.iloc[rng.choice(n, args.block, replace=False)]
            dev.append(np.sqrt(args.block) * np.abs(run(sub, fn, **fit_options)[0] - est))
        half = np.quantile(dev, 0.95, axis=0) / np.sqrt(n) if reps else np.full(len(labels), np.nan)
        row = dict(method=name)
        for label, effect, width in zip(labels, est, half):
            row.update({f"ate_{label}": effect, f"lo_{label}": effect - width, f"hi_{label}": effect + width})
        if not args.extended_outcomes:
            row["published_ft"], row["published_pt"] = PUBLISHED.get(name, (np.nan, np.nan))
        row["pa_loo_error"] = np.nan if name == "Monge-gap map" else pa_check(d, fn, **fit_options)
        rows.append(row)
        print(row, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    r = pd.DataFrame(rows)
    r.round(3).to_csv(out / "results.csv", index=False)
    (out / "run_metadata.json").write_text(json.dumps(dict(
        git_commit=git_commit(), n_stores=n, n_pa=int((d.nj == 0).sum()), n_nj=int((d.nj == 1).sum()),
        block=args.block, reps=args.reps, eps_scale=eps_scale, outcomes=labels,
        standardized=args.extended_outcomes), indent=1))
    print(r.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
