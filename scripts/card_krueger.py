"""Card and Krueger (1994) with the changes-in-changes estimators: a replication of Torous et al. (Sec. 4.3, Table 2)
and the entropic and Monge-gap maps beside it.

Group = state (Pennsylvania is the control group, New Jersey raised its minimum wage), period = survey wave (Feb
and Nov 1992), outcome = (full-time, part-time) employees per store, in their own units. Each estimator maps a New
Jersey store's wave-1 outcome to its counterfactual wave-2 outcome with a map learned on Pennsylvania stores; the
effect on the treated is New Jersey's wave-2 mean minus the counterfactual mean. Intervals are symmetric subsampling
intervals (Politis and Romano): stores are drawn without replacement in blocks of --block, the statistic is
sqrt(b) |theta_b - theta|, and the interval is theta +/- its 95% quantile / sqrt(n).

The Pennsylvania panel supplies same-store transitions for a direct comparison with the OT plan. It also supplies
observed wave-2 outcomes for leave-one-store-out comparisons of exact OT and paired linear regression.

    uv run python scripts/card_krueger.py --out results/card_krueger
    uv run --extra neural python scripts/card_krueger.py --extended-outcomes
    uv run python scripts/card_krueger.py --check-ties 50
    uv run python scripts/card_krueger.py --discrete-bounds
    uv run python scripts/card_krueger.py --compare-pa

The extended outcome vector also includes starting wages, soda and entree prices, and daily opening hours.
For that analysis, distances use PA standard deviations and effects are reported in the original units.
"""
import argparse
import functools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from ot import dist
from scipy.optimize import linprog
from scipy.sparse import eye, kron, vstack
from sklearn.linear_model import LinearRegression

from ottransport.cic import Ctx, _location, _nn_extend, additive, entropic, exact_plan, ot_map, tensorized_cic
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


def pa_loo_errors(d, fn, eps_scale, *, outcomes=EMPLOYMENT, standardize=False):
    """Remove both waves of each PA store and return its wave-2 errors on the fit's scale."""
    pa = d[d.nj == 0].reset_index(drop=True)
    y0, y1, labels = outcomes
    errors = np.empty((len(pa), len(labels)))
    for i in range(len(pa)):
        rest, me = pa.drop(index=i), pa.iloc[[i]]
        Sc, St, _, _ = frames(rest, outcomes)
        Tc = me[y0].set_axis(labels, axis=1).assign(one=1.0, state=0)
        c = Ctx(Sc, St, Tc, labels, ["one"], standardize=standardize)
        errors[i] = (predict(c, fn, eps_scale)[0] - me[y1].to_numpy()[0]) / c.ysd
    return errors


def pa_check(d, fn, eps_scale, *, outcomes=EMPLOYMENT, standardize=False):
    """Mean leave-one-out distance between predicted and observed PA wave-2 outcomes."""
    errors = pa_loo_errors(d, fn, eps_scale, outcomes=outcomes, standardize=standardize)
    return float(np.linalg.norm(errors, axis=1).mean())


def paired_linear(c):
    """Fit wave 2 on wave 1 using the paired rows of the PA training panel."""
    model = LinearRegression().fit(c.y(c.Sc), c.y(c.St))
    return c.out(model.predict(c.y(c.Tc)))


def compare_pa(d, out):
    from matplotlib.figure import Figure

    pa = d[d.nj == 0]
    Sc, St, _, _ = frames(pa)
    c = Ctx(Sc, St, Sc, YCOLS, ["one"], standardize=False)
    before, after, _, target_location = _location(c)
    plan = exact_plan(before, after)
    costs = dist(before, after)
    row_mass = plan.sum(1)
    matched_wave2 = c.out(target_location + (plan @ after) / row_mass[:, None])
    observed_change = c.y(St) - c.y(Sc)
    matched_change = matched_wave2 - c.y(Sc)
    transitions = pd.DataFrame(dict(sheet=pa.sheet.to_numpy(), observed_cost=costs.diagonal(),
                                    ot_cost=(plan * costs).sum(1) / row_mass))

    fig = Figure(figsize=(8, 4), layout="constrained")
    axes = fig.subplots(1, 2)
    for j, (label, title) in enumerate(zip(YCOLS, ("Full-time", "Part-time"))):
        observed, matched = observed_change[:, j], matched_change[:, j]
        transitions[f"observed_change_{label}"] = observed
        transitions[f"ot_change_{label}"] = matched
        limits = [min(observed.min(), matched.min()), max(observed.max(), matched.max())]
        ax = axes[j]
        ax.plot(limits, limits, "--", color="0.6", linewidth=1)
        ax.scatter(observed, matched, s=20, alpha=0.65)
        ax.set(title=title, aspect="equal")
    fig.supxlabel("Observed same-store change (employees per store)")
    fig.supylabel("OT-matched change (employees per store)")

    rows = []
    for name, estimator in (("Exact OT", ot_map), ("Paired linear regression", paired_linear)):
        errors = pa_loo_errors(pa, estimator, None)
        for label, error in zip(YCOLS, errors.T):
            rows.append(dict(method=name, outcome=label, mae=np.abs(error).mean(),
                             rmse=np.sqrt(np.mean(error ** 2)), n_pa=len(pa)))
    scores = pd.DataFrame(rows)

    out.mkdir(parents=True, exist_ok=True)
    transitions.to_csv(out / "pa_transitions.csv", index=False)
    scores.to_csv(out / "pa_loo_errors.csv", index=False)
    fig.savefig(out / "pa_transitions.png", dpi=160, bbox_inches="tight", pad_inches=0.15)
    mean_costs = transitions[["observed_cost", "ot_cost"]].mean().to_dict()
    (out / "run_metadata.json").write_text(json.dumps(dict(
        git_commit=git_commit(), n_pa=len(pa), cost="squared Euclidean on wave-centered employment", **mean_costs),
        indent=1))
    print("Mean centered squared transport cost")
    print(pd.Series(mean_costs).to_string())
    print(scores.to_string(index=False))


def check_ot_ties(d, repeats, seed=0):
    """Refit exact employment OT after reordering PA wave 2, with wave 1 and NJ fixed.

    Report the squared transport cost on the centered PA outcomes used by the solver.
    """
    Sc, St, Tc, obs = frames(d)
    c = Ctx(Sc, St, Tc, YCOLS, ["one"], standardize=False)
    before, after, target, target_location = _location(c)
    costs = dist(before, after)
    rng = np.random.default_rng(seed)
    observed_mean = obs.mean(0)
    rows = []
    for shuffle in range(repeats + 1):
        order = rng.permutation(len(after)) if shuffle else np.arange(len(after))
        reordered = after[order]
        plan = exact_plan(before, reordered)
        mapped = (plan @ reordered) / plan.sum(1, keepdims=True)
        counterfactual = c.out(target_location + _nn_extend(before, mapped, target))
        ate_ft, ate_pt = observed_mean - counterfactual.mean(0)
        rows.append(dict(shuffle=shuffle, pa_transport_cost=(plan * costs[:, order]).sum(),
                         ate_ft=ate_ft, ate_pt=ate_pt))
    return pd.DataFrame(rows)


def discrete_bounds(d):
    """Bound NJ ATT over all optimal PA plans, using shared transitions on exact overlap."""
    Sc, St, Tc, obs = frames(d)
    pa_before, pa_after = Sc[YCOLS].to_numpy(), St[YCOLS].to_numpy()
    before, before_counts = np.unique(pa_before, axis=0, return_counts=True)
    after, after_counts = np.unique(pa_after, axis=0, return_counts=True)
    before_mass, after_mass = before_counts / len(pa_before), after_counts / len(pa_after)

    nj_before = Tc[YCOLS].to_numpy()
    matches = (nj_before[:, None, :] == before[None, :, :]).all(axis=2)
    overlap = matches.any(axis=1)
    n_overlap = int(overlap.sum())
    if n_overlap == 0:
        raise ValueError("No NJ wave-1 employment states appear in PA")
    nj_mass = matches.sum(axis=0) / n_overlap
    observed_mean = obs[overlap].mean(axis=0)

    row_sums = kron(eye(len(before)), np.ones((1, len(after))))
    col_sums = kron(np.ones((1, len(before))), eye(len(after)))
    marginals = vstack((row_sums, col_sums), format="csr")
    masses = np.concatenate((before_mass, after_mass))
    costs = dist(before - pa_before.mean(0), after - pa_after.mean(0)).ravel()

    def solve(objective, constraints, rhs):
        result = linprog(objective, A_eq=constraints, b_eq=rhs, method="highs")
        if not result.success:
            raise RuntimeError(f"Discrete OT linear program failed: {result.message}")
        return result

    optimum = solve(costs, marginals, masses)
    optimal_constraints = vstack((marginals, costs[None, :]), format="csr")
    optimal_rhs = np.append(masses, optimum.fun)

    # Divide by PA source mass to get conditional probabilities, then apply NJ state weights.
    weights = nj_mass / before_mass
    rows = []
    for label, observed, values in zip(YCOLS, observed_mean, after.T):
        objective = (weights[:, None] * values[None, :]).ravel()
        min_cf = solve(objective, optimal_constraints, optimal_rhs).fun
        max_cf = -solve(-objective, optimal_constraints, optimal_rhs).fun
        rows.append(dict(outcome=label, reference_att=observed - objective @ optimum.x,
                         lower_att=observed - max_cf, upper_att=observed - min_cf, n_nj=n_overlap))
    return pd.DataFrame(rows), float(optimum.fun)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--block", type=int, default=300)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--neural", action="store_true", help="add the Monge-gap map (slow under subsampling)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--extended-outcomes", action="store_true",
                      help="add starting wage, soda and entree prices, and daily opening hours")
    mode.add_argument("--check-ties", type=int, metavar="SHUFFLES",
                      help="refit exact employment OT after each PA wave-2 shuffle and save the costs and effects")
    mode.add_argument("--discrete-bounds", action="store_true",
                      help="bound employment ATT over optimal PA plans on exact PA/NJ overlap")
    mode.add_argument("--compare-pa", action="store_true",
                      help="compare PA employment transitions and leave-one-out prediction errors")
    args = ap.parse_args()
    if args.check_ties is not None:
        if args.check_ties < 1:
            ap.error("--check-ties requires at least one shuffle")
        d = load_card_krueger()
        seed = 0
        result = check_ot_ties(d, args.check_ties, seed=seed)
        out = args.out or Path("results/card_krueger_ties")
        out.mkdir(parents=True, exist_ok=True)
        result.to_csv(out / "tie_diagnostic.csv", index=False)
        (out / "run_metadata.json").write_text(json.dumps(dict(
            git_commit=git_commit(), n_pa=int(d.nj.eq(0).sum()), n_nj=int(d.nj.eq(1).sum()),
            seed=seed, shuffles=args.check_ties), indent=1))
        print(result.drop(columns="shuffle").agg(["min", "max"]).to_string())
        return
    if args.discrete_bounds:
        d = load_card_krueger()
        result, optimal_cost = discrete_bounds(d)
        out = args.out or Path("results/card_krueger_discrete_bounds")
        out.mkdir(parents=True, exist_ok=True)
        result.to_csv(out / "discrete_bounds.csv", index=False)
        (out / "run_metadata.json").write_text(json.dumps(dict(
            git_commit=git_commit(), n_pa=int(d.nj.eq(0).sum()), n_nj=int(d.nj.eq(1).sum()),
            n_nj_overlap=int(result.n_nj.iloc[0]), pa_transport_cost=optimal_cost,
            assumption="PA and NJ share untreated transition probabilities conditional on wave-1 employment."),
            indent=1))
        print(result.to_string(index=False))
        return
    if args.compare_pa:
        compare_pa(load_card_krueger(), args.out or Path("results/card_krueger_pa"))
        return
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
