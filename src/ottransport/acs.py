"""Design of the Medicaid-expansion application: expansion status by state, analysis sample, outcomes."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Medicaid expansion status from the Census Bureau's coverage reports, Table A-1 of each:
#   P60-253 (2015): 24 states and DC had expanded by 1 January 2014.
#   P60-257 (2016): Michigan, New Hampshire and Pennsylvania expanded between 1 January 2014 and 1 January 2015.
#   P60-260 (2017): Alaska, Indiana and Montana expanded between 1 January 2015 and 1 January 2016.
EXPANDED_2014 = ["az", "ar", "ca", "co", "ct", "de", "dc", "hi", "il", "ia", "ky", "md", "ma", "mn", "nv", "nj", "nm",
                 "ny", "nd", "oh", "or", "ri", "vt", "wa", "wv"]
EXPANDED_2014_LATE = ["mi", "nh", "pa"]
EXPANDED_2015 = ["ak", "in", "mt"]


def expansion_group(state: str, post_year: int = 2015) -> str:
    """'treated' (expanded by 1 January 2014), 'control' (not expanded by the end of post_year), or 'dropped'."""
    if state in EXPANDED_2014:
        return "treated"
    late = EXPANDED_2014_LATE + (EXPANDED_2015 if post_year >= 2015 else [])
    return "dropped" if state in late else "control"


# Yes/no outcomes for difference-in-differences; ESR 1, 2, 4, 5 are civilians and armed forces at work or with a job.
BINARY = {"insured": lambda d: d.HICOV == 1, "medicaid": lambda d: d.HINS4 == 1,
          "employer": lambda d: d.HINS1 == 1, "direct_purchase": lambda d: d.HINS2 == 1,
          "employed": lambda d: d.ESR.isin([1, 2, 4, 5]), "worked_last_year": lambda d: d.WKHP.notna()}


def analysis_sample(d: pd.DataFrame, pre: int = 2013, post: int = 2015) -> pd.DataFrame:
    """Citizens aged 26 to 64 with a high school diploma, GED or less (SCHL <= 17), in treated and control states.

    Adds `group`, `period` (0 or 1), the yes/no outcomes, a `worker` flag (positive usual hours and wage income in
    the last 12 months) and the continuous outcomes `hours` (WKHP) and `log_wage` (log WAGP, survey-year dollars).
    """
    d = d[d.year.isin([pre, post]) & d.AGEP.between(26, 64) & (d.CIT != 5) & (d.SCHL <= 17)].copy()
    d["group"] = d.state.map(lambda s: expansion_group(s, post))
    d = d[d.group != "dropped"]
    d["period"] = (d.year == post).astype(int)
    for name, f in BINARY.items():
        d[name] = f(d).astype(int)
    d["worker"] = ((d.WKHP > 0) & (d.WAGP > 0)).astype(int)
    d["hours"] = d.WKHP.astype(float)
    d["log_wage"] = np.log(d.WAGP.where(d.WAGP > 0))
    return d.reset_index(drop=True)



def analysis_sample_all(d: pd.DataFrame, pre: int = 2013, post: int = 2015) -> pd.DataFrame:
    """The sample of analysis_sample, working or not, with four outcomes over the last 12 months (for mixed.py):
      hours: usual weekly hours (WKHP), 0 for anyone who did not work;
      weeks: weeks worked (WKW) as 0 = did not work, 1 = under 14, ..., 6 = 50 to 52;
      earnings: wage plus self-employment income (WAGP + SEMP, survey-year dollars; can be zero or negative for
          someone who worked), 0 for anyone who did not work;
      insurance: 0 uninsured, 1 Medicaid or other means-tested coverage (HINS4), 2 other coverage (HINS4 comes first
          when a person has several).
    Adds `group` and `period` (0 or 1). Workers missing weeks or income are dropped."""
    d = d[d.year.isin([pre, post]) & d.AGEP.between(26, 64) & (d.CIT != 5) & (d.SCHL <= 17)].copy()
    d["group"] = d.state.map(lambda s: expansion_group(s, post))
    d = d[d.group != "dropped"]
    d["period"] = (d.year == post).astype(int)
    work = d.WKHP.fillna(0) > 0
    d["hours"] = d.WKHP.fillna(0).astype(float)
    d["weeks"] = np.where(work, 7.0 - d.WKW, 0.0)
    d["earnings"] = np.where(work, d.WAGP + d.SEMP, 0.0)
    d["insurance"] = np.select([d.HICOV == 2, d.HINS4 == 1], [0.0, 1.0], 2.0)
    return d.dropna(subset=["weeks", "earnings"]).reset_index(drop=True)

def did(d: pd.DataFrame, outcome: str, weight: str = "PWGTP", reps: int = 1000, seed: int = 0):
    """Weighted 2x2 difference in differences of a mean, with a 95% interval from resampling states within group."""
    s = (d.assign(wy=d[outcome] * d[weight]).groupby(["state", "group", "period"])[["wy", weight]].sum()
         .unstack("period"))
    s.columns = [f"{a}_{p}" for a, p in s.columns]
    s = s.reset_index()

    def estimate(x):
        m = {g: [(x[f"wy_{p}"].sum() / x[f"{weight}_{p}"].sum()) for p in (0, 1)] for g, x in x.groupby("group")}
        return (m["treated"][1] - m["treated"][0]) - (m["control"][1] - m["control"][0]), m

    est, means = estimate(s)
    rng = np.random.default_rng(seed)
    by = {g: x for g, x in s.groupby("group")}
    boot = [estimate(pd.concat([x.iloc[rng.integers(0, len(x), len(x))] for x in by.values()]))[0]
            for _ in range(reps)]
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(outcome=outcome, did=est, lo=lo, hi=hi, treated_pre=means["treated"][0],
                treated_post=means["treated"][1], control_pre=means["control"][0], control_post=means["control"][1])


def group_years(d: pd.DataFrame, kind: str, rng) -> list[np.ndarray]:
    """Row indices of control period 0, control period 1, treated period 0 and treated period 1. kind 'boot' draws
    states with replacement within each group (rows repeat); 'placebo' splits the control states at random into a
    pseudo-treated half and a control half."""
    by_state = d.groupby("state").groups
    states = {g: sorted(x.state.unique()) for g, x in d.groupby("group")}
    if kind == "boot":
        states = {g: list(rng.choice(s, len(s))) for g, s in states.items()}
    elif kind == "placebo":
        s = list(rng.permutation(states["control"]))
        states = {"treated": s[:len(s) // 2], "control": s[len(s) // 2:]}
    period = d.period.to_numpy()
    out = []
    for g, p in (("control", 0), ("control", 1), ("treated", 0), ("treated", 1)):
        idx = np.concatenate([np.asarray(by_state[s]) for s in states[g]])
        out.append(idx[period[idx] == p])
    return out


def draw(idx, w, n, rng):
    """n rows of idx drawn with replacement, with probability proportional to the weights w."""
    return rng.choice(idx, n, p=w[idx] / w[idx].sum())


def wquantile(x, w, q):
    o = np.argsort(x)
    cw = np.cumsum(w[o]) / w.sum()
    return x[o][np.minimum(np.searchsorted(cw, q), len(x) - 1)]


def summaries(Y, w, ycols, qs=(0.1, 0.5, 0.9)):
    """Weighted means and quantiles of each outcome, their correlation, and the share working 35 hours or more."""
    w = np.ones(len(Y)) if w is None else w
    s = {}
    for j, v in enumerate(ycols):
        s[f"mean_{v}"] = np.average(Y[:, j], weights=w)
        for q in qs:
            s[f"q{int(q * 100)}_{v}"] = wquantile(Y[:, j], w, q)
    m = np.average(Y, axis=0, weights=w)
    cov = np.cov((Y - m).T, aweights=w)
    s["corr"] = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
    if "hours" in ycols:
        s["share_35_hours"] = np.average(Y[:, ycols.index("hours")] >= 34.5, weights=w)
    return s
