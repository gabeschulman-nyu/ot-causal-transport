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
