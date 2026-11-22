# Results

Every folder named here records the git commit it was run from in `run_metadata*.json`, and `docs/cluster.md` lists
the command behind it.

## Simulations of Torous et al.

`results/torous_sims` (180 runs at commit 97b2d1b of the archived repository, whose simulation and estimator code
is identical to `main` here). Three designs, 20 runs each, n = 3,000 per sample: the bivariate design of Torous et
al. (App. C.1), their convex design at d = 2, 10, 20, 50 and 100 (App. C.2), and a shifted version of the convex
design in which the treated latents are Beta(3, 2), so treated units sit where controls are sparse. `summary.csv`
has means and medians per design, dimension and method; `results.csv.gz` has every run. Scores: eCDF MAD (the
paper's score), W2 to the true counterfactual divided by the W2 between two halves of the true sample ("W2 /
floor"), and unit-level error. Medians of W2 / floor:

| Design | d | DiD | CiC per coordinate | exact OT map | entropic, ε 0.01 | entropic, ε 0.1 | Monge-gap map |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bivariate | 2 | 22.59 | 22.67 | 1.95 | 1.72 | 4.78 | 4.05 |
| shifted | 2 | 3.96 | 4.05 | 0.92 | 1.18 | 0.46 | 26.58 |
| shifted | 10 | 1.98 | 2.42 | 1.72 | 0.83 | 0.68 | 11.99 |
| shifted | 50 | 2.43 | 2.55 | 7.04 | 0.97 | 0.94 | 28.74 |

- Bivariate design: the exact OT map's eCDF MAD is 0.0073 (published 0.008). The entropic map at ε = 0.01 has a
  lower W2 / floor (1.72 against 1.95) and unit-level error (0.105 against 0.160). Larger ε shrinks the map toward
  the mean and does worse.
- Shifted design: the exact OT map degrades with dimension, from 0.92 at d = 2 to 7.04 at d = 50, since its
  nearest-neighbour step reaches into regions without controls. The entropic map stays near or below 1 at every d.
  The best ε differs between designs, so ε has to be chosen from the data.
- Convex design: at d >= 10 every method has W2 / floor between 1.0 and 1.7, and the scores do not separate the
  methods. The 1/x^2 terms of the gradient give heavy tails, so the mesh of the eCDF score (minimum to maximum of
  the sample) is wide, and our eCDF MADs are below the paper's Table 1 (CiC about 0.0007 against 0.008 to 0.010).
  The paper draws coordinate pairs with replacement, and so do we; at d = 2 some draws make the counterfactual
  constant, and those runs have a NaN W2 / floor.
- The Monge-gap map (standardized outcomes, 1,000 steps) is far off in the shifted design and needs tuning before
  it enters the comparison.
- Values of W2 / floor below 1 are possible: each prediction and its truth share n = 3,000 units, while the floor
  compares two halves.

## Card and Krueger

`results/card_krueger` (commit 97b2d1b, as above): effects on full- and part-time employees per store, with 95%
subsampling intervals (block 300, 10,000 replications, as in the paper), and the leave-one-out error of each map
within Pennsylvania.

| Method | Full-time (95% interval) | Part-time (95% interval) | Torous et al. Table 2 |
| --- | --- | --- | --- |
| DiD | 3.45 (1.93, 4.96) | -1.00 (-2.48, 0.47) | 3.45 / -1.00 |
| CiC per coordinate | 2.61 (1.43, 3.80) | -1.47 (-3.13, 0.19) | 2.61 / -1.52 |
| exact OT map | 3.01 (1.55, 4.47) | -1.77 (-3.37, -0.16) | 3.07 / -1.79 |
| entropic, ε 0.01 | 2.86 (1.43, 4.29) | -1.46 (-3.07, 0.15) | |
| entropic, ε 0.03 | 2.80 (1.39, 4.20) | -1.64 (-3.22, -0.06) | |
| entropic, ε 0.1 | 2.71 (1.37, 4.04) | -1.90 (-3.43, -0.38) | |
| entropic, ε 0.3 | 2.48 (1.29, 3.67) | -2.07 (-3.48, -0.67) | |
| Monge-gap map | 2.61 | -1.55 | |

The replication matches the paper for DiD and comes within 0.06 for the other two; the exact OT gap likely comes
from ties in the integer employment counts. All intervals overlap. On these data the choice of estimator does not change the
conclusion of more full-time and fewer part-time employees in New Jersey.

## ACS: Medicaid expansion design

`results/acs_design` (commit 68291af). Treated: the 24 states and DC that expanded Medicaid by 1 January 2014.
Control: the 20 states that had not expanded by the end of 2015. Dropped: the six states that expanded in 2014 or
2015 (Michigan, New Hampshire, Pennsylvania, Alaska, Indiana, Montana). Expansion status comes from Table A-1 of the
Census Bureau's coverage reports P60-253, P60-257 and P60-260. Sample: citizens aged 26 to 64 with a high school
diploma, GED or less, about 213,000 control and 239,000 treated adults per year (2013 and 2015).

Weighted difference in differences with 95% intervals from resampling states within each group (1,000 draws):

| Outcome | Change in treated minus change in control | 95% interval |
| --- | --- | --- |
| Medicaid | +7.2 points | (5.2, 8.8) |
| any insurance | +4.0 points | (1.6, 6.1) |
| employer coverage | -1.0 points | (-2.0, -0.1) |
| direct purchase | -1.7 points | (-2.7, -0.6) |
| employed | +0.1 points | (-0.7, 0.8) |
| worked in the last 12 months | -0.1 points | (-0.7, 0.6) |

The design reproduces a coverage gain with no detectable change in employment, which supports restricting the
transport estimators to workers (positive hours and wage income, about 130,000 to 150,000 per group and year).
Among workers, 52% report a usual week of exactly 40 hours, so the transport estimators need a rule for that atom.

## Summary figure

`results/summary_figure.png` (`uv run python scripts/summary_figure.py`): the bivariate and shifted designs, and
the Card and Krueger estimates against Table 2 of Torous et al.

## Earlier studies

Code and results are in the read-only repository `gabeschulman-nyu/ot-causal-transport-archive`, under the git tags `archive/six-datasets` and
`archive/early-studies`; the Tahoe-100M work
continues in `gabeschulman-nyu/tahoe-cic-flow`.

All W2 values and exact OT maps in those studies were computed with POT's default cap of 100,000 network simplex
iterations, which stops short of the optimum at a few thousand points per side. Every Tahoe task hit the cap, so the
earlier Tahoe W2 values are upper bounds and the earlier "OT map" rows used a plan that is not optimal. On random
5-dimensional samples of the Tahoe sizes the capped W2 was 1% to 6% too high. `cic.exact_plan` now raises the cap
and checks optimality.
