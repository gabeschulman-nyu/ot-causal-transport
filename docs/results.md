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

## ACS: changes-in-changes on worker outcomes

`results/acs_transport` (commit 8bb41c4; `summary.csv` has every statistic, `runs.csv.gz` every run). Each method
learns a map from control 2013 to control 2015 among workers and applies it to treated 2013; the effect is treated
2015 minus the counterfactual. Person weights enter through weighted draws: the OT and entropic maps are fit on 3,000
draws per control cell, DiD and CiC on 50,000, and the counterfactual is computed for 20,000 draws from treated
2013. Hours get uniform noise on (-0.5, 0.5) to break the atom at 40. Intervals are 95% percentiles over 200
resamples of states within each group; each resample also redraws the subsamples, so the intervals are wider than
the sampling error of the point estimate (a mean over 10 draws). The placebo splits the 20 control states at random
into 10 pseudo-treated and 10 pseudo-control states, 50 times; its true effect is zero.

Specifications cross the outcome pair ((hours, log wage) or (log wage, log personal income)), the scale (outcomes in
their units, "raw", or divided by the source sd, "std") and covariates (none, or a linear location model in age,
sex, race and ethnicity, marital status and education). The table below is (hours, log wage), std, no covariates.

| Method | Hours | Log wage | Share at 35+ hours (points) | Placebo W2 / floor |
| --- | --- | --- | --- | --- |
| DiD | +0.08 (-0.20, 0.33) | +0.013 (-0.014, 0.032) | +0.8 (0.2, 1.5) | 1.10 |
| CiC per coordinate | +0.07 (-0.21, 0.32) | -0.009 (-0.035, 0.010) | +0.2 (-0.6, 1.1) | 1.11 |
| OT map (Torous et al.) | -0.02 (-0.57, 0.62) | +0.013 (-0.039, 0.057) | +0.6 (-1.6, 2.2) | 1.32 |
| entropic map, eps 0.01 | -0.06 (-0.63, 0.61) | +0.017 (-0.035, 0.060) | +0.9 (-0.4, 3.1) | 1.36 |
| entropic plan draws, eps 0.01 | -0.06 (-0.62, 0.62) | +0.017 (-0.035, 0.060) | +0.5 (-1.6, 2.1) | 1.35 |
| entropic map, eps 0.1 | -0.24 (-0.74, 0.39) | +0.040 (-0.008, 0.083) | -0.9 (-2.9, 0.2) | 1.61 |
| entropic plan draws, eps 0.1 | -0.25 (-0.75, 0.39) | +0.040 (-0.009, 0.081) | 0.0 (-2.2, 1.3) | 1.35 |

Findings:

- In the standardized specifications, no method detects an effect of the expansion on workers' mean hours or mean
  log wage, and the OT map, CiC and plan draws detect none on the correlation or on the 10th, 50th and 90th
  percentiles of log wage. The OT-based intervals are about twice as wide as those of DiD, partly because their
  maps are fit on 3,000 draws per cell. Where an interval excludes zero (DiD for the 10th percentile of log wage,
  the eps 0.1 entropic map for the correlation and the 90th percentile), the placebo shows a bias of similar size.
- The DiD estimate for the share working 35 hours or more (+0.8 points) is likely an artifact: the placebo gives
  +0.5 points (sd 0.4) for the same statistic, since adding a mean shift to a heaped distribution moves mass across
  the threshold. CiC per coordinate and the OT methods give placebo means near zero for it without covariates.
- In raw units hours dominate the cost (variance about 100 against about 0.8 for log wage), and the entropic map
  stops using log wage. It then maps treated workers onto the control log-wage distribution and loses the level
  difference between the groups: the log-wage effect is +0.09 to +0.13 with intervals that exclude zero, while the
  placebo, where the two groups have similar levels, shows no bias. The same specification shrinks the correlation
  by 0.16 to 0.36 and inflates the 90th percentile of log wage by 0.4 to 0.6, in the placebo as well. Standardizing
  the outcomes removes most of these distortions; the outcome scale is part of the identifying assumption, not a
  numerical detail.
- The barycentric entropic map shrinks the spread of the counterfactual (placebo W2 ratio up to 4.2 in raw units,
  1.61 at eps 0.1 in std units). Plan draws from the same entropic plan keep the spread (1.22 to 1.46 in every
  specification) and give the same mean effects.
- A linear location model in covariates interacts with the 40-hour atom: with covariates, CiC, OT and plan draws at
  eps 0.1 show placebo biases of 0.7 to 4.3 points in the share at 35+ hours.
- On the placebo, DiD and CiC reproduce the pseudo-treated 2015 joint distribution best (W2 ratio 1.00 to 1.15),
  the OT map and plan draws next (1.15 to 1.46). Between control states the 2013 to 2015 change looks close to a
  common shift, and the transport maps carry more estimation noise at 3,000 draws per cell.
- (log wage, log income) has no atom and gives the same picture: mean effects near zero with intervals of about
  plus or minus 0.05, and no raw-unit bias, since both coordinates have similar scales.

## Conditional changes-in-changes: simulations

`results/condot_sims` (commit 93af9a2) and `results/condot_rotated` (commit 7458915); setup and methods in
`docs/condot.md`. Six covariate cells, x = (x1, x2) with x1 in {0, 1} and x2 in {0, 1, 2}, with more treated units
in the high cells; the period-1 map and the effect change with x. The ATT row predicts the treated group's period-1
Y(0) with a map learned on the controls; the ATC row predicts the controls' period-1 Y(1) with the treated group's
map. Scores are W2 to the true counterfactual sample over a split-half floor (1.0 is the noise floor), medians over
10 seeds. Flows use 4,000 steps, 12 conditions of 128 points per step, and a width-128, depth-3 network.

- `condot_sims`: Beta latents, a map with a cell-dependent rotation, scale, shift and a tanh term; designs
  "mirrored" and "shifted", n = 1,500 and 6,000 per group and period. Ranges below are over the four settings.
- `condot_rotated`: Gaussian latents within each cell, controls long along one axis, treated tighter and moved
  along that axis; the map is affine with its axes turned 0.6 to 1.1 radians from the controls' axes. Random pairing
  then converges to a flow with a rotation that the OT map lacks. "Random-pair limit" applies that population flow,
  computed from the true laws.

| Method | Cells, ATT | Cells, ATC | Rotated, ATT (1,500 / 6,000) | Rotated, ATC (1,500 / 6,000) |
| --- | --- | --- | --- | --- |
| DiD given x | 3.0 to 7.2 | 3.4 to 6.5 | 4.5 / 8.2 | 5.2 / 9.3 |
| OT map, no x | 3.9 to 7.2 | 3.4 to 8.9 | 3.0 / 4.2 | 4.8 / 6.7 |
| OT map on residuals given x | 1.9 to 3.7 | 2.1 to 3.8 | 1.6 / 2.3 | 3.8 / 5.2 |
| Flow given x, OT pairs | 1.5 to 1.8 | 1.3 to 1.7 | 1.5 / 2.0 | 1.9 / 2.2 |
| Flow given x, random pairs | 1.4 to 1.6 | 1.4 to 1.8 | 2.7 / 5.4 | 1.8 / 2.6 |
| Flow given x and group, OT pairs (one model) | 1.3 to 1.7 | 1.3 to 1.6 | 1.5 / 1.5 | 1.5 / 1.5 |
| Random-pair limit (oracle) | | | 2.9 / 4.8 | 1.3 / 2.0 |

- Conditioning on x accounts for most of the gain: without x, the OT map sits 3 to 9 times above the floor, with
  mean errors of 0.2 to 0.4 of the spread, and DiD given x does no better.
- The table keeps six methods. `results.csv.gz` also has the exact OT map within each cell (1.7 to 2.3 for the
  ATT, but 5.2 and 7.0 for the ATC on the rotated design, where the controls spread beyond the tighter treated
  sample and the nearest-neighbour extension is flat) and the flow without x (as poor as the OT map without x).
  Both are left out because the first needs discrete covariates and the second repeats the no-x comparison.
- On the rotated design, random pairing misses the ATT: the flow trained on random pairs lands near the population
  limit of random pairing (2.7 against 2.9 at n = 1,500, 5.4 against 4.8 at 6,000), with a mean error near 0.25 of
  the spread. OT pairs score lower than random pairs on all 20 seeds for the ATT. On the Beta cells the two pairings
  tie, which suggests that design's maps are too close to the transport maps that random pairing reaches.
- The joint model in (x, group) scores 1.3 to 1.7 throughout and is the best or close to the best in every column.
  Sharing weights across the two groups does not appear to shrink the effects (mean errors 0.02 to 0.08).
- The flow given x with OT pairs moves away from the floor as n grows on the rotated design (1.5 to 2.0 for the
  ATT). The floor shrinks with n while the training budget and minibatch size stay fixed, so minibatch pairing bias
  may account for the gap. On one rotated task (seed 0) the held-out loss levels off by step 800 (n = 1,500, where
  it rises afterwards and early stopping keeps step 800) or 1,400 (n = 6,000), so more steps would not close it.
- Fit times varied by a factor of up to 40 across CPU nodes for the same task, so the run times in
  `results.csv.gz` do not compare methods.

## GP-smoothed OT (Gabriel)

`results/gp_runs.csv.gz` (commit cb14302; 20 seeds per setting; Card and Krueger baselines from
`results/card_krueger`). GP-smoothed OT fits independent RBF GPs (length scale 1 sd of the inputs, noise 0.1,
`normalize_y=True`) to the exact OT displacements of the controls and applies them to the target. Far from the
controls a GP returns to its prior mean, which with `normalize_y=True` is the mean displacement, so the map reverts
to a difference-in-differences shift there. Median unit error (RMSE over the spread of the truth), d = 2:

| Setting | n | GP-smoothed OT | exact OT map | entropic map, eps 0.03 |
| --- | --- | --- | --- | --- |
| bivariate | 200 / 1,600 | 0.26 / 0.10 | 0.46 / 0.20 | 0.31 / 0.14 |
| convex, fixed pairs | 400 / 800 | 0.96 / 0.90 | 0.97 / 0.96 | 0.77 / 0.82 |
| convex-shifted, fixed pairs | 400 / 800 | 0.96 / 1.17 | 0.61 / 0.75 | 0.44 / 0.46 |
| convex-shifted, random pairs | 400 / 800 | 2.04 / 1.32 | 0.50 / 0.56 | 0.37 / 0.38 |

GP smoothing helps on the linear bivariate design and hurts where the treated group sits where controls are sparse,
consistent with the reversion to the mean displacement. Card and Krueger: GP-smoothed OT 2.80 / -2.02 (full- and
part-time effects), paired GP 1.34 / -1.32 with a Pennsylvania leave-one-out error of 10.9 against 14.3 for the
exact OT map. The paired GP predicts each store's own wave-2 outcome and shrinks the spread, so its lower error does
not make its effect estimate more credible.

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
