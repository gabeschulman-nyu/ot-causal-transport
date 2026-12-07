# Results

Every folder named here records the git commit it was run from in `run_metadata*.json`, and `docs/cluster.md` lists
the command behind it.

## Simulations of Torous et al.

`results/torous_sims` (180 runs at commit 97b2d1b of the earlier, private repository, whose simulation and estimator
code is identical to the first commit here, 0d47db4). Three designs, 20 runs each, n = 3,000 per sample: the bivariate
design of Torous et al. (App. C.1), their convex design at d = 2, 10, 20, 50 and 100 (App. C.2), and a shifted version
of the convex design in which the treated latents are Beta(3, 2), so treated units sit where controls are sparse.
`summary.csv` has means and medians per design, dimension and method; `results.csv.gz` has every run. Scores: eCDF MAD
(the paper's score), W2 to the true counterfactual divided by the W2 between two halves of the true sample ("W2 /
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

## Entropic regularization and intervals

`scripts/entropic_study.py`, no results yet (commands in `docs/cluster.md`). All three parts use the bivariate,
convex and shifted convex designs in two dimensions, with outcomes in their own units. The nonlinear designs fix the
coordinate pairs to (0, 1) and (1, 0), so the map is not constant and stays the same across sample sizes. The convex
designs have heavy tails, which can dominate the distribution scores and widen root-n intervals.

- **Choosing ε.** Each control period is split in two. A map fit on one half of each period pushes the held-out
  pre-period controls forward, and its score is the sliced W2 (64 fixed projections) to the held-out post-period
  controls. Candidate values of ε are fractions of the source controls' total variance in the training half. Each
  estimator takes the fraction with the lowest mean score over the two folds and refits on all controls. Candidates
  whose plans leave the marginals unbalanced are recorded and excluded; if no default candidate balances both folds,
  larger fractions are tried until one does. The criterion measures fit within the controls, and the true
  counterfactual enters only the final scores (sliced W2 and paired unit RMSE).
- **Scaling.** The exact OT map (full plan, nearest-neighbour extension), the entropic map, and the Sinkhorn map of
  Pooladian, Cuturi and Niles-Weed ([2022](https://proceedings.mlr.press/v162/pooladian22a.html), §3), which adds x
  minus the source-to-source entropic map at x to the cross-period entropic map, with the same ε and cost. The
  correction recovers a translation between identical empirical shapes. 20 seeds per design at 300, 1,000, 3,000,
  10,000 and 30,000 observations per cell.
- **Intervals.** Symmetric centered 95% intervals for the mean effect on each outcome, from the absolute deviation of
  the resampled estimate from the full one. Subsampling draws 54 observations per cell without replacement and scales
  the half-width by the square root of the block-to-sample ratio; the bootstrap draws full-size samples with
  replacement. Each resample repeats the choice of ε and the fit. The bivariate and shifted designs use 100 datasets
  of 300 observations per cell, 199 draws per method and dataset, and a true effect of (0.3, −0.2). The two control
  periods are resampled separately, and each treated pair stays together. The tables report coverage, width, and how
  many resamples needed a larger fraction. For Card and Krueger, resampling is stratified by state and keeps both
  waves of a restaurant together (a block of 300 holds 58 Pennsylvania and 242 New Jersey restaurants). Both
  Pennsylvania waves of a restaurant, and every bootstrap copy of it, fall in the same cross-validation fold. The
  application reports interval bounds and widths.

## Bivariate counterfactual densities

`results/bivariate_poster` shows one realization of the affine simulation from
`notebooks/start_here.ipynb` (3,000 observations per sample, NumPy seed 0). Coordinate-wise CiC, exact OT,
entropic OT, debiased entropic OT and GP-smoothed OT all use the same control and treated pre-period samples.
The regularization fractions are selected separately by two-fold cross-validation on the controls.
The true counterfactual is used for evaluation.

All six panels use a Gaussian KDE with isotropic kernel covariance $0.04^2 I$, the same grid, axis limits and
absolute density levels. The dashed gold contour marks the true density at 20% of its peak. Each panel reports
the unnormalized Wasserstein-2 distance to the true counterfactual and Pearson correlation between outcomes.
`summary.csv` also records unit RMSE and RMSE divided by the spread of the truth. `cv.csv` contains the
control validation scores, and `outcomes.csv.gz` contains the plotted points with their original unit index.
The figure illustrates a single seed. The repeated-run comparisons are in the preceding sections.

![Bivariate counterfactual densities](../results/bivariate_poster/bivariate_poster.png)

The selected regularization fractions are 0.01 for the entropic map and 0.03 for the debiased map. In this seed,
coordinate-wise CiC retains a positive correlation (0.807), while the true counterfactual has correlation -0.795.
The joint OT maps recover the negative correlation. Their W2 distances are 0.0435 (exact), 0.0400 (entropic),
0.0327 (debiased) and 0.0335 (GP-smoothed).

The vector PDF is `results/bivariate_poster/bivariate_poster.pdf`. The commands are in `docs/cluster.md`.

The [course poster figures](../figures/README.md) include a four-panel version of the same bivariate draw
and the Card and Krueger store-level violins with subsampling intervals.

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

The replication matches the paper for DiD and comes within 0.06 for the other two; the exact OT gap is the size of the
spread across tied optimal plans of the integer employment counts. All intervals overlap. On these data the choice of
estimator does not change the conclusion of more full-time and fewer part-time employees in New Jersey.

Further experiments (extended outcomes, ties in the exact plan, observed against OT-matched Pennsylvania changes)
are in `docs/card_krueger_experiments.md`.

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
Among workers, 52% report a usual week of 40 hours, so the transport estimators need a rule for ties there.

## ACS: conditional changes-in-changes on worker outcomes

`results/acs_cic` (commit d1f502c; `summary.csv` has every statistic, `runs.csv.gz` every run). Outcomes: workers'
usual weekly hours, with uniform noise on (-0.5, 0.5) to break ties at whole hours, and log wage income, both in
units of the control group's first-year sd. Covariates: 48 cells of sex, age band, education, and race and
ethnicity, all fixed before 2014. ATT learns the 2013 to 2015 map on the control group and applies it to treated
2013; ATC learns it on the treated group and applies it to control 2013. Every method uses every row, with person
weights, and the target's first-year rows are reweighted to its second-year cell shares. Estimates are means over 10
full-sample runs; intervals are 95% percentiles over 100 resamples of states within each group. The placebo splits
the 20 control states into halves of 10, 50 times; its true effect is zero. Placebo W2 is the W2 from the
counterfactual to the observed second year over the W2 between two draws of the observed sample (1 is sampling
noise), within the 12 sex x age x education cells.

2013 to 2015:

| Direction | Method | Hours | Log wage | 35+ hours (points) | Placebo mean (sd): hours | Placebo mean: 35+ hours | Placebo W2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ATT | DiD given x | +0.06 (-0.13, 0.22) | +0.011 (-0.002, 0.029) | +1.0 (0.8, 1.5) | +0.01 (0.12) | +0.8 | 1.07 |
| ATT | OT map, no x | +0.03 (-0.14, 0.19) | +0.010 (-0.004, 0.024) | +0.2 (-0.4, 0.8) | +0.01 (0.14) | 0.0 | 1.08 |
| ATT | OT map within cells | +0.05 (-0.18, 0.21) | +0.013 (-0.002, 0.031) | +0.2 (-0.3, 1.0) | +0.02 (0.13) | +0.1 | 1.14 |
| ATT | entropic map within cells | +0.01 (-0.20, 0.17) | +0.016 (-0.002, 0.032) | +0.9 (0.5, 1.7) | +0.01 (0.13) | +0.8 | 1.15 |
| ATC | DiD given x | +0.09 (-0.08, 0.22) | +0.014 (-0.001, 0.030) | -0.7 (-1.2, -0.3) | 0.00 (0.13) | -0.9 | 1.08 |
| ATC | OT map, no x | +0.03 (-0.19, 0.16) | +0.010 (-0.005, 0.028) | +0.3 (-0.2, 0.9) | +0.02 (0.15) | 0.0 | 1.07 |
| ATC | OT map within cells | +0.03 (-0.10, 0.22) | +0.011 (-0.004, 0.030) | +0.2 (-0.2, 0.8) | -0.01 (0.16) | -0.2 | 1.14 |
| ATC | entropic map within cells | +0.06 (-0.07, 0.24) | +0.015 (0.001, 0.029) | -0.5 (-1.0, 0.0) | +0.03 (0.14) | -0.8 | 1.16 |

2011 to 2013, before the expansion (ATT; ATC is similar):

| Method | Hours | Log wage | 35+ hours (points) | W2 within cells |
| --- | --- | --- | --- | --- |
| DiD given x | -0.09 (-0.25, 0.08) | -0.019 (-0.037, 0.003) | +0.1 (-0.2, 0.7) | 1.01 |
| OT map, no x | -0.11 (-0.34, 0.08) | -0.016 (-0.038, 0.003) | -0.3 (-1.0, 0.1) | 1.03 |
| OT map within cells | -0.12 (-0.29, 0.10) | -0.019 (-0.035, 0.005) | -0.3 (-0.9, 0.3) | 1.08 |
| entropic map within cells | -0.10 (-0.33, 0.08) | -0.014 (-0.030, 0.007) | +0.5 (-0.1, 1.0) | 1.11 |

Findings:

- No method finds a clear effect of the expansion on workers' mean hours (+0.01 to +0.09 hours; intervals about 0.2
  hours either side of zero) or mean log wage (+0.010 to +0.016; only the entropic map's ATC interval excludes zero).
  Before the expansion, 2011 to 2013 gives estimates of similar size and opposite sign (about -0.1 hours, -0.014 to
  -0.019 in log wage), so a log-wage change of about +0.01 is within the drift between years seen without the
  expansion.
- For the share working 35 hours or more, DiD and the entropic map give intervals that exclude zero (ATT +0.9 and
  +1.0 points, ATC -0.5 and -0.7), but their placebo means are of the same size and sign (+0.8 and -0.8 or -0.9).
  These estimates are likely artifacts of the tie at 40 hours, which holds about half the rows: a mean shift or a
  map that averages over targets moves some of those rows across the 35-hour threshold. Both exact OT maps send each row
  to an observed outcome and give +0.2 to +0.3 points with placebo means near zero.
- The covariate cells change little at this sample size: the OT map within cells and the OT map without x give
  close estimates. On the placebo every method reaches a within-cell W2 ratio of 1.07 to 1.16. DiD is as close as
  the maps, which suggests that the 2013 to 2015 change is close to a common shift.

## ACS: held-out evaluation

`results/acs_holdout` (commit 1309372). Each group's 2013 to 2015 map is learned on the
rows that are not held out and predicts the held-out 2015 rows from the held-out 2013 rows of the same group, so the
test needs no assumption about the effect. Held-out rows: 20% of rows at random; held-out states: 20% of each
group's states, which the map never sees. Means over 10 splits of each kind (RMSE: root mean square over splits); W2
as in the section above, within the 12 cells and pooled.

| Held out | Group | Method | Error in mean hours (RMSE) | Error in mean log wage | W2 within cells | W2 pooled |
| --- | --- | --- | --- | --- | --- | --- |
| rows | control | DiD given x | -0.11 (0.18) | -0.003 | 1.13 | 1.12 |
| rows | control | OT map, no x | -0.13 (0.19) | -0.003 | 1.11 | 1.06 |
| rows | control | OT map within cells | -0.08 (0.19) | 0.000 | 1.15 | 1.11 |
| rows | control | entropic map within cells | -0.14 (0.22) | -0.001 | 1.14 | 1.09 |
| rows | treated | DiD given x | +0.03 (0.12) | +0.003 | 1.14 | 1.19 |
| rows | treated | OT map, no x | +0.03 (0.11) | +0.002 | 1.12 | 1.13 |
| rows | treated | OT map within cells | +0.05 (0.12) | +0.004 | 1.17 | 1.07 |
| rows | treated | entropic map within cells | +0.04 (0.12) | +0.005 | 1.14 | 1.02 |
| states | control | DiD given x | -0.01 (0.09) | -0.002 | 1.14 | 1.05 |
| states | control | OT map, no x | -0.01 (0.08) | -0.005 | 1.17 | 1.11 |
| states | control | OT map within cells | +0.02 (0.11) | -0.001 | 1.21 | 1.12 |
| states | control | entropic map within cells | -0.02 (0.11) | +0.001 | 1.19 | 1.18 |
| states | treated | DiD given x | +0.04 (0.15) | +0.003 | 1.15 | 1.16 |
| states | treated | OT map, no x | +0.08 (0.17) | +0.009 | 1.11 | 1.14 |
| states | treated | OT map within cells | +0.02 (0.13) | +0.004 | 1.18 | 1.05 |
| states | treated | entropic map within cells | 0.00 (0.14) | +0.008 | 1.19 | 1.11 |

Findings:

- Every method predicts held-out rows and held-out states with W2 ratios of 1.02 to 1.21. Holding out states costs
  little, which suggests that a group's 2013 to 2015 map is close to the same across its states.
- DiD and the three OT maps miss the mean hours by at most 0.22 (RMSE) and the mean log wage by at most 0.01.

## ACS: bounds on the hours effects

`results/acs_bounds` (commit 8a975b3). Usual hours are whole numbers (52% report 40), and the methods above break
the ties with uniform noise on (-0.5, 0.5). That noise assumes the unobserved rank is independent of the group
given hours. Without it the discrete changes-in-changes model of Athey and Imbens (2006, Theorem 4.1 in
Econometrica; 4.2 in NBER t0280) identifies only bounds. Within each of the 48 cells, from the weighted empirical
CDFs of whole hours in the source group's two years (F00, F01) and the target's first year (F10), the
counterfactual CDF lies between F10(F00^(-1)(F01)) and F10(F00^-1(F01)), where the two inverses take the largest
and the smallest support point of F00 at the level F01(y). The cells are combined with the target's second-year
shares, as above. The point under the independence assumption (their Theorem 4.1 in t0280) is the same computation
with F00 interpolated between support points, and it lies within the bounds. The runs reuse the states drawn
above. "Bounds" is the identified set on the full sample; "95% interval for the set" takes the 2.5% quantile of
the lower bound and the 97.5% quantile of the upper bound over the 100 state resamples.

| Direction | Estimand | Bounds | 95% interval for the set | Point under independence | Placebo: bounds contain 0 | Placebo: width |
| --- | --- | --- | --- | --- | --- | --- |
| ATT | mean hours | (-2.05, 0.78) | (-2.70, 1.39) | +0.04 (-0.18, 0.20) | 50 of 50 | 3.1 |
| ATT | 35+ hours (points) | (-1.0, 1.5) | (-2.0, 4.0) | +0.2 (-0.3, 0.9) | 50 of 50 | 3.1 |
| ATC | mean hours | (-0.59, 2.50) | (-1.02, 2.88) | +0.10 (-0.05, 0.24) | 50 of 50 | 3.1 |
| ATC | 35+ hours (points) | (-0.8, 1.7) | (-1.6, 2.4) | +0.3 (-0.2, 0.9) | 49 of 50 | 2.9 |

Before the expansion (2011 to 2013): ATT mean hours (-1.93, 0.91), point -0.10; ATC (-1.36, 1.74), point -0.05.

Share of runs whose estimate of the 35+ hours effect lies within the same run's bounds (`within_bounds.csv`; 2013
to 2015, state resamples / placebo splits):

| Method | ATT | ATC |
| --- | --- | --- |
| OT map within cells, OT map without x | 1.00 / 1.00 | 1.00 / 1.00 |
| entropic map within cells | 0.98 / 0.96 | 0.94 / 0.94 |
| DiD given x | 0.93 / 0.96 | 0.65 / 0.92 |

Findings:

- Without an assumption on how ties at whole hours are broken, the data do not sign the effect on mean hours: the
  identified set is about 3 hours wide, and every method's estimate lies inside it in every run.
- The point under independence agrees with the methods above on mean hours (+0.04 and +0.10). On the 35+ hours
  share it gives +0.2 and +0.3 points with placebo mean 0.0, close to the exact OT maps (+0.2 and +0.3) and away
  from the +0.9 and +1.0 points of DiD and the entropic map. Those methods fall outside the bounds in some runs,
  mostly for the ATC, which is consistent with their 35+ hours estimates being an artifact of the tie at 40 hours.

## ACS: several outcomes at once

`results/acs_mixed` (commit 8c0f514); method, designs and full results in `docs/mixed_outcomes.md`. Everyone in the
sample, working or not, with four outcomes: usual weekly hours, earnings, weeks worked and insurance type (uninsured,
Medicaid, other). The outcomes are embedded in one continuous vector, moved by the OT conditional flow given each
row's covariates, and decoded by a classifier draw. The comparators are exact OT maps on the embedded outcomes,
within 48 cells or given covariates within 12 cells.

Mean joint TV over 504 outcome cells, relative TV in parentheses (0 recovers the whole change, 1 is no change):

| method | rows | states | people not seen (cells) | placebo | pre-period |
| --- | ---: | ---: | ---: | ---: | ---: |
| no change | 0.095 (1.00) | 0.095 (1.00) | 0.092 (1.00) | 0.069 (1.00) | 0.035 (1.00) |
| OT map within cells | 0.044 (0.34) | 0.052 (0.43) | 0.062 (0.62) | 0.046 (0.61) | 0.063 (2.03) |
| OT map given covariates | 0.051 (0.44) | 0.059 (0.53) | 0.082 (0.88) | 0.055 (0.76) | 0.080 (2.64) |
| flow | 0.041 (0.31) | 0.049 (0.40) | 0.042 (0.36) | 0.038 (0.47) | 0.042 (1.25) |

- The flow has the lowest joint TV in every design, and its lead is largest on people the fit has not seen (relative
  TV 0.36 against 0.62).
- Before the expansion every method does worse than no change, so the cross-group assumption appears not to hold in
  2011 to 2013.
- The flow puts the expansion's effect on Medicaid enrolment at +9.1 (ATT) and +9.5 (ATC) points, and on the
  uninsured share at −6.2 and −7.5 points, against +7.1 and −4.0 for DiD. It shows no effect on the share working,
  hours or earnings beyond its own placebo error.
- On mean earnings (ATT, $1,000s) the two exact OT maps give +1.43 and +1.29, against −0.35 for the flow and +0.31
  for DiD. The exact maps also have the largest earnings error on people not seen (RMSE 1.32 and 1.59, against 0.47
  for the flow).

![relative TV by design](../results/acs_mixed/relative_tv.png)

The poster figure (`figures/acs_results.pdf`, from `scripts/acs_poster_figure.py`) shows the joint TV in the three
held-out designs and the Medicaid and earnings effects.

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

## GP-smoothed OT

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

Code and results of earlier studies are in a private repository (`gabeschulman-nyu/ot-causal-transport-archive`),
under the git tags `archive/early-studies` and `archive/six-datasets`. Their exact OT maps and W2 values used POT's
default cap of 100,000 network simplex iterations, which stops short of the optimum at a few thousand points per
side; `cic.exact_plan` now raises the cap and checks optimality.
