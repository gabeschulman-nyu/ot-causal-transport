# Transporting several outcomes at once, some of them discrete

`scripts/acs_mixed.py`, `src/ottransport/mixed.py`, results in `results/acs_mixed`. The method was developed in
`gabeschulman-nyu/mixed-outcome-transport` and ported here at its commit c13f6e0.

## The question

Changes-in-changes asks what the treated group's outcomes would have looked like without treatment. It learns how the
control group's outcome distribution changed from one year to the next and applies the same change to the treated
group's first-year rows. Optimal transport (OT) and flow matching give that change for many outcomes jointly and given
covariates.

Real outcomes are often not continuous. In the ACS, 35% of the sample reports a usual week of 40 hours, a
third did not work at all, and insurance type has three levels with no order. A continuous map on these values as
numbers spreads the atoms at 0 and 40 hours over a range, puts insurance types in an order and returns values between
levels. The outcomes are also linked: a person who did not work has zero weeks and zero earnings.

The method here codes all four outcomes into one continuous vector, transports the codes with an OT conditional flow
given each person's covariates, and decodes the result back to valid outcomes.

## The data

The 2014 Medicaid expansion in the ACS public-use person records, 2013 to 2015 (2011 to 2013 for the pre-period
design). The sample is citizens aged 26 to 64 with a high school diploma, a GED or less, in states that expanded
Medicaid by 1 January 2014 (treated) or had not expanded by the end of 2015 (control). Everyone is in the sample,
working or not: about 241,000 treated and 216,000 control rows in 2013. The outcomes cover the last 12 months:

| outcome | kind | values | treated states, 2015 |
| --- | --- | --- | --- |
| usual weekly hours | ordered, two large atoms | 0 (did not work), 1 to 99 | 68% worked; 35% at 40 hours |
| earnings | an amount with an atom at 0 | wages plus self-employment income, survey-year dollars; 0 for non-workers | mean $25k; worker median $30k |
| weeks worked | ordered | 0 (did not work), then 6 bins | 54% at 50 to 52 weeks |
| health insurance | categorical, no order | uninsured, Medicaid, other coverage | 12% uninsured, 30% Medicaid |

## The method

![coding, flow and decoder](mixed_outcomes_method.svg)

1. **Code the outcomes as one continuous vector.** Each level of hours and weeks, and each distinct amount of earnings,
   owns a slice of standard normal quantiles as wide as its weighted share. Not working owns the bottom 32% of the
   scale, and 40 hours a slice of about 35%. A level is coded as the middle of its slice plus Gaussian noise with the
   sd of a uniform draw over the slice, so neighbouring levels overlap a little. Each insurance type is a corner of an
   equilateral triangle plus N(0, 0.3²) noise per coordinate, so the three types are equally far apart. The five
   coordinates (hours, earnings, weeks, and two for insurance) are standardized. Nothing in the coding is learned,
   and the noise is redrawn at every training step.
2. **Fit a conditional flow between the two years.** An OT conditional flow matching model learns a velocity field
   v(z, s; x) that moves the coded first-year outcomes z to the coded second-year outcomes, given each row's
   covariates x (age, sex, detailed education, Hispanic origin, race, citizenship type, and the group) through FiLM
   layers. Training pairs the rows of each minibatch across years by exact OT on |z − z′|² + |x − x′|², within the 12
   sex × age band × education cells of each group. The loss is the squared error between v and z₁ − z₀ along the
   straight path, with no special handling of the discrete outcomes. One fit takes a median of 2.7 minutes on one GPU.
3. **Decode with a classifier.** A small network, fit by cross-entropy on real second-year rows coded with fresh
   noise, gives p(level | z, x) for hours, weeks and insurance. Each transported row draws its hours from that
   posterior. Zero hours sets weeks and earnings to 0; a worker draws weeks from the worked bins. Insurance is drawn
   the same way. Earnings take the amount whose slice contains the transported value.

The counterfactual for a treated person is their first-year outcomes, coded, moved by the control group's flow given
their covariates, and decoded.

Compared against:

- **OT map within cells:** exact OT on the coded outcomes between the two years within each of 48 sex × age band ×
  education × race and ethnicity cells. Each first-year row is sent to an observed second-year row (Torous, Gunsilius
  and Rigollet 2024), so it needs no decoder.
- **OT map given covariates:** the same on outcomes and covariates jointly, within the 12 coarser cells.
- **No change:** the target's first-year rows as they are, which gives the size of the change to recover.

## How the methods are scored

A counterfactual cannot be checked, so each method is scored where the answer is observed. Every design picks a
source (whose change is learned) and a target (whose first-year rows are moved); the target's second year is held
out and is the truth.

| design | what is held out | what it tests |
| --- | --- | --- |
| rows | 20% of the rows of each group and year, at random | fitting the change |
| states | 20% of each group's states | applying the change to states not seen |
| cells | 3 of the 12 sex × age × education cells, in both groups | applying the change to people not seen |
| placebo | none; control states split at random into two halves, 2013 to 2015 | ATT and ATC whose truth is zero |
| pre | none; expansion and non-expansion states, 2011 to 2013, states resampled | ATT and ATC before the expansion |

Each design is repeated 10 times with new splits. In rows, states and cells each group's own change is learned on its
training rows and applied to its held-out first-year rows. In placebo and pre the change is learned on one group and
applied to the other, as for a real effect, and the coding, flow and decoder never see the target. In every design the
target's first-year rows are reweighted to its second-year shares of the 48 cells.

- **Joint TV.** Hours in 6 bands (0, 1 to 34, 35 to 39, 40, 41 to 49, 50 or more) × weeks (7) × insurance (3) ×
  earnings in 4 bands (0 or less, up to $20k, up to $40k, more) make 504 cells. TV is half the summed absolute
  difference between the predicted and the true shares of the cells: 0 is a perfect match and 1 no overlap. A method
  scores well only if it gets the outcomes right together.
- **TV within cells.** The same TV inside each of the 12 sex × age × education cells, averaged with the target's
  weights. A method that gets the population right by mixing up who moves where scores worse here.
- **Floor.** Two samples from the same population differ by chance. Each TV has a floor, the TV between a same-size
  draw of the true rows and all the true rows. A method that gets the population right scores about the floor.
- **Relative TV** = (TV − floor) / (no-change TV − floor). 0 means the method recovers everything a perfect method
  could, 1 means it does no better than leaving the rows unmoved, and above 1 means it moves them the wrong way.
- **RMSE of summaries** over repetitions and both evaluations of each design: share working, mean hours, share at
  40 hours, share at 50 to 52 weeks, mean earnings, worker median earnings, share uninsured, share on Medicaid.

**Effects.** A separate design estimates the expansion itself, 2013 to 2015. ATT is the treated 2015 rows minus the
treated 2013 rows moved by the control group's change. ATC is the control 2013 rows moved by the treated group's
change minus the control 2015 rows. The estimate uses the states as they are, and its sd comes from 19 resamples of
states within each group. The reference is the difference in differences (DiD) of each summary, with first-year rows
reweighted to second-year cell shares.

## Results

All numbers are from commit 8c0f514 (`results/acs_mixed`, run 30258980). They match the source repository's run at
c13f6e0 to the third decimal: the flow, the OT map given covariates and no change agree per evaluation to within
0.0001 joint TV, and the OT map within cells to within 0.001.

![relative TV by design](../results/acs_mixed/relative_tv.png)

### The flow recovers the joint distribution best in every design with a real change

Mean joint TV, with relative TV in parentheses:

| method | rows | states | cells | placebo | pre |
| --- | ---: | ---: | ---: | ---: | ---: |
| sampling floor | 0.017 | 0.018 | 0.014 | 0.011 | 0.008 |
| no change | 0.095 (1.00) | 0.095 (1.00) | 0.092 (1.00) | 0.069 (1.00) | 0.035 (1.00) |
| OT map within cells | 0.044 (0.34) | 0.052 (0.43) | 0.062 (0.62) | 0.046 (0.61) | 0.063 (2.03) |
| OT map given covariates | 0.051 (0.44) | 0.059 (0.53) | 0.082 (0.88) | 0.055 (0.76) | 0.080 (2.64) |
| flow | 0.041 (0.31) | 0.049 (0.40) | 0.042 (0.36) | 0.038 (0.47) | 0.042 (1.25) |

Mean TV within the 12 cells, with relative TV in parentheses:

| method | rows | states | cells | placebo | pre |
| --- | ---: | ---: | ---: | ---: | ---: |
| sampling floor | 0.048 | 0.053 | 0.023 | 0.033 | 0.023 |
| no change | 0.137 (1.00) | 0.144 (1.00) | 0.103 (1.00) | 0.096 (1.00) | 0.074 (1.00) |
| OT map within cells | 0.107 (0.66) | 0.122 (0.76) | 0.086 (0.78) | 0.103 (1.10) | 0.108 (1.67) |
| OT map given covariates | 0.112 (0.72) | 0.127 (0.81) | 0.107 (1.05) | 0.111 (1.24) | 0.122 (1.95) |
| flow | 0.100 (0.59) | 0.112 (0.65) | 0.057 (0.42) | 0.077 (0.70) | 0.077 (1.06) |

- In rows and states the flow is ahead of the OT map within cells by 0.003 joint TV and by 0.007 to 0.010 within
  cells. Both recover 57% to 69% of the joint change.
- The gap widens on people the fit has not seen. In cells the flow recovers 64% of the joint change and 58% of the
  change within cells, against 38% and 22% for the OT map within cells. An OT map can send a row only to an observed
  second-year row of a seen cell; the flow conditions on covariates and extends to new ones.
- In the placebo the change is learned on one half of the control states and applied to the other. The flow recovers
  53% of the joint change. Both OT maps do worse than no change within cells (1.10 and 1.24).
- The OT map given covariates is worse than the OT map within cells in every design. With covariates in the cost, one
  exact map matches rows across demographic cells. The flow has covariates in its pairing cost and its conditioning,
  and does not show the same loss.

### Summaries

RMSE of the summaries, in rows / cells / placebo (earnings in $1,000s):

| summary | no change | OT map within cells | flow |
| --- | ---: | ---: | ---: |
| share working | 0.005 / 0.005 / 0.004 | 0.011 / 0.022 / 0.013 | 0.005 / 0.005 / 0.005 |
| share at 40 hours | 0.004 / 0.004 / 0.003 | 0.010 / 0.017 / 0.009 | 0.007 / 0.008 / 0.009 |
| mean earnings | 1.25 / 1.57 / 1.12 | 0.60 / 1.32 / 0.67 | 0.44 / 0.47 / 0.43 |
| worker median earnings | 1.23 / 1.64 / 1.46 | 0.63 / 2.00 / 0.83 | 0.45 / 0.81 / 0.46 |
| share uninsured | 0.087 / 0.083 / 0.064 | 0.003 / 0.016 / 0.010 | 0.004 / 0.006 / 0.008 |
| share on Medicaid | 0.059 / 0.058 / 0.014 | 0.005 / 0.012 / 0.011 | 0.005 / 0.007 / 0.010 |

All five designs, with the OT map given covariates and the share at 50 to 52 weeks, are in
`results/acs_mixed/summary.md`.

- Insurance changed the most between 2013 and 2015, and both transports recover most of that change. The flow's
  Medicaid and uninsured errors are 0.004 to 0.010 in rows, states, cells and placebo.
- The share working and the share at 40 hours barely changed, and no change is the most accurate for both. The flow
  matches no change on the share working. Its error at 40 hours (0.007 to 0.009) is 1.4 to 3.4 times that of no
  change, a bias of under a percentage point on an atom that did not move. The OT maps' errors on the share working
  are 2 to 8 times those of no change.
- On earnings the flow has the smallest errors in every design. Its mean-earnings error is a third to a half of no
  change's.

### Effects of the 2014 expansion

Estimates on the actual states, bootstrap sd over 19 state resamples in parentheses. The last column is the flow's RMSE
in the placebo design, where the true effect is zero, as a guide to the flow's own error on each summary.

| summary | DiD | flow, ATT | flow, ATC | OT map within cells, ATT | OT map within cells, ATC | flow placebo RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| share on Medicaid | +0.071 (0.011) | +0.091 (0.009) | +0.095 (0.007) | +0.098 (0.009) | +0.092 (0.007) | 0.010 |
| share uninsured | −0.040 (0.014) | −0.062 (0.009) | −0.075 (0.008) | −0.068 (0.009) | −0.077 (0.008) | 0.008 |
| share working | −0.000 (0.002) | −0.002 (0.003) | −0.004 (0.004) | −0.009 (0.004) | +0.012 (0.005) | 0.005 |
| mean hours | +0.02 (0.12) | −0.35 (0.17) | −0.02 (0.26) | −0.38 (0.16) | −0.17 (0.23) | 0.27 |
| mean earnings ($k) | +0.31 (0.24) | −0.35 (0.33) | +0.32 (0.40) | +1.43 (0.27) | +0.27 (0.32) | 0.43 |
| share at 40 hours | +0.000 (0.004) | −0.012 (0.004) | +0.001 (0.004) | −0.013 (0.006) | +0.003 (0.003) | 0.009 |

- The flow puts the expansion's effect on Medicaid enrolment at about +9 percentage points for both the treated and the
  control states, and on the uninsured share at −6 (ATT) to −7.5 (ATC) points. DiD gives +7 and −4. The gap between
  the flow and DiD is two to four times the flow's placebo error on the same summary. The two estimators also make
  different assumptions. DiD assumes parallel trends in each share, and changes-in-changes assumes the control
  group's change in the joint distribution applies to the treated group.
- The flow finds no effect on the share working (−0.2 and −0.4 points), in line with DiD. The OT maps give effects of
  opposite sign for the ATT and the ATC (−0.9 and +1.2 points within cells, −2.6 and +1.8 given covariates), which
  suggests bias.
- The flow's ATT on mean hours (−0.35) and on the share at 40 hours (−1.2 points) are within 1.4 times its placebo
  error on the same summaries, and the ATC of each is near zero. The flow shows no effect on hours or earnings that its
  own error in the placebo could not produce.

### The pre-period design

In 2011 to 2013 the expansion and non-expansion states changed little (no-change joint TV 0.035), and every method does
worse than no change. The flow is closest (relative TV 1.25 joint, 1.06 within cells); the OT maps are at 2.0 to 2.6.
Applying one group's change to the other adds more error than there was change to recover. The two groups differ in
their 2011 to 2013 changes, so the assumption that one group's change applies to the other appears not to hold before
the expansion. The ATT and ATC above should be read with that caveat.

## Why this coding and decoder

Round 3 of the source repository (`gabeschulman-nyu/mixed-outcome-transport`, code at commit 33058d1, results in its
`results/acs_covariates`) compared codings and decoders of the same flow on workers only, with a 90-cell joint TV of
hours band × weeks bin × insurance. Mean joint TV:

| flow variant | rows | states | cells | placebo | pre |
| --- | ---: | ---: | ---: | ---: | ---: |
| no change | 0.091 | 0.091 | 0.102 | 0.071 | 0.028 |
| value plus uniform noise (jitter), rounded | 0.169 | 0.158 | 0.177 | 0.281 | 0.199 |
| slice of quantiles (interval), decoded by the slice | 0.057 | 0.059 | 0.083 | 0.049 | 0.036 |
| slice midpoint plus noise, classifier argmax | 0.057 | 0.060 | 0.059 | 0.058 | 0.056 |
| slice midpoint plus noise, classifier draw (kept) | 0.036 | 0.042 | 0.039 | 0.041 | 0.041 |

- Jitter is worse than no change in every design. Rounding cannot recover the atom at 40 hours once the flow has
  spread it.
- The interval coding puts insurance on one ordered axis. Its error on the share on Medicaid is 0.040 in rows and 0.081
  in cells, against 0.009 and 0.011 for the coding kept.
- The argmax of the classifier gives every row its most likely level, which under-produces levels that are seldom the
  most likely. Its joint TV is 0.015 to 0.021 above the draw.
- Adding occupation to the covariates (one-hot, coarse blocks, an outcome profile, or O*NET principal components)
  lowered the joint TV of the kept flow by at most 0.004 in any design. Occupation is missing for people who have not
  worked in the past five years, and the sample here drops it.
- In round 4 a flow with the two insurance coordinates scaled by 1/√2 (so insurance counts as much as one other
  outcome) changed joint TV and TV within cells by at most 0.001 in every design. The port keeps a weight of 1 per
  coordinate and drops that variant.

## Limits

- The decoder is trained on codes of real rows. Flow outputs that land between the training codes are decoded by
  extrapolation. A decoder trained on the flow's own outputs, or a check of how far the outputs fall from the coded
  real rows, would measure how much error comes from that mismatch.
- A follow-up in the source repository (`scripts/flow_checks.py` at commit 38c125c, held-out cells and placebo
  splits) tested a longer schedule and narrower noise for large atoms. Fitting for 12,000 steps raises joint TV by
  0.002 (cells) and 0.0045 (placebo), so the late best checkpoints of the 4,000-step fits reflect the cosine decay of
  the learning rate.
- The excess at 40 hours comes from the flow. Coding and decoding the true rows with no flow gives a share at 40 hours
  within 0.001 of the truth, and the flow places 1.1 to 1.4 points too much of its output in the 40-hour slice.
  Capping the noise sd of wide slices at 0.1 removes the excess. With 4,000 steps it raises joint TV by 0.002 to
  0.0045, and with 12,000 steps it matches the 4,000-step flow at three times the fit time. The method here keeps the
  uncapped noise and 4,000 steps.
- The pre-period result says the cross-group assumption fails before 2014 for every method. Covariates that explain
  the different 2011 to 2013 changes would be needed before the effects can be read without that caveat.

## Reproducing

```bash
TORCH_BUILD=gpu OT_DATA_DIR=<data> sbatch -p <gpu partitions> --gres=gpu:1 --array=0-69 --cpus-per-task=6 \
    --mem=48G --time=02:00:00 slurm/run.sbatch scripts/acs_mixed.py --out results/acs_mixed --task-id {task}
uv run python scripts/acs_mixed.py --aggregate --out results/acs_mixed
uv run python scripts/plot_mixed.py --out results/acs_mixed
```

Each of the 70 tasks (10 repetitions of each accuracy design, 20 of the effect design) took 6 to 30 minutes, mostly
the two exact OT maps on CPU. Each flow fit took a median of 2.7 minutes and each decoder under 2 minutes.
`results/acs_mixed` has `summary.md`, `summary.csv`, `effects.csv`, `runs.csv.gz` (every method, design and
repetition), `run_metadata.json` with the commit, and `relative_tv.png`.
