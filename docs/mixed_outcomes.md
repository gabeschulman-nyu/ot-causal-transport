# Transporting several outcomes at once, some of them discrete

Code in `src/ottransport/mixed.py` and `scripts/acs_mixed.py`, results in `results/acs_mixed` (commit 8c0f514). The
method was developed in `gabeschulman-nyu/mixed-outcome-transport`, which calls the embedding a coding.

## Question

Changes-in-changes predicts the treated group's outcomes without treatment by learning how the control group's outcome
distribution changed between two years and applying that change to the treated group's first-year rows. Optimal
transport (OT) and flow matching give that change for several outcomes jointly and given covariates.

Many survey outcomes are discrete or pile up on a few values. In the ACS, 35% of the sample reports a usual week of
40 hours, a third did not work, and insurance type has three unordered levels. A continuous map applied to these
values spreads the rows at 0 and 40 hours over a range, orders the insurance types, and returns values between levels.
The outcomes are also linked, since a person who did not work has zero weeks and zero earnings. The method below
embeds the four outcomes in one continuous vector, transports the embedded outcomes with an OT conditional flow given
each person's covariates, and decodes the result to valid outcomes.

## Data

The application is the 2014 Medicaid expansion, with ACS public-use person records for 2013 and 2015 (2011 and 2013
for the pre-period design). The sample is citizens aged 26 to 64 with a high school diploma, a GED, or less, in states
that expanded Medicaid by 1 January 2014 (treated) or had not expanded by the end of 2015 (control). It includes
everyone, working or not, with about 241,000 treated and 216,000 control rows in 2013. Outcomes refer to the last 12
months.

| outcome | kind | values | treated states, 2015 |
| --- | --- | --- | --- |
| usual weekly hours | ordered, large shares at 0 and 40 | 0 (did not work), 1 to 99 | 68% worked; 35% at 40 hours |
| earnings | amount, 0 for non-workers | wages plus self-employment income; 0 for non-workers | worker median $30k |
| weeks worked | ordered | 0 (did not work), then 6 bins | 54% at 50 to 52 weeks |
| health insurance | categorical | uninsured, Medicaid, other coverage | 12% uninsured, 30% Medicaid |

## Method

![embedding, flow and decoder](mixed_outcomes_method.svg)

1. **Embedding.** Each level of hours and weeks, and each distinct amount of earnings, is assigned a slice of
   standard normal quantiles as wide as its weighted share (about the bottom third of the scale for not working, and
   about 35% for 40 hours). A level is embedded at the midpoint of its slice plus Gaussian noise with the sd of a
   uniform draw over the slice. Each insurance type is one of three equally spaced points in two coordinates, plus
   N(0, 0.3²) noise per coordinate. The five coordinates are standardized. The embedding has no learned parameters,
   and its noise is redrawn at every training step.
2. **Flow.** An OT conditional flow matching model learns a velocity field v(z, s; x) that moves the embedded
   first-year outcomes z to the embedded second-year outcomes. The covariates x (age, sex, detailed education,
   Hispanic origin, race, citizenship type, and group) enter through FiLM layers. Each minibatch pairs rows across
   years by exact OT on |z − z′|² + |x − x′|², within the 12 sex × age band × education cells of each group. The loss
   is the squared error between v and z₁ − z₀ along the straight path. One fit takes a median of 2.7 minutes on one GPU.
3. **Decoding.** A classifier, fit by cross-entropy on real second-year rows embedded with fresh noise, gives
   p(level | z, x) for hours, weeks, and insurance, and each transported row draws its levels from it. Zero hours sets
   weeks and earnings to zero, and a worker draws weeks from the worked bins. Earnings take the amount whose slice
   contains the transported value.

The counterfactual for a treated person is their embedded first-year outcomes, moved by the control group's flow
given their covariates and then decoded. In the source repository's comparison on workers, jittered values, quantile
intervals, and argmax decoding each gave a higher joint TV than this embedding and decoder in the rows, states, cells,
and placebo designs.

The comparators are exact OT maps on the embedded outcomes (Torous, Gunsilius, and Rigollet 2024), which send each
first-year row to an observed second-year row and need no decoder. One map is fit within each of 48 sex × age band ×
education × race and ethnicity cells, and one on outcomes and covariates jointly within the 12 coarser cells. No
change, the target's first-year rows as they are, gives the size of the change to recover.

## Scoring

Because a counterfactual is never observed, each method is scored in designs where the target's second year is held
out and serves as the truth.

| design | held out | tests |
| --- | --- | --- |
| rows | 20% of the rows of each group and year | fitting the change |
| states | 20% of each group's states | states not seen in fitting |
| cells | 3 of the 12 sex × age × education cells | people not seen in fitting |
| placebo | none; control states split at random into two halves | ATT and ATC whose truth is zero |
| pre-period | none; both groups, 2011 to 2013, states resampled | ATT and ATC before the expansion |

Each design is repeated 10 times. In rows, states, and cells, each group's change is learned on its training rows and
applied to its own held-out first-year rows. In the placebo and pre-period designs, the change is learned on one group
and applied to the other, as for a real effect. The target's first-year rows are reweighted to its second-year shares
of the 48 cells.

The main score is the total variation (TV) distance between the predicted and true joint distributions over 504 cells
(6 hours bands × 7 weeks bins × 3 insurance types × 4 earnings bands). Relative TV is (TV − floor) / (no-change TV −
floor), where the floor is the TV of a same-size draw of the true rows. A relative TV of 0 recovers all of the change,
and 1 is no better than no change. The same score computed within each of the 12 cells, averaged with the target's
weights, is worse for a method that matches the population by mixing up who moves where.

For the effect of the expansion, the ATT is the treated 2015 rows minus the treated 2013 rows moved by the control
group's change, and the ATC is the control 2013 rows moved by the treated group's change minus the control 2015 rows.
Estimates use the states as they are, with an sd from 19 resamples of states within each group. The reference is the
difference in differences (DiD) of each summary, with first-year rows reweighted to second-year cell shares.

## Results

![relative TV by design](../results/acs_mixed/relative_tv.png)

Relative TV by design for the joint distribution and within the 12 demographic cells, mean over 10 repetitions. The
dashed line is no change.

Mean joint TV, relative TV in parentheses:

| method | rows | states | cells | placebo | pre-period |
| --- | ---: | ---: | ---: | ---: | ---: |
| sampling floor | 0.017 | 0.018 | 0.014 | 0.011 | 0.008 |
| no change | 0.095 (1.00) | 0.095 (1.00) | 0.092 (1.00) | 0.069 (1.00) | 0.035 (1.00) |
| OT map within cells | 0.044 (0.34) | 0.052 (0.43) | 0.062 (0.62) | 0.046 (0.61) | 0.063 (2.03) |
| OT map given covariates | 0.051 (0.44) | 0.059 (0.53) | 0.082 (0.88) | 0.055 (0.76) | 0.080 (2.64) |
| flow | 0.041 (0.31) | 0.049 (0.40) | 0.042 (0.36) | 0.038 (0.47) | 0.042 (1.25) |

**Accuracy.** The flow has the lowest joint TV in every design. The largest gain is on held-out cells, demographic
groups left out of fitting entirely. There the flow's joint TV is 0.042, against 0.062 for the OT map within cells and
0.092 for no change (sampling floor 0.014), and its TV within the 12 cells is 0.057, against 0.086 and 0.103 (floor
0.023). An OT map can send a row only to an observed row of a cell it has seen, while the flow conditions on
covariates. In rows and states the flow leads the OT map within cells by 0.003 joint TV.

**Summaries.** Insurance changed the most between 2013 and 2015. The flow's errors in the uninsured and Medicaid
shares are 0.004 to 0.010 in rows, states, and cells, and its error in mean earnings is a third to a half of
no change's. The share at 40 hours barely changed, and the flow's error there (0.007 to 0.009) is 1.4 to 3.4 times
that of no change. Every summary is in `results/acs_mixed/summary.md`.

**Placebo check.** Where the true effect is zero, the flow's error in the Medicaid and uninsured shares is about one
percentage point (RMSE 0.010 and 0.008), which gives a scale for the effect estimates below.

**Effects.** Estimates on the actual states, with the bootstrap sd in parentheses, and the flow's RMSE in the placebo
design (true effect zero):

| summary | DiD | flow, ATT | flow, ATC | OT map within cells, ATT | OT map within cells, ATC | flow placebo RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| share on Medicaid | +0.071 (0.011) | +0.091 (0.009) | +0.095 (0.007) | +0.098 (0.009) | +0.092 (0.007) | 0.010 |
| share uninsured | −0.040 (0.014) | −0.062 (0.009) | −0.075 (0.008) | −0.068 (0.009) | −0.077 (0.008) | 0.008 |
| share working | −0.000 (0.002) | −0.002 (0.003) | −0.004 (0.004) | −0.009 (0.004) | +0.012 (0.005) | 0.005 |
| mean hours | +0.02 (0.12) | −0.35 (0.17) | −0.02 (0.26) | −0.38 (0.16) | −0.17 (0.23) | 0.27 |
| mean earnings ($k) | +0.31 (0.24) | −0.35 (0.33) | +0.32 (0.40) | +1.43 (0.27) | +0.27 (0.32) | 0.43 |
| share at 40 hours | +0.000 (0.004) | −0.012 (0.004) | +0.001 (0.004) | −0.013 (0.006) | +0.003 (0.003) | 0.009 |

The flow estimates that the expansion raised Medicaid enrolment by 9.1 (ATT) and 9.5 (ATC) percentage points and
lowered the uninsured share by 6.2 and 7.5 points, against 7.1 and 4.0 for DiD. The gap is two to four times the
flow's placebo error. The two estimators also make different assumptions. DiD assumes parallel trends in each share,
and changes-in-changes assumes that the control group's change in the joint distribution applies to the treated group.
The flow finds no effect on the share working (−0.2 and −0.4 points), as DiD does, while the OT map within cells gives
effects of opposite sign for the ATT and the ATC (−0.9 and +1.2 points). The flow's estimates for hours and earnings
are within 1.4 times its placebo error.

**Pre-period.** Between 2011 and 2013 the two groups changed little, and every method is worse than no change, with
joint TV of 0.042 for the flow and 0.063 and 0.080 for the OT maps, against 0.035 for no change. Because the groups'
changes differed before the expansion, the assumption that one group's change applies to the other appears to be
violated in that period. The effect estimates above should be read with that caveat.

## Limits

- The decoder is trained on embedded real rows and applied to flow outputs, which can fall between them. A decoder
  trained on flow outputs would measure the error from that mismatch.
- The flow places 1.1 to 1.4 points too much of its output in the 40-hour slice. The decoder is not the source,
  since embedding and decoding the true rows with no flow gives the share at 40 hours to within 0.001. Capping the
  embedding noise of common levels at an sd of 0.1 removes the excess, but matches the current joint TV only with
  three times as many training steps (`scripts/flow_checks.py` in `gabeschulman-nyu/mixed-outcome-transport`).

## Reproducing

```bash
TORCH_BUILD=gpu OT_DATA_DIR=<data> sbatch -p <gpu partitions> --gres=gpu:1 --array=0-69 --cpus-per-task=6 \
    --mem=48G --time=02:00:00 slurm/run.sbatch scripts/acs_mixed.py --out results/acs_mixed --task-id {task}
uv run python scripts/acs_mixed.py --aggregate --out results/acs_mixed
uv run python scripts/plot_mixed.py --out results/acs_mixed
```

The 70 tasks (10 repetitions of each accuracy design and 20 of the effect design) took 6 to 30 minutes each, mostly
for the two exact OT maps on CPU.
