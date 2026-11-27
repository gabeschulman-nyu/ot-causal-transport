# Start here

A one-page orientation for the group. Notation and proofs are in the Overleaf project; status and decisions are on
the Notion hub.

## The question

Torous, Gunsilius and Rigollet (2024) extend changes-in-changes (Athey and Imbens 2006) to multivariate outcomes
with optimal transport. Their estimator solves an exact OT problem between the control group's outcomes before and
after the intervention, and maps each treated unit's pre-period outcome with the image of its nearest control
neighbour.

Our project replaces that estimator with a regularized one: the entropic OT map (Sinkhorn plus the barycentric
projection; Pooladian and Niles-Weed 2021), defined at every point, with a neural map as an extension. We compare
the two on the paper's own simulations, where the counterfactual is known, and on its application, the Card and
Krueger (1994) minimum-wage data.

## Setup

| | Before (t = 0) | After (t = 1) |
| --- | --- | --- |
| Control group C | Y_C,0 observed | Y_C,1 observed |
| Treated group T | Y_T,0 observed | Y_T,1 observed, treated; the counterfactual Y+_T,1 is not |

Outcomes are Y = h_t(U), with h_t shared by both groups and the law of U free to differ between groups. If h_0 and
h_1 are cyclically comonotone, the map k = h_1 o h_0^{-1} is the OT map (squared cost) from Law(Y_C,0) to
Law(Y_C,1), and the counterfactual law is k pushed forward from Law(Y_T,0) (Torous et al., Thm 2). The effect on
the treated is Law(Y_T,1) against Law(Y+_T,1); its mean is the average effect on the treated.

## Estimators

Each estimator learns k from the control group and applies it to the treated group's pre-period outcomes
(`src/ottransport/cic.py`).

| Estimator | The map k(y) | Role |
| --- | --- | --- |
| DiD | y + (mean change of the control group) | classical baseline |
| CiC per coordinate | Athey and Imbens' quantile map on each coordinate | the tensorized baseline of Torous et al. |
| OT map (Torous et al.) | exact OT plan between Y_C,0 and Y_C,1 (linear program), extended by nearest neighbour | the method we compare against |
| entropic map | T_eps(y) = sum_j y1_j softmax_j((g_j - 1/2 \|y - y1_j\|^2) / eps), from the Sinkhorn potential g on Y_C,1 | our regularized estimator |
| Monge-gap map | y + g_theta(y), a network fit with the Monge-gap penalty (Uscidda and Cuturi 2023) | neural extension |

How the entropic map differs from the estimator of Torous et al.:

- The exact plan matches each control point to one point (a permutation when the samples have equal size). Sinkhorn
  spreads each point's mass over nearby points, by an amount set by eps.
- The exact map is defined only at the control sample, so treated units borrow the image of their nearest control.
  The entropic map is a smooth function defined everywhere, so treated units are mapped directly.
- eps trades bias for variance. As eps falls the entropic map approaches the exact map; as eps grows it shrinks
  toward the mean of Y_C,1. With eps shrinking at the right rate in n, it converges to the OT map with known rates
  (Pooladian and Niles-Weed 2021), and Sinkhorn is faster than the linear program on large samples.
- Neither changes the identifying assumption. Both estimate the same map k.

## Data

- Simulations (`scripts/torous_sims.py`): the paper's bivariate linear design (Sec. 4.1, App. C.1) and its
  higher-dimensional design with k the gradient of a convex function (Sec. 4.2, App. C.2), d from 2 to 100. We add a
  shifted version in which the treated group sits where the control sample is sparse, so the extension matters.
  The counterfactual is known for every unit.
- Card and Krueger (`scripts/card_krueger.py`): 391 fast-food restaurants (76 in Pennsylvania, the control group;
  315 in New Jersey, which raised its minimum wage in April 1992), surveyed in February and November 1992. The
  outcome is (full-time, part-time) employees, as in Torous et al. (Sec. 4.3). The file also has wages, prices,
  hours and managers. Because the same stores are surveyed twice, each Pennsylvania store's true transition is
  observed, which lets us check the coupling that OT assumes.

## Scores

- Simulations: the eCDF error of Torous et al. (mean absolute difference between true and estimated counterfactual
  eCDFs on a 100 x 100 mesh over one coordinate pair), W2 to the true counterfactual over a split-half noise floor (1
  is as good as the sample allows), and the unit-level error (distance between each unit's predicted and true
  counterfactual, relative to the spread).
- Card and Krueger: effects on full- and part-time employment with subsampling intervals (blocks of 300, as in the
  paper), and a leave-one-out error within Pennsylvania.

## Code

```
src/ottransport/cic.py         Ctx (the data an estimator sees), DiD, CiC per coordinate, OT map, entropic map, W2
src/ottransport/monge_gap.py   the Monge-gap map
src/ottransport/flow.py        the OT conditional flow (docs/condot.md)
src/ottransport/mixed.py       the flow on several mixed discrete and continuous outcomes (docs/mixed_outcomes.md)
src/ottransport/gp.py          GP-smoothed OT
src/ottransport/data.py        pinned downloads: Card and Krueger, ACS person records
src/ottransport/acs.py         the ACS Medicaid-expansion design and samples
scripts/torous_sims.py         the paper's simulations, one Slurm array element per (design, d, run)
scripts/card_krueger.py        the paper's application, with subsampling intervals
scripts/condot_sims.py         conditional changes-in-changes simulations (also condot_rotated.py)
scripts/acs_*.py               the ACS application (design, cic, holdout, bounds, mixed)
scripts/demo_synthetic.py      a small synthetic check (make smoke)
notebooks/start_here.ipynb     the simulations and Card and Krueger, small, in a few minutes on a laptop
```

A new estimator is a function of a `Ctx` that returns one predicted Y(1) per treated unit:

```python
def my_estimator(c: Ctx):
    y0, y1, yt = c.y(c.Sc), c.y(c.St), c.y(c.Tc)   # control before, control after, treated before
    return c.out(yt + y1.mean(0) - y0.mean(0))     # DiD
```

## Running it

```bash
make setup     # uv sync with CPU PyTorch (the gpu extra has CUDA PyTorch; docs/cluster.md)
make test      # a couple of minutes
make smoke     # the synthetic demo, a few minutes
make notebook  # the start-here notebook
```

Nothing needs a cluster. The full simulation grid (180 runs) is an array job (`docs/cluster.md`).

## Open work

Each item is sized for one person and one pull request.

1. Entropic map: choose eps without the truth by cross-validation within the control group (fit on half of each
   period, score the mapped held-out Y_C,0 against the held-out Y_C,1); run the simulations at n = 300 to 30,000 to
   see where the entropic map gains on the exact map and how the best eps moves with n; add the debiased (Sinkhorn
   divergence) map; and compare subsampling with the bootstrap for intervals.
2. Card and Krueger: add wages, prices and hours as outcomes (standardized, as in the paper's supplement); study the
   estimators on the discrete employee counts, where Torous et al. only partially identify the counterfactual; and
   compare the OT coupling with each Pennsylvania store's observed transition and with a regression of wave 2 on
   wave 1.
3. Conditional map: `docs/condot.md` sets out conditional changes-in-changes, CondOT (Bunne et al. 2022) and OT
   conditional flow matching (`ottransport.flow`). `scripts/condot_sims.py` compares them on a simulation with six
   covariate cells (`results/condot_sims`, summary in `docs/results.md`). Next: the flow on Card and Krueger (chain,
   ownership and region); the ACS has it (item 4).
4. ACS application: the 2014 Medicaid expansion in the American Community Survey, the Census Bureau's annual survey
   of US households. `ottransport.data.load_acs` loads person records for 2013 and 2015 in every state (pinned
   files, about 1 GB in all; a few states load in seconds), and `ottransport.acs` defines the design: expansion
   status from the Census Bureau's coverage reports, citizens aged 26 to 64 with a high school diploma or less, and
   workers' weekly hours and log wage income as the outcome for the transport estimators. `scripts/acs_design.py`
   writes sample sizes and the difference-in-differences first stage (`results/acs_design`), and
   `scripts/acs_cic.py` runs conditional changes-in-changes on the worker outcomes in 48 covariate cells, with state
   resamples, a placebo on the control states and a 2011 to 2013 placebo period (`results/acs_cic`, summary in
   `docs/results.md`). `scripts/acs_holdout.py` scores each method on held-out rows and held-out states, and
   `scripts/acs_bounds.py` gives the Athey and Imbens bounds on the hours effects, which need no tie-breaking
   assumption (`results/acs_bounds`). `scripts/acs_mixed.py` takes everyone in the sample, working or not, and
   transports four outcomes at once (hours, earnings, weeks worked, insurance type) with the flow on coded outcomes
   in `ottransport.mixed` (`results/acs_mixed`, method and results in `docs/mixed_outcomes.md`).

## Rules

- Open data only. Credentialed data never enter the repo.
- One branch and one pull request per task. No force pushes; nothing goes to `main` without Gabe.
- Results record their git commit; results from a dirty tree are not reported.
- Earlier studies are kept in the read-only repository `gabeschulman-nyu/ot-causal-transport-archive`, under the git tags `archive/early-studies` and
  `archive/six-datasets`. The Tahoe-100M work
  moved to Gabe's repository `gabeschulman-nyu/tahoe-cic-flow`.
