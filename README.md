# Regularized changes-in-changes with optimal transport

L2MD course project (NYU, Fall 2026). Torous, Gunsilius and Rigollet (2024) estimate the counterfactual distribution
of a treated group's multivariate outcomes with an exact optimal transport map between the control group's outcomes
before and after the intervention. We replace their estimator with the entropic OT map (Sinkhorn plus barycentric
projection), with a neural map as an extension, and compare them on the paper's simulations, where the
counterfactual is known, and on its application, the Card and Krueger (1994) minimum-wage data.

New here? Read `docs/start_here.md`, then run `notebooks/start_here.ipynb`. Notation and proofs are in the Overleaf
project (https://www.overleaf.com/project/6af082dabead47cba76f576e); status and decisions are on the project hub in
Notion.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). Python and all package versions are pinned by `.python-version` and
`uv.lock`. Everything runs on a laptop CPU.

```bash
make setup        # uv sync --frozen with CPU PyTorch
make test         # a couple of minutes
make smoke        # the estimators on synthetic groups, a few minutes
make notebook     # the start-here notebook: Card and Krueger plus one simulation
```

## Estimators

`src/ottransport/cic.py` and `monge_gap.py`:

- DiD and changes-in-changes per coordinate (Athey and Imbens 2006): the baselines of Torous et al.;
- OT map: the exact OT plan between the control group's two periods, extended to treated units by nearest
  neighbour (Torous et al.);
- entropic map: Sinkhorn plus barycentric projection (Pooladian and Niles-Weed 2021), defined at every point;
- Monge-gap map: a neural map fit with the Monge-gap penalty (Uscidda and Cuturi 2023).

## Results

`docs/results.md`. Earlier code and results are in the read-only repository `gabeschulman-nyu/ot-causal-transport-archive`, under the git tags
`archive/early-studies` (ACTG 175 benchmark,
matching costs, couplings) and `archive/six-datasets` (changes-in-changes across groups on ACTG 175, Project STAR,
Kang, Many Labs 1, Parse and Tahoe-100M). The Tahoe-100M work continues in `gabeschulman-nyu/tahoe-cic-flow`.

## Layout

```
src/ottransport/   cic.py (estimators, W2), monge_gap.py (neural map), data.py (Card and Krueger, ACS)
scripts/           torous_sims.py, card_krueger.py, demo_synthetic.py
notebooks/         start_here.ipynb
slurm/             run.sbatch (any script, single job or array) and smoke.sbatch (reproducibility check)
results/           one folder per study, each with run_metadata*.json recording the git commit
docs/              start_here.md, results.md, cluster.md
```

## Data policy

Open data only. ACS person records come from the Census Bureau's public-use files, pinned by SHA-256 for 2013 and
2015. The Card and Krueger file is public on David Card's website with no formal license; Gabe approved
its use on 2026-11-14. It is downloaded on first use and checked by SHA-256. Credentialed data, such as MIMIC through
PhysioNet, never enter the repo, its results, or the hub. Set `OT_DATA_DIR` to keep the data outside the repo.

## Gaussian processes

`src/ottransport/gp.py` adds two methods: **GP-smoothed OT** smooths exact-OT
residual displacements; **paired GP** directly predicts wave-2 outcomes from
wave-1 outcomes using matched Pennsylvania restaurants (supervised regression).

Regenerate both figures from `results/gp_runs.csv.gz`, without rerunning experiments:

```bash
uv run --frozen python scripts/plot_gp_results.py
```

New experiments use `scripts/gp_trial.py`; examples and method details are in
[`notebooks/start_here.ipynb`](notebooks/start_here.ipynb). The archive preserves
original run provenance, including source hashes from before cleanup.

GP smoothing improves bivariate prediction but does not consistently outperform OT
on fixed nonlinear maps. Paired GP reduces PA prediction error; this does not
establish causal validity in NJ. Employment effects are point estimates.

![Synthetic GP comparison](results/gp_comparison.png)

Median normalized unit error and interquartile bands across complete, finite paired seeds; smoke runs excluded.

![Card–Krueger GP comparison](results/gp_card_krueger.png)

Employment-effect point estimates and PA leave-one-out prediction error, including supervised paired GP.
