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
`uv.lock`. Everything runs on a laptop CPU. The `gpu` extra installs CUDA PyTorch for cluster jobs
(`docs/cluster.md`).

```bash
make setup        # uv sync --frozen with CPU PyTorch
make test         # about 1.5 minutes
make smoke        # the estimators on synthetic groups, about 3 minutes
make notebook     # the start-here notebook: Card and Krueger plus one simulation
make data         # optional: every data file at once (about 1.6 GB); scripts otherwise download on first use
```

Each results folder records the commit it was run from, and `docs/cluster.md` gives the command behind it and how to
check a rerun against the committed rows (`scripts/check_reproduction.py`). Its last section gives the steps on the
course cluster, NYU Cloudburst.

## Estimators

`src/ottransport/cic.py`, `sinkhorn.py` and `monge_gap.py`:

- DiD and changes-in-changes per coordinate (Athey and Imbens 2006): the baselines of Torous et al.;
- OT map: the exact OT plan between the control group's two periods, extended to treated units by nearest
  neighbour (Torous et al.);
- entropic map: Sinkhorn plus barycentric projection (Pooladian and Niles-Weed 2021), defined at every point;
- Sinkhorn map: the entropic map with the source-self correction (Pooladian, Cuturi and Niles-Weed 2022);
- Monge-gap map: a neural map fit with the Monge-gap penalty (Uscidda and Cuturi 2023).

`src/ottransport/mixed.py`: changes-in-changes for several outcomes at once, some of them discrete. A fixed
embedding puts ordered levels, amounts and unordered categories on one continuous scale, an OT conditional flow given
each row's covariates moves the embedded outcomes, and a classifier decodes them back to valid outcomes. Applied to
four outcomes of the ACS Medicaid-expansion sample; method and results in `docs/mixed_outcomes.md`.

`src/ottransport/gp.py`: GP-smoothed OT and a paired GP (see Gaussian processes below).

## Results

`docs/results.md` summarizes every study. The entropic regularization study (`scripts/entropic_study.py`: ε chosen
on held-out control periods, the Sinkhorn map, subsampling against bootstrap intervals) has no results yet.

Earlier code and results are in the read-only repository `gabeschulman-nyu/ot-causal-transport-archive`, under the
git tags `archive/early-studies` (ACTG 175 benchmark, matching costs, couplings) and `archive/six-datasets`
(changes-in-changes across groups on ACTG 175, Project STAR, Kang, Many Labs 1, Parse and Tahoe-100M). The
Tahoe-100M work continues in `gabeschulman-nyu/tahoe-cic-flow`.

## Gaussian processes

`src/ottransport/gp.py` adds two methods. GP-smoothed OT regresses the exact OT displacements of the controls on
their period-0 outcomes with a GP and applies the fitted displacement to the target. Paired GP predicts each
Pennsylvania store's wave-2 outcomes from its wave-1 outcomes (a supervised regression on the panel, which the OT
methods do not use). `scripts/gp_runs.py` reruns the comparison behind `results/gp_runs.csv.gz` from one commit, and
`scripts/plot_gp_results.py` draws the two figures from it; results are in `docs/results.md`.

![Synthetic GP comparison](results/gp_comparison.png)

![Card and Krueger GP comparison](results/gp_card_krueger.png)

## Layout

```
src/ottransport/   cic.py (estimators, W2), sinkhorn.py (entropic and Sinkhorn maps at scale), monge_gap.py (neural
                   map), flow.py (OT conditional flow), mixed.py (mixed outcomes), gp.py (GP-smoothed OT), data.py
                   and acs.py (Card and Krueger, ACS)
scripts/           torous_sims.py, card_krueger.py, condot_*.py, acs_*.py, gp_runs.py, entropic_study.py,
                   demo_synthetic.py
notebooks/         start_here.ipynb
slurm/             run.sbatch (any script, single job or array) and smoke.sbatch (reproducibility check)
results/           one folder per study, each with run_metadata*.json recording the git commit
docs/              start_here.md, results.md, condot.md, mixed_outcomes.md, cluster.md
```

## Data policy

Open data only. ACS person records for 2011, 2013 and 2015 come from the Census Bureau's public-use files, and the
Card and Krueger file is public on David Card's website. Scripts download them on first use, or `make data`
downloads all of them (about 1.6 GB); every file is checked against a pinned SHA-256. Set `OT_DATA_DIR` to keep the
data outside the repo. Credentialed data, such as MIMIC through PhysioNet, never enter the repo or its results.
