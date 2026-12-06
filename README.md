# Expanding optimal transport for multivariate distributional causal inference

L2MD course project (NYU Center for Data Science, Fall 2026). Gabriel Abreu, Luis Alejandro Rubiano, Gabe Schulman
and Yiru Wu.

Torous, Gunsilius and Rigollet (2024) extend changes-in-changes to multivariate outcomes: the counterfactual
distribution of the treated group is the image of its pre-period outcomes under the optimal transport map between the
control group's outcomes before and after the intervention. We study three extensions of their estimator:

- **Entropic OT.** The entropic map (Sinkhorn plus barycentric projection; Pooladian and Niles-Weed 2021) in place of
  the exact OT plan with nearest-neighbour extension, on the paper's simulations, where the counterfactual is known.
- **Card and Krueger (1994).** The paper's minimum-wage application, with DiD, changes-in-changes per coordinate, and
  exact and entropic OT.
- **Learned trend maps for mixed outcomes.** An OT conditional flow given covariates, on four discrete and continuous
  outcomes (hours, weeks worked, earnings, insurance type) of the 2014 Medicaid expansion in the American Community
  Survey. A fixed embedding puts the outcomes on one continuous scale and a classifier decodes them back.

## Setup

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/)
(`curl -LsSf https://astral.sh/uv/install.sh | sh`). uv installs Python 3.12 and the exact package versions in
`uv.lock`. Everything on the poster runs on a laptop CPU.

```bash
git clone https://github.com/gabeschulman-nyu/ot-causal-transport && cd ot-causal-transport
make setup        # uv sync --frozen --extra neural: the pinned environment, with CPU PyTorch
make test         # about 1.5 minutes
make figures      # redraw every poster figure from the committed results (about a minute)
make notebook     # the start-here notebook: Card and Krueger plus one simulation
```

Without `make`, run `uv sync --frozen --extra neural`, then prefix any command with `uv run --frozen`. The data
(Card and Krueger, ACS public-use files) download on first use and are checked against pinned SHA-256 hashes;
`make data` fetches all of them at once (about 1.6 GB). Set `OT_DATA_DIR` to keep them outside the repo.

## Poster figures

`make figures` runs the five Python scripts below. Each reads committed results, so no study needs to be rerun. The
two schematics need LaTeX or librsvg, and their PDFs are committed.

| Poster figure | Script | Output | Results it reads |
| --- | --- | --- | --- |
| DiD and CiC schematics | `scripts/make_baseline_figures.py` | `figures/did_poster.pdf`, `cic_poster.pdf` | none |
| Causal model diagram | `figures/causal_model_standalone.tex` (pdflatex) | `figures/causal_model.pdf` | none |
| Synthetic bivariate draw | `scripts/make_multivariate_response.py` | `figures/multivariate_response.pdf` | `results/bivariate_poster` |
| Card and Krueger effects | `scripts/card_krueger_violins.py` | `figures/Card_Krueger_results.pdf` | `results/card_krueger` |
| Simulation results | `scripts/summary_figure.py` | `results/summary_figure.png` (top row) | `results/torous_sims` |
| ACS method schematic | `docs/mixed_outcomes_method.svg` (`rsvg-convert -f pdf`) | `figures/acs_method.pdf` | none |
| ACS results | `scripts/acs_poster_figure.py` | `figures/acs_results.pdf` | `results/acs_mixed` |

To rerun a study itself, `docs/cluster.md` gives the command behind every folder in `results/`, and
`scripts/check_reproduction.py` compares a rerun with the committed rows. Each folder records the git commit and
package versions it was run with in `run_metadata*.json`.

## Where to start

- `docs/start_here.md`: the setting, the estimators and the code, on one page.
- `notebooks/start_here.ipynb`: the simulations and Card and Krueger, small, in a few minutes.
- `docs/results.md`: every study with its numbers.
- `docs/mixed_outcomes.md`: the ACS method for mixed outcomes and its results.
- `docs/card_krueger_experiments.md`: further Card and Krueger experiments (extended outcomes, ties, the PA
  coupling).

## Estimators

`src/ottransport/cic.py`, `sinkhorn.py` and `monge_gap.py`:

- DiD and changes-in-changes per coordinate (Athey and Imbens 2006): the baselines of Torous et al.;
- OT map: the exact OT plan between the control group's two periods, extended to treated units by nearest
  neighbour (Torous et al.);
- entropic map: Sinkhorn plus barycentric projection (Pooladian and Niles-Weed 2021), defined at every point;
- Sinkhorn map: the entropic map with the source-self correction (Pooladian, Cuturi and Niles-Weed 2022);
- Monge-gap map: a neural map fit with the Monge-gap penalty (Uscidda and Cuturi 2023).

`src/ottransport/flow.py` and `mixed.py`: the OT conditional flow, and its version for several discrete and
continuous outcomes (`docs/mixed_outcomes.md`). `src/ottransport/gp.py`: GP-smoothed OT and a paired GP
(`docs/results.md`).

## Layout

```
src/ottransport/   estimators (cic.py, sinkhorn.py, monge_gap.py, flow.py, mixed.py, gp.py) and data (data.py, acs.py)
scripts/           one script per study (torous_sims, card_krueger, acs_*, condot_*, gp_runs, entropic_study) and
                   the poster figures
figures/           poster figures and their LaTeX blocks (figures/README.md)
results/           one folder per study, each with run_metadata*.json
docs/              start_here.md, results.md, mixed_outcomes.md, condot.md, cluster.md
notebooks/         start_here.ipynb
slurm/             run.sbatch (any script, single job or array) and smoke.sbatch (reproducibility check)
tests/             pytest suite (make test); GitHub Actions runs it on every push
```

## Data policy

Open data only. ACS person records for 2011, 2013 and 2015 come from the Census Bureau's public-use files, and the
Card and Krueger file is public on David Card's website. No credentialed data enter the repo or its results.
