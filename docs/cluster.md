# Running and reproducing on Cloudburst (or BigPurple)

Development happens on BigPurple. Cloudburst is the reproducibility target, since every teammate can reach it.
All jobs run on CPUs, and everything also runs on a laptop; the cluster only parallelizes the simulation grid.

## Setup on a login node

```bash
git clone https://github.com/gabeschulman-nyu/ot-causal-transport && cd ot-causal-transport
curl -LsSf https://astral.sh/uv/install.sh | sh      # if uv is not installed
uv sync --frozen --extra neural                      # pinned environment, with CPU PyTorch for the neural maps
make test                                            # about a minute
export OT_DATA_DIR=/path/to/shared/data              # optional: keep the data outside the repo
```

## Submitting jobs

One template, `slurm/run.sbatch`, runs any script in the repo. The token `{task}` in its arguments is replaced by
the array index. Partition and account go on the command line (or in `SBATCH_PARTITION` and `SBATCH_ACCOUNT`), so
the same file works on both clusters. Logs go to `slurm/`, and every run writes its git commit to
`run_metadata*.json`.

```bash
export SBATCH_PARTITION=<partition>
sbatch --array=0-179 slurm/run.sbatch scripts/torous_sims.py --out results/torous_sims --task-id {task}
```

Before results from a commit are reported, run the reproducibility check on Cloudburst. It runs the tests and the
smoke run (log in `slurm/ot-smoke-<job>.out`).

```bash
git pull && make cluster-check
```

GitHub Actions runs the same steps on every push (`.github/workflows/ci.yml`).

## Reproducing each result folder

Each folder in `results/` was produced by the commands below, at the commit recorded in its metadata. The
commands for earlier studies are in this file in `gabeschulman-nyu/ot-causal-transport-archive`, at the tags `archive/early-studies` and
`archive/six-datasets`. Array
jobs are followed by an aggregate step and a plot step, both of which run in under a minute on a login node.

| Folder | Study | Submit | Time per element |
| --- | --- | --- | --- |
| `torous_sims` | the simulations of Torous et al. with the entropic and Monge-gap maps | `sbatch --array=0-179 --cpus-per-task=4 --mem=16G --time=08:00:00 slurm/run.sbatch scripts/torous_sims.py --out results/torous_sims --task-id {task}` | 1 minute to 7 hours (median 28 minutes); the entropic fits at d >= 10 and the Monge-gap fit take most of it |
| `card_krueger` | Card and Krueger, Torous et al.'s Table 2 with the entropic and Monge-gap maps | `sbatch --cpus-per-task=4 --mem=16G --time=04:00:00 slurm/run.sbatch scripts/card_krueger.py --out results/card_krueger --reps 10000 --neural` | 3 hours 13 minutes |
| `acs_design` | ACS Medicaid expansion: sample sizes, difference-in-differences first stage, worker outcomes | `uv run python scripts/acs_design.py --out results/acs_design` (login node) | about 1 minute |
| `acs_transport` | ACS Medicaid expansion: changes-in-changes estimators on workers' hours, log wage and log income (8 specifications, 260 runs each) | `OT_DATA_DIR=<data> sbatch --array=0-207 --cpus-per-task=4 --mem=16G --time=03:00:00 slurm/run.sbatch scripts/acs_transport.py --out results/acs_transport --task-id {task}`, then `uv run python scripts/acs_transport.py --aggregate --out results/acs_transport` | 30 to 75 minutes per task (10 runs); 1 hour was too short on BigPurple CPU nodes |
| `gp_runs.csv.gz` | GP-smoothed OT and paired GP against exact and entropic OT (simulations, Card and Krueger) | `sbatch --array=0-12 --time=06:00:00 slurm/run.sbatch scripts/gp_runs.py --out results/gp_runs --task-id {task}`, then `uv run python scripts/gp_runs.py --aggregate --out results/gp_runs` and `uv run python scripts/plot_gp_results.py` | under 10 minutes per task |

Aggregate the simulations on a login node (under a minute):

```bash
uv run python scripts/torous_sims.py --out results/torous_sims --aggregate
```

Draw the summary figure from both folders (seconds):

```bash
uv run python scripts/summary_figure.py
```

## Entropic regularization and intervals

The larger scaling tasks use dense exact OT, whose peak memory grows quadratically. The Sinkhorn fits use a
kernel of up to 8 GiB and evaluate maps in row blocks. One task fits one design, sample size and seed, or
computes both interval procedures for one dataset. The commands below use separate arrays for scaling and
synthetic coverage. Resource requests are starting points.

```bash
sbatch --array=0-299%12 --cpus-per-task=4 --mem=64G --time=48:00:00 slurm/run.sbatch scripts/entropic_study.py --study scaling --task-id {task}
sbatch --array=0-199%12 --cpus-per-task=4 --mem=8G --time=08:00:00 slurm/run.sbatch scripts/entropic_study.py --study coverage --task-id {task}
sbatch --cpus-per-task=4 --mem=8G --time=08:00:00 slurm/run.sbatch scripts/entropic_study.py --study card_krueger --task-id 0
uv run python scripts/entropic_study.py --study scaling --aggregate
uv run python scripts/entropic_study.py --study coverage --aggregate
uv run python scripts/entropic_study.py --study card_krueger --aggregate
```

Each study writes gzip CSVs, a summary and Git metadata under `results/entropic_study/<study>`. The aggregate
checks that all tasks come from one clean commit and have the same resampling configuration. For pilot runs,
set `--out` to a separate location and use `--allow-partial` when aggregating an incomplete array. Set
`OT_SINKHORN_KERNEL_MIB` to reduce the maximum cached kernel size.
