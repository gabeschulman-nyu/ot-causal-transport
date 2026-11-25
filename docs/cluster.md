# Running and reproducing on Cloudburst (or BigPurple)

Development happens on BigPurple. Cloudburst is the reproducibility target, since every teammate can reach it.
Everything runs on CPUs, and on a laptop; the cluster parallelizes the simulation grids. The ACS run uses GPUs
for the entropic map (Sinkhorn on 3,000 points takes about 5 s on a V100 and about 60 s on 16 CPUs).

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

For a GPU job, set `TORCH_BUILD=gpu` and request a GPU. The job then runs with the `gpu` extra (CUDA 12.6 PyTorch,
which covers V100, A100 and L40S) in its own environment, `.venv-gpu`, so CPU and GPU jobs can share a checkout.
Build that environment once before an array starts, since array tasks that build it at the same time collide:
`UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --frozen --extra gpu --extra singlecell` (in a job on BigPurple).

```bash
TORCH_BUILD=gpu sbatch -p <gpu partitions> --gres=gpu:1 --array=0-219 slurm/run.sbatch scripts/acs_cic.py \
    --part entropic --out results/acs_cic --task-id {task}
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
| `condot_sims` | Conditional changes-in-changes on a simulation with six covariate cells: OT maps and the OT conditional flow, with and without x, OT or random pairs, and one joint model in (x, group) (2 designs x 2 sizes x 10 seeds) | `sbatch --array=0-39 --cpus-per-task=8 --mem=32G --time=2-00:00:00 slurm/run.sbatch scripts/condot_sims.py --out results/condot_sims --task-id {task}`, then `uv run python scripts/condot_sims.py --aggregate --out results/condot_sims` | 5 to 6 hours per n = 1500 task on a fast node; several n = 6000 tasks passed 8 hours on slow CPU nodes and were rerun on `cpu_medium` |
| `condot_rotated` | Conditional changes-in-changes on Gaussian cells where the map turns the control covariance axes, so random pairing converges to the wrong map; same methods as `condot_sims` plus the population limit of random pairing (2 sizes x 10 seeds) | `sbatch --array=0-19 --cpus-per-task=8 --mem=32G --time=2-00:00:00 slurm/run.sbatch scripts/condot_rotated.py --out results/condot_rotated --task-id {task}`, then `uv run python scripts/condot_rotated.py --aggregate --out results/condot_rotated` | 1 to 4.5 hours per task on `cpu_medium` |
| `acs_cic` | ACS Medicaid expansion: conditional changes-in-changes on workers' (hours, log wage) in 48 sex x age x education x race and ethnicity cells, ATT and ATC; DiD given x, OT map without x, OT and entropic maps within cells, one OT conditional flow in (cell, group), each on every row; 2013 to 2015 (10 full-sample runs, 100 state resamples, 50 placebo splits) and a 2011 to 2013 placebo (10 full-sample runs, 50 state resamples). Three arrays on the same samples: `--part base` (DiD, both exact OT maps), `--part flow` and `--part entropic`; `--aggregate` keeps earlier rows of the parts not rerun | `TORCH_BUILD=gpu OT_DATA_DIR=<data> sbatch -p <gpu partitions> --gres=gpu:1 --array=0-219 --cpus-per-task=6 --mem=32G --time=03:00:00 slurm/run.sbatch scripts/acs_cic.py --part <base, flow or entropic> --out results/acs_cic --task-id {task}`, then `uv run python scripts/acs_cic.py --aggregate --out results/acs_cic` | base about 4 min, flow about 2 to 6 min and entropic about 5 min per task on one GPU (V100, A100 or L40S) |
| `acs_holdout` | ACS held-out evaluation: each group's map (control or treated, 2013 to 2015) learned on the rows not held out and scored on held-out second-year rows; 10 splits holding out 20% of rows and 10 holding out 20% of each group's states; the methods of `acs_cic`. Three arrays, `--part base`, `--part flow` and `--part entropic`, as in `acs_cic` | `TORCH_BUILD=gpu OT_DATA_DIR=<data> sbatch -p <gpu partitions> --gres=gpu:1 --array=0-19 --cpus-per-task=6 --mem=32G --time=03:00:00 slurm/run.sbatch scripts/acs_holdout.py --part <base, flow or entropic> --out results/acs_holdout --task-id {task}`, then `uv run python scripts/acs_holdout.py --aggregate --out results/acs_holdout` | base about 4 min, flow about 2 to 3 min and entropic about 5 min per task on one GPU |
| `acs_flow_x` | ACS: the OT conditional flow given each worker's own covariates (age, sex, detailed education, Hispanic and Mexican origin, race, citizenship type, group; `flow.fit_flow_x`), on the samples of `acs_cic` (tasks 0 to 219) and `acs_holdout` (tasks 220 to 239) | `TORCH_BUILD=gpu OT_DATA_DIR=<data> sbatch -p <gpu partitions> --gres=gpu:1 --array=0-239 --cpus-per-task=6 --mem=32G --time=02:00:00 slurm/run.sbatch scripts/acs_flow_x.py --out results/acs_flow_x --task-id {task}`, then `uv run python scripts/acs_flow_x.py --aggregate --out results/acs_flow_x` | about 5 min per task (fit 2 to 6 min) on one GPU (V100, A100 or L40S) |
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
