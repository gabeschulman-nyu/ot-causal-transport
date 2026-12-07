# Running and reproducing on a cluster

Everything runs on a laptop CPU. A Slurm cluster parallelizes the simulation grids and the ACS resamples, and a GPU
speeds up the entropic map and the flows (Sinkhorn on 3,000 points takes about 5 s on a V100 and about 60 s on 16
CPUs). Nothing in the code depends on a particular cluster: partitions, accounts and resources go on the `sbatch`
command line.

## Setup on a login node

```bash
git clone https://github.com/gabeschulman-nyu/ot-causal-transport && cd ot-causal-transport
curl -LsSf https://astral.sh/uv/install.sh | sh      # if uv is not installed (puts it in ~/.local/bin)
export UV_CACHE_DIR=$SCRATCH/.uv_cache                # if home has a small file quota (PyTorch is ~20k files)
make setup                                           # pinned environment, CPU PyTorch
export OT_DATA_DIR=$SCRATCH/ot_data                  # optional: keep the data outside the repo
make data                                            # all data files, checksummed (about 1.6 GB)
make test                                            # about 1.5 minutes
```

`make data` matters on clusters whose compute nodes have no internet access; elsewhere each script downloads what
it needs on first use. Set `OT_DATA_DIR` in the shell that submits jobs, since `sbatch` passes the environment on.

## Submitting jobs

One template, `slurm/run.sbatch`, runs any script in the repo. The token `{task}` in its arguments is replaced by
the array index. Partition and account go on the command line or in `SBATCH_PARTITION` and `SBATCH_ACCOUNT`. Submit
from the repo root: logs go to `slurm/`, and every run writes its git commit to `run_metadata*.json`.

```bash
export SBATCH_PARTITION=<partition> SBATCH_ACCOUNT=<account>
sbatch --array=0-179 slurm/run.sbatch scripts/torous_sims.py --out results/torous_sims --task-id {task}
```

For a GPU job, set `TORCH_BUILD=gpu` and request a GPU. The job then runs with the `gpu` extra (CUDA 12.6 PyTorch,
which covers V100, A100, L40S and H100) in its own environment, `.venv-gpu`, so CPU and GPU jobs can share a
checkout. Build that environment once before an array starts, since array tasks that build it at the same time
collide: `UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --frozen --extra gpu`.

```bash
TORCH_BUILD=gpu sbatch -p <gpu partition> --gres=gpu:1 --array=0-219 slurm/run.sbatch scripts/acs_cic.py \
    --part entropic --out results/acs_cic --task-id {task}
```

## Checking a commit

`make cluster-check` submits the tests and the smoke run as one job (`slurm/smoke.sbatch`, log in
`slurm/ot-smoke-<job>.out`). GitHub Actions runs the same steps on every push (`.github/workflows/ci.yml`).

To check a result, rerun one task into a scratch folder and compare its rows with the committed table.
`scripts/check_reproduction.py` matches rows on their labels and compares every number except run times:

```bash
sbatch slurm/run.sbatch scripts/torous_sims.py --task-id 0 --out $SCRATCH/check
uv run python scripts/check_reproduction.py $SCRATCH/check/rows_000.csv results/torous_sims/results.csv.gz
```

Reruns match the committed rows to rounding, on CPU or GPU, except exact OT maps on tied outcomes (within the
ACS cells, and Card and Krueger's employee counts), which can pick a different optimal plan on another machine. The
largest such change is the Pennsylvania leave-one-out error of the exact OT map in `results/card_krueger`: 14.44 on
a rerun against 14.32 committed. `docs/card_krueger_experiments.md` measures how far tied plans move the estimates.

## Reproducing each result folder

Each folder in `results/` was produced by the commands below, at the commit recorded in its metadata. Array jobs are
followed by an aggregate step and a plot step, both of which run in under a minute. Times are per array task.

**`torous_sims`**: the simulations of Torous et al. with the entropic and Monge-gap maps; 1 minute to 7 hours per
task (median 28 minutes), mostly the entropic fits at d >= 10 and the Monge-gap fit.

```bash
sbatch --array=0-179 --cpus-per-task=4 --mem=16G --time=08:00:00 slurm/run.sbatch scripts/torous_sims.py \
    --out results/torous_sims --task-id {task}
uv run python scripts/torous_sims.py --aggregate --out results/torous_sims
```

**`card_krueger`**: Card and Krueger, Torous et al.'s Table 2 with the entropic and Monge-gap maps; about 3 hours.

```bash
sbatch --cpus-per-task=4 --mem=16G --time=04:00:00 slurm/run.sbatch scripts/card_krueger.py \
    --out results/card_krueger --reps 10000 --neural
uv run python scripts/summary_figure.py      # results/summary_figure.png, from torous_sims and card_krueger
```

**`card_krueger_extended`, `card_krueger_ties`, `card_krueger_discrete_bounds`, `card_krueger_pa`**: the experiments
in `docs/card_krueger_experiments.md`; about a minute each on a laptop.

```bash
uv run --frozen --extra neural python scripts/card_krueger.py --extended-outcomes --reps 50 --neural
uv run --frozen python scripts/card_krueger.py --check-ties 50
uv run --frozen python scripts/card_krueger.py --discrete-bounds
uv run --frozen python scripts/card_krueger.py --compare-pa
```

**`gp_runs.csv.gz`**: GP-smoothed OT and paired GP against exact and entropic OT (simulations, Card and Krueger);
under 10 minutes per task. Reads `results/card_krueger`.

```bash
sbatch --array=0-12 --time=06:00:00 slurm/run.sbatch scripts/gp_runs.py --out results/gp_runs --task-id {task}
uv run python scripts/gp_runs.py --aggregate --out results/gp_runs
uv run python scripts/plot_gp_results.py
```

**`condot_sims`**: conditional changes-in-changes on a simulation with six covariate cells: OT maps and the OT
conditional flow, with and without x, OT or random pairs, and one joint model in (x, group) (2 designs x 2 sizes x
10 seeds); 5 to 6 hours per n = 1,500 task, longer at n = 6,000 on slow nodes.

```bash
sbatch --array=0-39 --cpus-per-task=8 --mem=32G --time=2-00:00:00 slurm/run.sbatch scripts/condot_sims.py \
    --out results/condot_sims --task-id {task}
uv run python scripts/condot_sims.py --aggregate --out results/condot_sims
```

**`condot_rotated`**: Gaussian cells where the map turns the control covariance axes, so random pairing converges
to the wrong map; the methods of `condot_sims` plus the population limit of random pairing (2 sizes x 10 seeds); 1
to 4.5 hours per task.

```bash
sbatch --array=0-19 --cpus-per-task=8 --mem=32G --time=2-00:00:00 slurm/run.sbatch scripts/condot_rotated.py \
    --out results/condot_rotated --task-id {task}
uv run python scripts/condot_rotated.py --aggregate --out results/condot_rotated
```

**`acs_design`**: ACS Medicaid expansion: sample sizes, the difference-in-differences first stage and the worker
outcomes; about a minute.

```bash
sbatch --mem=32G slurm/run.sbatch scripts/acs_design.py --out results/acs_design
```

**`acs_cic`**: conditional changes-in-changes on workers' (hours, log wage) in 48 sex x age x education x race and
ethnicity cells, ATT and ATC; DiD given x, the OT map without x, and the OT and entropic maps within cells; 2013 to
2015 (10 full-sample runs, 100 state resamples, 50 placebo splits) and a 2011 to 2013 placebo (10 full-sample runs,
50 state resamples). Two arrays on the same samples, `--part base` (DiD and both exact OT maps) and
`--part entropic`; `--aggregate` keeps earlier rows of a part not rerun. About 4 to 5 minutes per task on one GPU.

```bash
for part in base entropic; do
  TORCH_BUILD=gpu sbatch -p <gpu partition> --gres=gpu:1 --array=0-219 --cpus-per-task=6 --mem=32G \
      --time=03:00:00 slurm/run.sbatch scripts/acs_cic.py --part $part --out results/acs_cic --task-id {task}
done
uv run python scripts/acs_cic.py --aggregate --out results/acs_cic
```

**`acs_holdout`**: each group's 2013 to 2015 map learned on the rows not held out and scored on held-out
second-year rows; 10 splits holding out 20% of rows and 10 holding out 20% of each group's states; the methods and
parts of `acs_cic`. About 4 to 5 minutes per task on one GPU.

```bash
for part in base entropic; do
  TORCH_BUILD=gpu sbatch -p <gpu partition> --gres=gpu:1 --array=0-19 --cpus-per-task=6 --mem=32G \
      --time=03:00:00 slurm/run.sbatch scripts/acs_holdout.py --part $part --out results/acs_holdout --task-id {task}
done
uv run python scripts/acs_holdout.py --aggregate --out results/acs_holdout
```

**`acs_bounds`**: Athey and Imbens bounds on the hours effects (mean hours, share at 35 or more) under the discrete
changes-in-changes model, in the cells and on the samples of `acs_cic`; `within_bounds.csv` checks each method's
estimates in `results/acs_cic` against them. About 2 minutes on one CPU.

```bash
sbatch --cpus-per-task=4 --mem=32G --time=01:00:00 slurm/run.sbatch scripts/acs_bounds.py --out results/acs_bounds
```

**`acs_mixed`**: everyone in the sample, working or not: four mixed outcomes (hours, earnings, weeks worked,
insurance type) transported by the OT conditional flow on embedded outcomes with a classifier decoder, against exact
OT maps and no change, in five accuracy designs and the 2013 to 2015 effect design (`docs/mixed_outcomes.md`). 6 to
30 minutes per task on one GPU, mostly the two exact OT maps on CPU.

```bash
TORCH_BUILD=gpu sbatch -p <gpu partition> --gres=gpu:1 --array=0-69 --cpus-per-task=6 --mem=48G --time=02:00:00 \
    slurm/run.sbatch scripts/acs_mixed.py --out results/acs_mixed --task-id {task}
uv run python scripts/acs_mixed.py --aggregate --out results/acs_mixed
uv run python scripts/plot_mixed.py --out results/acs_mixed
```

## Entropic regularization and intervals

Not yet run. One task fits one design, sample size and seed (`--study scaling`), computes both interval procedures
for one dataset (`--study coverage`), or runs Card and Krueger. The larger scaling tasks use dense exact OT, whose
memory grows with the square of n; the Sinkhorn fits cache a kernel of up to 8 GiB (`OT_SINKHORN_KERNEL_MIB` lowers
it) and evaluate maps in row blocks. The resource requests below are starting points.

```bash
sbatch --array=0-299%12 --cpus-per-task=4 --mem=64G --time=48:00:00 slurm/run.sbatch scripts/entropic_study.py \
    --study scaling --task-id {task}
sbatch --array=0-199%12 --cpus-per-task=4 --mem=8G --time=08:00:00 slurm/run.sbatch scripts/entropic_study.py \
    --study coverage --task-id {task}
sbatch --cpus-per-task=4 --mem=8G --time=08:00:00 slurm/run.sbatch scripts/entropic_study.py \
    --study card_krueger --task-id 0
for study in scaling coverage card_krueger; do
  uv run python scripts/entropic_study.py --study $study --aggregate
done
```

Each study writes gzipped CSVs, a summary and its git commit to `results/entropic_study/<study>`. The aggregate step
checks that every task comes from one clean commit with the same resampling settings. For a pilot, set `--out` to a
scratch folder and aggregate an incomplete array with `--allow-partial`.

**`bivariate_poster`**: six KDE panels for the bivariate simulation in `notebooks/start_here.ipynb`. The same
3,000 rows per sample are used by every method. The two entropic maps use the control-only tuning procedure in
`scripts/entropic_study.py`. A CPU fit writes the predictions, scores, validation scores, and Git metadata.
Both PNG and vector PDF use the saved outcomes.

```bash
uv run --frozen python scripts/bivariate_poster.py
uv run --frozen python scripts/bivariate_poster.py --plot-only
```

## NYU clusters

### Cloudburst (the course cluster)

Cloudburst has no SSH login; everything goes through Open OnDemand.

1. On the NYU VPN, open https://ood.burst.hpc.nyu.edu and sign in with your NetID.
2. Interactive Apps, Jupyter Notebook: Slurm account `csci_ga_3033_148-2026fa`, a CPU partition such as `n2c48m24`,
   0 GPUs, 1 or 2 hours. Launch, then Connect to Jupyter. A session holding a GPU is shut down after about 20
   minutes without GPU use, so keep GPU work in batch jobs.
3. New, Terminal. The repository is private, so either clone it with a GitHub token as the password, or upload a
   bundle made on your own machine (`git bundle create ot.bundle main`) with the Upload button and clone from it:

```bash
cd /scratch/$USER && git clone https://github.com/gabeschulman-nyu/ot-causal-transport && cd ot-causal-transport
curl -LsSf https://astral.sh/uv/install.sh | sh && export PATH=$HOME/.local/bin:$PATH
export UV_CACHE_DIR=/scratch/$USER/.uv_cache OT_DATA_DIR=/scratch/$USER/ot_data
export SBATCH_ACCOUNT=csci_ga_3033_148-2026fa
make setup && make test && make smoke && make data
sbatch -p n2c48m24 slurm/smoke.sbatch                  # make cluster-check, as a batch job
```

GPU jobs use the partition `c12m85-a100-1` (12 CPUs, 85 GB, one A100), for example
`TORCH_BUILD=gpu sbatch -p c12m85-a100-1 --gres=gpu:1 slurm/run.sbatch scripts/acs_mixed.py --task-id 0 --out
$SCRATCH/check`. Compute nodes have internet access. Each student has 300 GPU hours; delete sessions under My
Interactive Sessions when done.

### Other NYU clusters

- Torch (`login.torch.hpc.nyu.edu`, on the NYU VPN; sign-in through a Microsoft device code): jobs need a project
  account, `--account=torch_pr_...`, which a PI registers at https://projects.hpc.nyu.edu. Home allows 30,000 files,
  so put the uv cache on `$SCRATCH` as above. Login nodes have internet access.
- BigPurple (NYU Langone), where the committed results were run: GPU partitions `gpu4_short`, `a100_short` and
  `gl40s_short`; CPU partitions `cpu_short` and `cpu_medium`.
