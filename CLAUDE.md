# ot-causal-transport

L2MD course project: multivariate changes-in-changes with optimal transport. The entropic OT map against the exact
OT estimator of Torous, Gunsilius and Rigollet (2024) on their simulations and the Card and Krueger data, and an OT
conditional flow for mixed outcomes on the ACS Medicaid expansion. Poster figures: `figures/README.md`
(`make figures`). New contributors start at `docs/start_here.md` and `notebooks/start_here.ipynb`.
Project hub (status, results, open questions, current work order):
https://app.notion.com/p/40f083defa0981e39960de10653f7e4d

## Commands

- `make setup` (`uv sync --frozen --extra neural`): pinned environment, CPU PyTorch. The `gpu` extra (CUDA
  PyTorch) conflicts with `neural`; GPU jobs set `TORCH_BUILD=gpu` for `slurm/run.sbatch`. Never edit `uv.lock` by
  hand; use `uv add`.
- `make test`, `make smoke` (synthetic, a few minutes), `make notebook`.
- Data live in `data/` or in `$OT_DATA_DIR`; `make data` downloads all of them.
- Cluster jobs: `slurm/run.sbatch` runs any script (`{task}` = array index). `docs/cluster.md` lists the command
  behind every results folder; add a row there with each new folder. Check a commit on any cluster with
  `make cluster-check`, and a rerun task against committed rows with `scripts/check_reproduction.py`.

## Rules

- Open data only. Credentialed data (MIMIC, lab data) never enter the repo, results, or the hub.
- Code must run on any Slurm cluster (and a laptop). Keep Slurm templates cluster-neutral and pass partitions and
  accounts on the `sbatch` command line; cluster-specific notes go at the end of `docs/cluster.md`.
- Work on a branch per task and open a pull request. No force pushes; no pushes to `main` without Gabe.
- Results record their git commit in `run_metadata*.json`. Do not commit results from a dirty tree.
- New changes-in-changes estimators take a `Ctx` and return predicted Y(1) draws (`cic.py`). Keep the method set
  small: DiD and CiC per coordinate (baselines), OT map (Torous et al.), entropic map, Monge-gap map, OT
  conditional flow (`flow.py`, ported from tahoe-cic-flow), and its version for several mixed discrete and
  continuous outcomes (`mixed.py`, ported from mixed-outcome-transport; `docs/mixed_outcomes.md`).
- Replications of Torous et al. use outcomes in their own units (`Ctx(..., standardize=False)`), as the paper does.
- Exact OT goes through `cic.exact_plan`, which raises POT's iteration cap and checks optimality.
- Earlier studies live in `gabeschulman-nyu/ot-causal-transport-archive` at the tags `archive/early-studies` (benchmark, matching costs, couplings, ACTG method studies)
  and `archive/six-datasets` (ACTG, STAR, Kang, Many Labs, Parse, Tahoe with convex-network maps); do not bring them
  back to main without Gabe. Tahoe-100M work lives in `gabeschulman-nyu/tahoe-cic-flow`, not here.
- Keep `docs/results.md` and `docs/start_here.md` current, and remove result folders that a later
  run supersedes (git history has them).
- Do not change a task generator that existing results use; add a new one.

## Writing

- Commit messages: one short imperative line. No `Co-Authored-By` or `Claude-Session` trailers.
- Code comments only where the code does not explain itself; one line where possible.
- Follow the writing style guide on the Notion hub ("Writing style guide" page) for any prose.
- Prose (README, docs, hub): plain declarative sentences. No em dashes, no "rather than", no "thus" or
  "therefore", no intensifiers (simply, crucial, exactly), no metaphorical verbs (carry, pin down, track),
  no sentence starting with "This".
