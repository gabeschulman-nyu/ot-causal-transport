"""The GP comparison behind results/gp_runs.csv.gz: GP-smoothed OT against exact and entropic OT on the simulations,
and GP-smoothed OT and paired GP on Card and Krueger, from one commit.

    uv run python scripts/gp_runs.py --task-id 0 --out results/gp_runs      # one task of 13 (20 seeds each)
    uv run python scripts/gp_runs.py --aggregate --out results/gp_runs      # writes results/gp_runs.csv.gz
    uv run python scripts/plot_gp_results.py
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gp_trial import card_trial, simulation  # noqa: E402

from ottransport.runlog import git_commit  # noqa: E402

SEEDS = range(20)
EPS_FRACTION = 0.03
TASKS = ([("bivariate", "bivariate", False, n) for n in (200, 400, 800, 1600)]
         + [(study, setting, study == "fixed_nonlinear", n) for study in ("fixed_nonlinear", "random_nonlinear")
            for setting in ("convex", "convex-shifted") for n in (400, 800)]
         + [("card_krueger", "card_krueger", False, 76)])


def run_task(task_id):
    study, setting, fixed, n = TASKS[task_id]
    if study == "card_krueger":
        rows = card_trial(0)
        return pd.DataFrame(rows).assign(study=study, seed=0)
    rows = []
    for seed in SEEDS:
        rows += [dict(r, seed=seed) for r in simulation(n, seed, EPS_FRACTION, setting=setting,
                                                        fixed_nonlinear_map=fixed)]
        print(study, setting, n, seed, flush=True)
    return pd.DataFrame(rows).assign(study=study, eps_fraction=EPS_FRACTION, fixed_nonlinear_map=fixed,
                                     map_config=("bivariate_affine" if setting == "bivariate" else
                                                 "fixed_pairs:[[0,1],[1,0]]" if fixed else "random_pairs"))


def aggregate(out, card_krueger):
    r = pd.concat([pd.read_csv(p) for p in sorted(out.glob("rows_*.csv"))], ignore_index=True)
    commits = sorted({json.loads(p.read_text())["git_commit"] for p in out.glob("run_metadata_*.json")})
    # The other Card and Krueger estimators come from results/card_krueger, at the commit in its metadata.
    ck = pd.read_csv(card_krueger / "results.csv").assign(experiment="card_krueger", study="card_krueger", seed=0)
    ck_commit = json.loads((card_krueger / "run_metadata.json").read_text())["git_commit"]
    r = pd.concat([r.assign(git_commit=commits[0] if len(commits) == 1 else ";".join(commits)),
                   ck.assign(git_commit=ck_commit)], ignore_index=True)
    r.to_csv(out.parent / "gp_runs.csv.gz", index=False)
    (out.parent / "gp_runs_metadata.json").write_text(json.dumps(dict(
        git_commits=commits, card_krueger_commit=ck_commit, n_tasks=len(TASKS), seeds=len(SEEDS),
        eps_fraction=EPS_FRACTION), indent=1))
    for p in list(out.glob("rows_*.csv")) + list(out.glob("run_metadata_*.json")):
        p.unlink()
    out.rmdir()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("results/gp_runs"))
    ap.add_argument("--task-id", type=int)
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--card-krueger", type=Path, default=Path("results/card_krueger"))
    args = ap.parse_args()
    if args.aggregate:
        return aggregate(args.out, args.card_krueger)
    args.out.mkdir(parents=True, exist_ok=True)
    run_task(args.task_id).to_csv(args.out / f"rows_{args.task_id:03d}.csv", index=False)
    (args.out / f"run_metadata_{args.task_id:03d}.json").write_text(json.dumps(dict(
        git_commit=git_commit(), task=TASKS[args.task_id]), indent=1))


if __name__ == "__main__":
    main()
