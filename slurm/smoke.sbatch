#!/bin/bash
# Reproducibility check for one commit: tests and the smoke run.
#SBATCH --job-name=ot-smoke
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=slurm/%x-%j.out
set -euo pipefail
command -v uv >/dev/null || export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
echo "commit $(git rev-parse --short HEAD) $(git status --porcelain | grep -q . && echo dirty || echo clean)"
uv sync --frozen --extra neural
uv run pytest -q
make smoke
echo "cluster-check passed"
