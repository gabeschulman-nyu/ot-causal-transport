#!/bin/bash
# Run one Python script under Slurm, as a single job or an array. The token {task} in the arguments is
# replaced by the array index. Partition, account and resources go on the sbatch command line, so the same
# file runs on Cloudburst and BigPurple. Examples are in docs/cluster.md.
#
#   sbatch -p <partition> --array=0-23 slurm/run.sbatch scripts/run_cic_star.py --out results/cic_star \
#       --task-id {task}
#
# TORCH_BUILD=gpu (with --gres=gpu:1) runs with CUDA PyTorch in its own environment, .venv-gpu, so CPU and GPU
# jobs can share a checkout.
#SBATCH --job-name=ot
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/%x-%A_%a.out
set -euo pipefail
command -v uv >/dev/null || export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
extra=neural
if [ "${TORCH_BUILD:-cpu}" = gpu ]; then
    extra=gpu
    export UV_PROJECT_ENVIRONMENT=.venv-gpu
fi
args=("${@//\{task\}/${SLURM_ARRAY_TASK_ID:-0}}")
echo "commit $(git rev-parse --short HEAD) $(git status --porcelain --untracked-files=no | grep -q . && echo dirty || echo clean)"
uv run --frozen --extra "$extra" --extra singlecell python "${args[@]}"
