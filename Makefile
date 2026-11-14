.PHONY: setup test smoke notebook cluster-check
setup:      ## pinned environment, with CPU PyTorch
	uv sync --frozen --extra neural
test:
	uv run pytest -q
smoke:      ## end-to-end check without downloads: the four methods on synthetic groups
	uv run python scripts/demo_synthetic.py
notebook:   ## execute the start-here notebook in place
	uv run jupyter nbconvert --to notebook --execute --inplace notebooks/start_here.ipynb
cluster-check:  ## reproducibility check on a cluster (partition in SBATCH_PARTITION)
	sbatch slurm/smoke.sbatch
