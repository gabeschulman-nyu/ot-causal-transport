.PHONY: setup data test smoke figures notebook cluster-check
setup:      ## pinned environment, with CPU PyTorch
	uv sync --frozen --extra neural
data:       ## download and checksum every data file the scripts read (about 1.6 GB, into data/ or $OT_DATA_DIR)
	uv run --frozen python -m ottransport.data
test:
	uv run --frozen pytest -q
smoke:      ## end-to-end check without downloads: the four methods on synthetic groups
	uv run --frozen python scripts/demo_synthetic.py
figures:    ## redraw the poster figures from the committed results (downloads the Card and Krueger file)
	uv run --frozen python scripts/make_baseline_figures.py
	uv run --frozen python scripts/make_multivariate_response.py results/bivariate_poster
	uv run --frozen python scripts/card_krueger_violins.py
	uv run --frozen python scripts/summary_figure.py
	uv run --frozen python scripts/acs_poster_figure.py
notebook:   ## execute the start-here notebook in place
	uv run --frozen jupyter nbconvert --to notebook --execute --inplace notebooks/start_here.ipynb
cluster-check:  ## reproducibility check on a cluster (partition in SBATCH_PARTITION)
	sbatch slurm/smoke.sbatch
