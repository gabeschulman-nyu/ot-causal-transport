# Course poster figures

Run the following commands from the repository root after `make setup`. The
commands use the recorded synthetic outcomes and Card and Krueger interval
estimates. The Card and Krueger script fits the OT maps to the full sample to
recover the store-level differences and checks their means against the
committed estimates.

```bash
uv run --frozen python scripts/make_baseline_figures.py
uv run --frozen python scripts/make_multivariate_response.py results/bivariate_poster
uv run --frozen --extra neural python scripts/card_krueger_violins.py
```

Compile the causal diagram with a LaTeX installation containing TikZ,
standalone, amssymb and Latin Modern:

```bash
build_dir=$(mktemp -d)
pdflatex -halt-on-error -output-directory="$build_dir" -jobname=causal_model figures/causal_model_standalone.tex
cp "$build_dir/causal_model.pdf" figures/
```

- `did_poster.pdf` and `cic_poster.pdf` illustrate the baseline estimators
  using schematic distributions.
- `causal_model.pdf` adapts Fig. 1 of Torous et al.
- `multivariate_response.pdf` displays the true counterfactual, coordinate-wise
  CiC, exact OT and entropic OT from the single-seed bivariate experiment
  in `results/bivariate_poster`. All panels use the same bandwidth and density levels.
- `Card_Krueger_results.pdf` shows separate full- and part-time employment
  panels, with OT violins of observed minus predicted untreated employment
  for 315 NJ stores. Each dot gives the mean, each whisker the saved 95%
  subsampling interval, and gold shading the corresponding DiD interval.
  The entropic regularization labels denote fractions of control variance.

The three `*_poster_section.tex` files are Beamer figure blocks. The background
block requires `\newsavebox{\responseplot}` in the preamble. The numerical
results and full six-panel figure are documented in `docs/results.md`.
