# Course poster figures

`make figures` redraws every figure below from the committed results, after `make setup`. The Card and Krueger
script fits the OT maps to the full sample to recover the store-level differences, and checks their means against
the committed estimates.

```bash
uv run --frozen python scripts/make_baseline_figures.py
uv run --frozen python scripts/make_multivariate_response.py results/bivariate_poster
uv run --frozen python scripts/card_krueger_violins.py
uv run --frozen python scripts/summary_figure.py
uv run --frozen python scripts/acs_poster_figure.py
```

The two schematics are committed as PDFs. The causal diagram needs a LaTeX installation with TikZ, standalone,
amssymb and Latin Modern, and the ACS method schematic needs librsvg:

```bash
build_dir=$(mktemp -d)
pdflatex -halt-on-error -output-directory="$build_dir" -jobname=causal_model figures/causal_model_standalone.tex
cp "$build_dir/causal_model.pdf" figures/
rsvg-convert -f pdf -o figures/acs_method.pdf docs/mixed_outcomes_method.svg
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
- `results/summary_figure.png`: W2 to the true counterfactual in the simulations of
  Torous et al. The poster shows its top row (the bivariate and shifted designs).
- `acs_method.pdf`: the embedding, the conditional flow and the classifier decoder
  for the ACS outcomes (`docs/mixed_outcomes.md`).
- `acs_results.pdf`: (a) relative joint TV in the three held-out designs of
  `results/acs_mixed`; (b) the Medicaid and earnings effects on the treated states,
  with ±2 bootstrap SD.

The three `*_poster_section.tex` files are Beamer figure blocks. The background
block requires `\newsavebox{\responseplot}` in the preamble. The numerical
results and full six-panel figure are documented in `docs/results.md`.
