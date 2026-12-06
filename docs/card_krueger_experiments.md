# Card and Krueger experiments

## Reproduce

Run from the repository root on `ck-outcomes`. The loader downloads and verifies `njmin.zip`. For a local copy, set `OT_DATA_DIR` to the directory containing `card_krueger/njmin.zip`.

```bash
make setup
uv run --frozen --extra neural python scripts/card_krueger.py --extended-outcomes --reps 50 --neural --out results/smoke/ck_extended
uv run --frozen python scripts/card_krueger.py --check-ties 50 --out results/smoke/ck_ties
uv run --frozen python scripts/card_krueger.py --discrete-bounds --out results/smoke/ck_bounds
uv run --frozen python scripts/card_krueger.py --compare-pa --out results/smoke/ck_pa
```

Runs used Python 3.11 and POT `0.9.7.post1`. Settings are in `run_metadata.json`.

## 1. Extended outcomes

The sample has 63 Pennsylvania (PA) and 269 New Jersey (NJ) stores. The first six numeric columns give NJ average treatment effects (ATT) in original units. PA error is the mean leave-one-out Euclidean distance on six outcomes scaled by PA training standard deviations.

| Method | Full-time | Part-time | Starting wage ($/hour) | Soda price ($) | Entree price ($) | Opening hours/day | PA leave-one-out error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DiD | +3.200 | −1.450 | +0.518 | −0.008 | +0.112 | −0.121 | 2.195 |
| Exact OT | +3.569 | −1.656 | +0.537 | +0.051 | +0.208 | +0.345 | 2.303 |
| Entropic OT (relative ε 0.03) | +3.184 | −3.817 | +0.560 | +0.043 | +0.167 | −0.070 | 2.029 |

Added outcome definitions, filtering, and PA-scaled fits. Full results are in `results.csv`. [Outcome definitions](../scripts/card_krueger.py#L39-L43) · [Runner](../scripts/card_krueger.py#L282-L315)

## 2. Discrete employment and optimal-plan sensitivity

All 50 PA wave-2 shuffles have the same exact OT cost of 36.849. The bounds use exact baseline overlap and assume PA and NJ share untreated transitions within each baseline employment state.

| NJ ATT (employees/store) | 50 shuffles, 315 NJ stores with nearest-neighbor prediction | All optimal plans, 54 NJ stores with exact overlap |
| --- | ---: | ---: |
| Full-time | +2.998 to +3.049 | +2.579 to +2.838 |
| Part-time | −1.898 to −1.711 | −3.167 to −3.111 |

Added `check_ot_ties` and `discrete_bounds`. Outputs are `tie_diagnostic.csv` and `discrete_bounds.csv`. [Code](../scripts/card_krueger.py#L166-L232)

## 3. Observed and OT-matched PA changes

The plot compares observed and OT-matched wave-2 minus wave-1 counts for 76 PA stores. Mean absolute changes are 8.97 full-time and 9.31 part-time employees for observed pairs, versus 2.93 and 2.70 for OT. Mean centered squared costs are 321.638 and 36.849, respectively.

Both predictors hold out the same store's two waves per fold. Errors are in employees per store.

| Predictor | Full-time MAE | Full-time RMSE | Part-time MAE | Part-time RMSE |
| --- | ---: | ---: | ---: | ---: |
| Exact OT | 8.54 | 12.09 | 10.18 | 13.35 |
| Paired linear regression | 6.15 | 8.46 | 7.44 | 9.96 |

Shared the leave-one-out loop and added paired regression and the transition plot. Outputs are `pa_transitions.csv`, `pa_transitions.png`, and `pa_loo_errors.csv`. [Code](../scripts/card_krueger.py#L89-L163)