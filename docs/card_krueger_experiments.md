# Card and Krueger: further experiments

Yiru Wu's extensions of the Card and Krueger application (`scripts/card_krueger.py`). Each takes about a minute on a
laptop and writes to its own folder under `results/`, with the git commit in `run_metadata.json`.

```bash
uv run --frozen --extra neural python scripts/card_krueger.py --extended-outcomes --reps 50 --neural
uv run --frozen python scripts/card_krueger.py --check-ties 50
uv run --frozen python scripts/card_krueger.py --discrete-bounds
uv run --frozen python scripts/card_krueger.py --compare-pa
```

## 1. Extended outcomes

`results/card_krueger_extended`. The outcome vector adds the starting wage, soda and entree prices and daily opening
hours to full- and part-time employment. Stores missing any of the six outcomes are dropped, which leaves 63
Pennsylvania (PA) and 269 New Jersey (NJ) stores. Distances use outcomes scaled by the PA standard deviations, and
effects on NJ (ATT) are in the original units. The PA error is the mean leave-one-out distance on the six scaled
outcomes.

| Method | Full-time | Part-time | Starting wage ($/hour) | Soda ($) | Entree ($) | Opening hours/day | PA leave-one-out error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DiD | +3.20 | −1.45 | +0.518 | −0.008 | +0.112 | −0.12 | 2.19 |
| Exact OT | +3.57 | −1.66 | +0.537 | +0.051 | +0.208 | +0.34 | 2.30 |
| Entropic OT (ε 0.03) | +3.18 | −3.82 | +0.560 | +0.043 | +0.167 | −0.07 | 2.03 |

`results.csv` has every method, with subsampling intervals from 50 replications.

## 2. Ties in the exact plan

`results/card_krueger_ties` and `results/card_krueger_discrete_bounds`. Employment counts are integers, so the exact
OT problem on PA has many optimal plans. Reordering the PA wave-2 rows 50 times leaves the optimal cost at 36.849 but
moves the NJ effect estimates. The bounds take every optimal plan, restricted to the 54 NJ stores whose wave-1
employment also appears in PA, and assume that PA and NJ share untreated transitions within each wave-1 employment
state.

| NJ ATT (employees per store) | 50 reorderings, 315 NJ stores (nearest-neighbour extension) | All optimal plans, 54 NJ stores |
| --- | ---: | ---: |
| Full-time | +3.00 to +3.05 | +2.58 to +2.84 |
| Part-time | −1.90 to −1.71 | −3.17 to −3.11 |

The reorderings move the full-time effect by 0.05 and the part-time effect by 0.19, as much as the gap between our
exact OT estimate (3.01, −1.77) and Table 2 of Torous et al. (3.07, −1.79).

## 3. Observed and OT-matched PA changes

`results/card_krueger_pa`. Within PA each store's own wave-2 outcome is observed, so the OT coupling can be compared
with the true same-store pairing. Over the 76 PA stores, the mean absolute change is 8.97 full-time and 9.31
part-time employees for observed pairs against 2.93 and 2.70 for the OT pairs, and the mean centered squared cost is
321.6 against 36.8. Real stores change about three times as much between waves as the OT pairs imply (`pa_transitions.png`).

Leave-one-store-out prediction of PA wave 2 (employees per store):

| Predictor | Full-time MAE | Full-time RMSE | Part-time MAE | Part-time RMSE |
| --- | ---: | ---: | ---: | ---: |
| Exact OT | 8.57 | 12.09 | 10.30 | 13.42 |
| Paired linear regression | 6.15 | 8.46 | 7.44 | 9.96 |

The paired regression uses the panel, which the OT methods do not, and it predicts better. The effect on the treated
depends on the coupling only through the map applied to NJ, so a poor same-store coupling does not by itself bias
the effect.
