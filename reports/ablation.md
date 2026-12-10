# Fair-price model ablation

2,237 listings. Lower is better. *vs baseline* is the paired mean change in MAPE against the original ridge baseline on the same folds (± 1 standard error); *wins* counts folds where the configuration beat it.

## Random split (5-fold × 3 repeats = 15 folds)

| Configuration | MAPE % (± sd) | Median APE % | MAE ₹ | vs baseline (pp) | Wins |
|---|---|---|---|---|---|
| ridge (original baseline) | 12.22 ± 0.44 | 9.52 | 79,789 | +0.00 ± 0.00 | 0/15 |
| lightgbm (original app model) | 12.58 ± 0.52 | 9.29 | 82,898 | +0.36 ± 0.12 | 6/15 |
| ridge + extra | 10.62 ± 0.41 | 7.92 | 67,377 | -1.61 ± 0.07 | 15/15 |
| ridge + extra + variant words | 10.02 ± 0.37 | 7.25 | 62,937 | -2.20 ± 0.09 | 15/15 |
| lightgbm + extra | 10.37 ± 0.37 | 7.50 | 65,609 | -1.85 ± 0.09 | 15/15 |
| lightgbm + extra + hierarchical TE | 10.20 ± 0.38 | 7.50 | 64,599 | -2.02 ± 0.10 | 15/15 |
| lightgbm + extra + variant words | 10.07 ± 0.38 | 7.41 | 64,143 | -2.15 ± 0.08 | 15/15 |
| blend: ridge words + lightgbm TE | 9.42 ± 0.32 | 6.94 | 59,070 | -2.80 ± 0.09 | 15/15 |
| blend: ridge words + lightgbm extra | 9.51 ± 0.35 | 6.89 | 59,784 | -2.71 ± 0.09 | 15/15 |
| blend: ridge words + lightgbm words | 9.43 ± 0.38 | 6.87 | 59,499 | -2.79 ± 0.09 | 15/15 |

## Unseen car model (5-fold grouped by model)

| Configuration | MAPE % (± sd) | Median APE % | MAE ₹ | vs baseline (pp) | Wins |
|---|---|---|---|---|---|
| ridge (original baseline) | 22.77 ± 3.33 | 18.05 | 151,391 | +0.00 ± 0.00 | 0/5 |
| lightgbm (original app model) | 23.69 ± 3.98 | 18.54 | 149,053 | +0.92 ± 0.53 | 2/5 |
| ridge + extra | 20.64 ± 3.39 | 16.18 | 136,906 | -2.13 ± 0.28 | 5/5 |
| ridge + extra + variant words | 19.87 ± 3.01 | 15.60 | 130,830 | -2.90 ± 0.29 | 5/5 |
| lightgbm + extra | 19.10 ± 3.66 | 14.93 | 118,130 | -3.67 ± 0.67 | 5/5 |
| lightgbm + extra + hierarchical TE | 21.74 ± 3.95 | 17.75 | 138,361 | -1.02 ± 0.57 | 5/5 |
| lightgbm + extra + variant words | 18.78 ± 3.30 | 14.79 | 117,705 | -3.98 ± 1.00 | 5/5 |
| blend: ridge words + lightgbm TE | 19.05 ± 4.12 | 15.25 | 124,131 | -3.72 ± 0.67 | 5/5 |
| blend: ridge words + lightgbm extra | 18.30 ± 3.40 | 14.52 | 117,332 | -4.47 ± 0.42 | 5/5 |
| blend: ridge words + lightgbm words | 18.25 ± 3.18 | 14.53 | 117,745 | -4.51 ± 0.61 | 5/5 |
