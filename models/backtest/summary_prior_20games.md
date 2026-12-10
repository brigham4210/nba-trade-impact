# Backtest: 233 trades, 523 team results (2012-13 to 2025-26)

| | value |
|---|---|
| MAE, model | 3.46 pts/100 |
| MAE, predict no change | 3.48 pts/100 |
| Improvement | 0.7% |
| Calibration slope (1 = right size, 0 = no signal) | 0.40 ± 0.20 |
| Correlation, predicted vs actual | 0.09 |

## By trade type

| type | n | mean predicted | mean actual | MAE model | MAE no change |
|---|---|---|---|---|---|
| breakup (sends a star for depth) | 18 | -0.54 | -1.86 | 5.05 | 5.14 |
| consolidation (gets a star for depth) | 21 | +0.50 | +0.33 | 4.30 | 4.36 |
| dump (sends rotation minutes, gets little back) | 88 | +0.13 | -0.10 | 3.51 | 3.51 |
| pickup (adds rotation minutes, sends little) | 80 | -0.11 | +0.60 | 3.41 | 3.41 |
| swap (rotation players both ways) | 316 | -0.01 | +0.41 | 3.31 | 3.34 |

## By predicted change (bins)

| predicted | n | mean predicted | mean actual |
|---|---|---|---|
| (-inf, -2.0] | 16 | -2.71 | -0.80 |
| (-2.0, -0.5] | 90 | -1.02 | +0.26 |
| (-0.5, 0.5] | 310 | +0.00 | +0.10 |
| (0.5, 2.0] | 94 | +1.03 | +0.74 |
| (2.0, inf] | 13 | +2.98 | +2.40 |
