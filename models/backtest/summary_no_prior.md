# Backtest: 233 trades, 523 team results (2012-13 to 2025-26)

| | value |
|---|---|
| MAE, model | 3.47 pts/100 |
| MAE, predict no change | 3.48 pts/100 |
| Improvement | 0.3% |
| Calibration slope (1 = right size, 0 = no signal) | 0.36 ± 0.24 |
| Correlation, predicted vs actual | 0.07 |

## By trade type

| type | n | mean predicted | mean actual | MAE model | MAE no change |
|---|---|---|---|---|---|
| breakup (sends a star for depth) | 6 | -0.80 | -1.17 | 4.05 | 4.32 |
| consolidation (gets a star for depth) | 10 | +0.52 | +1.51 | 4.73 | 4.37 |
| dump (sends rotation minutes, gets little back) | 90 | +0.14 | -0.18 | 3.53 | 3.51 |
| pickup (adds rotation minutes, sends little) | 85 | -0.14 | +0.57 | 3.44 | 3.49 |
| swap (rotation players both ways) | 332 | -0.01 | +0.31 | 3.42 | 3.43 |

## By predicted change (bins)

| predicted | n | mean predicted | mean actual |
|---|---|---|---|
| (-inf, -2.0] | 7 | -3.08 | -0.27 |
| (-2.0, -0.5] | 95 | -0.95 | -0.12 |
| (-0.5, 0.5] | 322 | -0.00 | +0.22 |
| (0.5, 2.0] | 91 | +0.93 | +0.72 |
| (2.0, inf] | 8 | +2.93 | +2.32 |
