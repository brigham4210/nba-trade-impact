# Backtest: 233 trades, 523 team results (2012-13 to 2025-26)

| | value |
|---|---|
| MAE, model | 3.11 pts/100 |
| MAE, predict no change | 3.12 pts/100 |
| Improvement | 0.1% |
| Calibration slope (1 = right size, 0 = no signal) | 0.52 ± 0.18 |
| Correlation, predicted vs actual | 0.12 |

## By trade type

| type | n | mean predicted | mean actual | MAE model | MAE no change |
|---|---|---|---|---|---|
| breakup (sends a star for depth) | 9 | -0.18 | -0.50 | 3.51 | 3.68 |
| consolidation (gets a star for depth) | 15 | +0.11 | +0.26 | 5.01 | 4.46 |
| dump (sends rotation minutes, gets little back) | 86 | -0.53 | -0.05 | 3.28 | 3.21 |
| pickup (adds rotation minutes, sends little) | 81 | +0.52 | +0.23 | 2.53 | 2.48 |
| swap (rotation players both ways) | 332 | -0.01 | +0.00 | 3.12 | 3.17 |

## By predicted change (bins)

| predicted | n | mean predicted | mean actual |
|---|---|---|---|
| (-inf, -2.0] | 16 | -2.81 | -1.47 |
| (-2.0, -0.5] | 77 | -1.11 | -1.11 |
| (-0.5, 0.5] | 337 | -0.00 | +0.22 |
| (0.5, 2.0] | 80 | +1.09 | +0.41 |
| (2.0, inf] | 13 | +2.88 | +1.23 |

## Shrink factor (leave one season out)

Each season's predictions are multiplied by a factor fit on the other seasons (range 0.40 to 0.71). Factor fit on all seasons: **0.52**.

| | MAE pts/100 |
|---|---|
| raw predictions | 3.114 |
| shrunk predictions (out of sample) | 3.106 |
| predict no change | 3.116 |
| seasons where shrunk beats no change | 8 of 14 |

| season | trades | factor | MAE raw | MAE shrunk | MAE no change |
|---|---|---|---|---|---|
| 2012-13 | 29 | 0.52 | 1.91 | 1.88 | 1.87 |
| 2013-14 | 33 | 0.55 | 2.75 | 2.70 | 2.64 |
| 2014-15 | 52 | 0.40 | 2.72 | 2.81 | 2.93 |
| 2015-16 | 21 | 0.49 | 2.15 | 2.27 | 2.43 |
| 2016-17 | 24 | 0.50 | 2.28 | 2.35 | 2.44 |
| 2017-18 | 33 | 0.48 | 2.99 | 3.07 | 3.14 |
| 2018-19 | 49 | 0.61 | 2.92 | 2.80 | 2.74 |
| 2019-20 | 32 | 0.53 | 2.28 | 2.23 | 2.17 |
| 2020-21 | 42 | 0.53 | 3.12 | 3.06 | 3.12 |
| 2021-22 | 39 | 0.45 | 3.99 | 4.09 | 4.18 |
| 2022-23 | 40 | 0.71 | 2.96 | 2.81 | 2.56 |
| 2023-24 | 38 | 0.52 | 3.93 | 3.86 | 3.84 |
| 2024-25 | 44 | 0.52 | 3.92 | 3.89 | 3.92 |
| 2025-26 | 47 | 0.44 | 4.23 | 4.30 | 4.35 |
