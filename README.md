# NBA trade impact model

Predict how a trade changes each team's net rating, and backtest on past trades.
Data covers 2011-12 to 2026-27; the backtest uses trades from 2012-13 on
(2011-12 is only earlier data for the player ratings).

## Folder layout

```
.venv/               Python virtual environment (not portable: recreate it if you move this folder)
requirements.txt     pinned packages
pull_data.py         downloads data from stats.nba.com via nba_api
nti/                 the model code (see below)
data/raw/<season>/   season tables (game logs, player and team stats, 5-man lineups)
data/raw/pbp/<season>/<game_id>.parquet   play-by-play, one file per game
data/raw/transactions/                    Basketball Reference transaction pages
data/processed/      stints, availability, trades, trade outcomes
models/              player ratings and backtest results (models/backtest/)
```

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Web UI

```bash
.venv/bin/python -m nti.app
```

Then open http://localhost:8765 (Ctrl+C in the terminal to stop). Only reachable from this computer.

- **Trade**: type a player (pick from the suggestions; his current team fills in), choose the new
  team, add as many players and teams as the trade has, then Predict. Each team gets a card with
  the expected real change, rating before and after, and the rotation with minutes before/after.
  Injured incoming players are flagged; tick *Everyone healthy* for the "once he's back" view.
- **Player ratings**: search, filter by team, set a minimum number of possessions, sort by any column.
- **Refresh data** downloads the newest finished games (about 20 seconds). Change the date to see
  what the model would have said on any past day.

### Standalone file (no server)

`trade_ui.html` in this folder is the same page with a data snapshot built in: double-click it,
keep it anywhere, or send it to someone. No Python or server needed. It is frozen at the date it
was made (shown at the top), so there is no Refresh button or date picker. To update it:

```bash
.venv/bin/python pull_data.py --refresh        # newest games
.venv/bin/python -m nti.export_html            # rebuild trade_ui.html as of today
```

`--date 2026-02-05` makes a snapshot for a past day; `--check 300` also runs 300 random trades
through both Python and the file's JavaScript to confirm they match.

## Predicting a trade

```bash
.venv/bin/python -m nti.simulate --refresh --date today \
    --move "Jayson Tatum:BOS:DET" --move "Cade Cunningham:DET:BOS"
```

- `--move "Player Name:FROM:TO"` once per player, with team abbreviations.
- `--refresh` downloads this season's newest games first (about 20 seconds).
- `--healthy` ignores current injuries; without it, players on a 5+ game absence get 0 minutes.
- `--trade-id <id>` re-runs a past trade from `data/processed/trades.parquet`.

Output: each team's rating before and after (points per 100 possessions vs league average),
the roster change, the **expected real change** (roster change x the backtest shrink factor,
currently 0.52, from `models/calibration.json`), and the projected rotation with ratings.
Use the expected real change in posts.

## Rebuilding everything

```bash
.venv/bin/python -m nti.pipeline
```

Runs, in order:

| step | module | output |
|---|---|---|
| Lineup stints from play-by-play, checked against box scores | `nti.stints` | `data/processed/stints_<season>.parquet` |
| Player availability (missed games, 5+ game absences) | `nti.availability` | `data/processed/availability_<season>.parquet` |
| Midseason trades from Basketball Reference | `nti.trades` | `data/processed/trades.parquet`, `trade_moves.parquet` |
| Actual net rating change around each trade (season so far vs rest of season) | `nti.outcomes` | `data/processed/trade_outcomes.parquet` |
| Ridge penalty by cross-validation | `nti.rapm --cv` | printed |
| Backtest | `nti.backtest` | `models/backtest/summary.md`, `calibration.png` |

Player ratings (`nti.rapm`) are fit on demand for any date, using only games before it.

## Backtest results (Dec 9, 2026)

233 midseason trades, 523 team results, 2012-13 to 2025-26. Full table in
`models/backtest/summary.md`, chart in `models/backtest/calibration.png`. Earlier runs are kept
as `summary_no_prior.md`, `summary_prior_20games.md` and `summary_before_names_fix.md`.

| version | calibration slope (1 = right size, 0 = no signal) | correlation | MAE model / no change |
|---|---|---|---|
| no prior, 20/20 games | 0.36 ± 0.24 | 0.07 | 3.47 / 3.48 |
| + box-score prior | 0.40 ± 0.20 | 0.09 | 3.46 / 3.48 |
| + season so far / rest of season outcomes | 0.43 ± 0.18 | 0.10 | 3.16 / 3.12 |
| + replacement-level minute gaps | 0.51 ± 0.19 | 0.12 | 3.12 / 3.12 |
| + substitution name fixes, 2011-12 to 2016-17 (current) | 0.52 ± 0.18 | 0.12 | 3.11 / 3.12 |

Current version, by predicted change:

| predicted change | trades | mean predicted | mean actual |
|---|---|---|---|
| below -2 | 16 | -2.76 | -1.37 |
| -2 to -0.5 | 79 | -1.10 | -1.06 |
| -0.5 to +0.5 | 334 | 0.00 | +0.19 |
| +0.5 to +2 | 81 | +1.08 | +0.49 |
| above +2 | 13 | +2.81 | +1.23 |

Reading it: the model ranks trades correctly (actual change rises with predicted change) and the
signal is 2.9 standard errors from zero. Raw predictions are about twice too large at the
extremes, which the shrink factor corrects.

### Shrink factor

Expected real change = 0.52 x roster change. Fit leave-one-season-out: each season's factor comes
from the other 13 seasons, and every fit landed between 0.40 and 0.71. Out of sample, shrunk
predictions have MAE 3.106 vs 3.116 for predicting no change (better in 8 of 14 seasons): single
trades are dominated by injuries and luck, so the value is mostly in direction and size.
`nti.backtest` refits the factor and writes `models/calibration.json`.

### Minute gaps

Before most trades a team's healthy rotation covers only about 208 of 240 minutes. The gap is
filled with replacement-level minutes (rated -2), not by scaling up the regulars, because in real
games those minutes go to end-of-bench players. A newcomer takes those minutes first. This fixed
trades that add rotation players being predicted negative (NTI-014): pickups now predict +0.51
(actual +0.23), dumps -0.52 (actual -0.05).

### Outcome windows

Actual change = adjusted net rating for the rest of the season after the trade minus the season
so far before it. Chosen because it has the least noise for teams that did not trade
(sd 3.47, vs 4.08 for 20 games before / rest after and 4.23 for 20 / 20), decided before
looking at the backtest. `nti.outcomes --before 20 --after 20` reproduces the old version.

### Box-score prior

Ratings are centered so the possession-weighted average player is 0, and shrink each player toward a box-score estimate (per-36 stats and minutes per game,
blended with 300 minutes of league average) instead of toward zero. The box-score map is
learned at each date from players with 2,000+ possessions, so no later data is used.
Forward test (`nti.forward_test`): fit at Jan 15 and Mar 1 of every season 2014-2026 and
predict the next 60 days of lineups. The prior did better on all 26 dates (about 13% more
of the predictable variance).

### Ideas to strengthen it further

- Separate regression to the mean from the trade effect.

## Daily update

`scripts/daily_update.sh` downloads the newest games, rebuilds this season's stints and
availability, regenerates `trade_ui.html`, and commits and pushes it when the data changed
(so the file on GitHub has current rosters, ratings and injuries). A systemd user timer runs
it every day at 10:00; if the computer was off, it runs at the next start-up. Log:
`models/daily_update.log`.

    # install the timer (once)
    mkdir -p ~/.config/systemd/user
    ln -sf "$PWD"/scripts/systemd/nba-trade-impact.{service,timer} ~/.config/systemd/user/
    systemctl --user daemon-reload && systemctl --user enable --now nba-trade-impact.timer

    systemctl --user start nba-trade-impact.service   # run it now
    systemctl --user list-timers nba-trade-impact.timer
    systemctl --user disable --now nba-trade-impact.timer   # stop daily updates

It runs on your own computer because stats.nba.com and cdn.nba.com block GitHub's servers,
so a GitHub-hosted Action cannot download the data.

## Pulling data

```bash
.venv/bin/python pull_data.py                                   # season tables 2011-12..2026-27, play-by-play 2026-27
.venv/bin/python pull_data.py --refresh                          # update the current season's tables and new games
.venv/bin/python pull_data.py --skip-season-tables --pbp-seasons 2024-25 2025-26
```

Re-running is safe: saved files are skipped, so interrupted pulls resume. Games not yet
played are not saved. A season of play-by-play is about 1,230 requests (~20 minutes).

## Notes

- `lineups5_*` tables are capped at 2,000 lineups per season by the API.
  Full lineup and stint data comes from play-by-play.
- Within one second of game clock, substitutions are put after free throws. That matches
  how official plus-minus credits free throws (98% exact match).
- Game 0022600265 is skipped: its substitution rows have no player names.
- Over 20-game windows, net rating changes about as much for teams that did not trade
  (sd 4.2) as for teams that did (sd 4.5), so judge the backtest by calibration across
  many trades, not trade by trade.
- Run pulls locally, not on Colab: stats.nba.com often blocks cloud IPs.
