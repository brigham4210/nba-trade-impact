"""Actual change in net rating around each trade (NTI-011).

For each team in each trade:
  * before window: the team's last WINDOW games before the trade date
  * after window:  the team's first WINDOW games after the trade date
  * each game's net rating (points per 100 possessions, for minus against) is adjusted
    for opponent strength (opponent's full-season net rating) and home court
    (the league's average home net rating that season, subtracted at home, added on the road)
  * change = adjusted net rating after - before
  * flagged 'enough_games' only with at least MIN_AFTER games after the trade

Noise check: the same change for teams that made no trade within NO_TRADE_DAYS of
the same date. If trade teams change no more than that, there is little to predict.

Usage:
    .venv/bin/python -m nti.outcomes
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

WINDOW_BEFORE: int | None = None   # games before the trade; None = every game this season
WINDOW_AFTER: int | None = None    # games after the trade; None = rest of the season
MIN_AFTER = 10
NO_TRADE_DAYS = 30


def game_ratings(season: str) -> pd.DataFrame:
    """One row per team-game with raw and adjusted net rating."""
    g = pd.read_parquet(RAW / season / "team_game_logs.parquet")
    g["GAME_DATE"] = pd.to_datetime(g.GAME_DATE)
    g["poss"] = g.FGA - g.OREB + g.TOV + 0.44 * g.FTA
    opp = g[["GAME_ID", "TEAM_ID", "PTS", "poss"]].rename(columns={"TEAM_ID": "OPP_ID", "PTS": "OPP_PTS", "poss": "opp_poss"})
    g = g.merge(opp, on="GAME_ID")
    g = g[g.TEAM_ID != g.OPP_ID].copy()
    g["home"] = g.MATCHUP.str.contains(" vs. ")
    p = (g.poss + g.opp_poss) / 2
    g["net"] = 100 * (g.PTS - g.OPP_PTS) / p
    home_edge = g[g.home].net.mean()  # home teams' average net rating = full home advantage
    season_net = g.groupby("TEAM_ID").net.mean()
    g["opp_net"] = g.OPP_ID.map(season_net)
    g["adj_net"] = g.net + g.opp_net - np.where(g.home, home_edge, -home_edge)
    g["season"] = season
    return g[["season", "GAME_ID", "GAME_DATE", "TEAM_ID", "OPP_ID", "home", "net", "opp_net", "adj_net"]]


def change(g: pd.DataFrame, team: int, date: pd.Timestamp) -> dict:
    t = g[g.TEAM_ID == team].sort_values("GAME_DATE")
    before = t[t.GAME_DATE < date]
    after = t[t.GAME_DATE > date]
    if WINDOW_BEFORE is not None:
        before = before.tail(WINDOW_BEFORE)
    if WINDOW_AFTER is not None:
        after = after.head(WINDOW_AFTER)
    return {"games_before": len(before), "games_after": len(after),
            "net_before": before.adj_net.mean(), "net_after": after.adj_net.mean(),
            "change": after.adj_net.mean() - before.adj_net.mean()}


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    trades = pd.read_parquet(PROC / "trades.parquet")
    trades = trades[trades.backtest]
    rows, noise = [], []
    for season, ts in trades.groupby("season"):
        g = game_ratings(season)
        all_teams = g.TEAM_ID.unique()
        trade_dates = trades[trades.season == season][["date", "teams"]]
        for t in ts.itertuples():
            for team in t.teams:
                if team is None or np.isnan(team):
                    continue
                r = change(g, int(team), t.date)
                rows.append({"trade_id": t.trade_id, "season": season, "date": t.date, "team_id": int(team), **r})
            # teams with no trade within NO_TRADE_DAYS of this date
            near = trade_dates[(trade_dates.date - t.date).abs() <= pd.Timedelta(days=NO_TRADE_DAYS)]
            busy = {int(x) for ts_ in near.teams for x in ts_ if x is not None and not np.isnan(x)}
            for team in set(all_teams) - busy:
                noise.append({"trade_id": t.trade_id, "date": t.date, "team_id": int(team), **change(g, int(team), t.date)})
    out = pd.DataFrame(rows)
    out["enough_games"] = (out.games_after >= MIN_AFTER) & (out.games_before >= MIN_AFTER)
    nz = pd.DataFrame(noise)
    nz = nz[(nz.games_after >= MIN_AFTER) & (nz.games_before >= MIN_AFTER)]
    out.to_parquet(PROC / "trade_outcomes.parquet", index=False)
    nz.to_parquet(PROC / "no_trade_changes.parquet", index=False)
    return out, nz


def main() -> None:
    import argparse
    global WINDOW_BEFORE, WINDOW_AFTER
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", default="all" if WINDOW_BEFORE is None else str(WINDOW_BEFORE), help="games before the trade, or 'all'")
    ap.add_argument("--after", default="rest" if WINDOW_AFTER is None else str(WINDOW_AFTER), help="games after the trade, or 'rest'")
    a, _ = ap.parse_known_args()
    WINDOW_BEFORE = None if a.before == "all" else int(a.before)
    WINDOW_AFTER = None if a.after == "rest" else int(a.after)
    print(f"windows: before = {a.before}, after = {a.after}")
    out, nz = build()
    ok = out[out.enough_games]
    print(f"team-trade outcomes: {len(out)}  with {MIN_AFTER}+ games on both sides: {len(ok)} "
          f"({ok.trade_id.nunique()} trades)")
    print(f"change in adjusted net rating, teams that traded:     sd {ok.change.std():.2f}, mean |change| {ok.change.abs().mean():.2f}")
    print(f"change in adjusted net rating, teams that did not:    sd {nz.change.std():.2f}, mean |change| {nz.change.abs().mean():.2f}")
    big = ok.merge(pd.read_parquet(PROC / "trades.parquet")[["trade_id", "minutes_moved"]], on="trade_id")
    for lo, hi in ((0, 30), (30, 60), (60, 999)):
        b = big[(big.minutes_moved >= lo) & (big.minutes_moved < hi)]
        print(f"  trades moving {lo}-{hi if hi < 999 else '+'} player-minutes per game: sd {b.change.std():.2f} (n={len(b)})")


if __name__ == "__main__":
    main()
