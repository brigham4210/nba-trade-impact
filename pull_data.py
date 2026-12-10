"""Pull NBA data from stats.nba.com via nba_api and save it as Parquet.

Usage (from this folder):
    .venv/bin/python pull_data.py                       # season tables 2011-12..2026-27, play-by-play for 2026-27
    .venv/bin/python pull_data.py --pbp-seasons 2025-26 2026-27
    .venv/bin/python pull_data.py --skip-season-tables --pbp-seasons 2024-25

Re-running is safe: files that already exist are skipped, so an interrupted
pull picks up where it left off. Use --refresh to re-download season tables
for seasons still in progress.

Layout:
    data/raw/<season>/team_game_logs.parquet
    data/raw/<season>/player_game_logs.parquet
    data/raw/<season>/player_stats_base.parquet       (season totals)
    data/raw/<season>/player_stats_advanced.parquet
    data/raw/<season>/team_stats_advanced.parquet
    data/raw/<season>/lineups5_base.parquet           (5-man units, totals)
    data/raw/<season>/lineups5_advanced.parquet
    data/raw/pbp/<season>/<game_id>.parquet           (one file per game)
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import (
    leaguedashlineups,
    leaguedashplayerstats,
    leaguedashteamstats,
    leaguegamelog,
    playbyplayv3,
)
from tqdm import tqdm

DATA = Path(__file__).resolve().parent / "data" / "raw"
CURRENT_SEASON = "2026-27"
DEFAULT_SEASONS = [f"{y}-{str(y + 1)[-2:]}" for y in range(2011, 2027)]

SLEEP = 0.7  # seconds between requests; stats.nba.com throttles bursts
TIMEOUT = 60
RETRIES = 5


def call(endpoint_cls, **kwargs) -> list[pd.DataFrame]:
    """Call an nba_api endpoint with retries and exponential backoff."""
    for attempt in range(1, RETRIES + 1):
        try:
            frames = endpoint_cls(timeout=TIMEOUT, **kwargs).get_data_frames()
            time.sleep(SLEEP)
            return frames
        except Exception as exc:  # timeouts, connection resets, bad JSON
            if attempt == RETRIES:
                raise
            wait = 2**attempt + random.random()
            tqdm.write(f"  {endpoint_cls.__name__} failed ({exc!r}); retry {attempt} in {wait:.0f}s")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def save(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def final_only(logs: pd.DataFrame) -> pd.DataFrame:
    """Drop game-log rows for games without a result yet (scheduled or in progress)."""
    wl = logs["WL"].fillna("").astype(str).str.strip()
    return logs[wl != ""].reset_index(drop=True)


def is_complete(pbp: pd.DataFrame) -> bool:
    """Finished: the last period (4th or later) has an 'end' row and the score is not tied.

    The end row is not always the last row: replay reviews and the odd rebound or foul can be
    logged after the buzzer.
    """
    if pbp.empty:
        return False
    last_period = int(pbp.period.max())
    ended = ((pbp.period == last_period) & (pbp.actionType == "period") & (pbp.subType == "end")).any()
    if last_period < 4 or not ended:
        return False
    home = pd.to_numeric(pbp.scoreHome.replace("", None), errors="coerce").dropna()
    away = pd.to_numeric(pbp.scoreAway.replace("", None), errors="coerce").dropna()
    return len(home) > 0 and home.max() != away.max()


def fill_blank_subs(df: pd.DataFrame, game_id: str) -> pd.DataFrame:
    """Repair substitution rows with blank descriptions using the NBA live feed.

    PlayByPlayV3 occasionally ships a game whose substitution rows have no text, so the
    incoming player is unknown. The live feed (cdn.nba.com) lists each substitution as an
    'out' row and an 'in' row with player IDs. Pair them by period, clock and team, and
    rewrite the blank rows as 'SUB: <incoming> FOR <outgoing>'.
    """
    blank = (df.actionType == "Substitution") & (df.description.fillna("").str.strip() == "")
    if not blank.any():
        return df
    from nba_api.live.nba.endpoints import playbyplay as live_pbp
    for attempt in range(1, RETRIES + 1):
        try:
            actions = pd.DataFrame(live_pbp.PlayByPlay(game_id=game_id).get_dict()["game"]["actions"])
            break
        except Exception as exc:
            if attempt == RETRIES:
                tqdm.write(f"  {game_id}: live feed unavailable ({exc!r}); substitutions left blank")
                return df
            time.sleep(2 ** attempt)
    subs = actions[actions.actionType == "substitution"]
    incoming = {}  # (period, clock, team, outgoing id) -> incoming short name
    for (period, clock, team), g in subs.groupby(["period", "clock", "teamTricode"], sort=False):
        outs = g[g.subType == "out"].personId.astype(int).tolist()
        ins = g[g.subType == "in"].playerNameI.tolist()
        for o, i in zip(outs, ins):
            incoming[(int(period), clock, team, o)] = i
    df = df.copy()
    fixed = 0
    for idx in df.index[blank]:
        r = df.loc[idx]
        name = incoming.get((int(r.period), r.clock, r.teamTricode, int(r.personId)))
        if name:
            df.loc[idx, "description"] = f"SUB: {name} FOR {r.playerName}"
            fixed += 1
    tqdm.write(f"  {game_id}: repaired {fixed} of {int(blank.sum())} blank substitutions from the live feed")
    return df


def season_tables(season: str) -> dict[str, callable]:
    common = dict(season=season, season_type_all_star="Regular Season")
    return {
        "team_game_logs": lambda: final_only(call(
            leaguegamelog.LeagueGameLog, player_or_team_abbreviation="T", **common
        )[0]),
        "player_game_logs": lambda: final_only(call(
            leaguegamelog.LeagueGameLog, player_or_team_abbreviation="P", **common
        )[0]),
        "player_stats_base": lambda: call(
            leaguedashplayerstats.LeagueDashPlayerStats,
            measure_type_detailed_defense="Base", per_mode_detailed="Totals", **common
        )[0],
        "player_stats_advanced": lambda: call(
            leaguedashplayerstats.LeagueDashPlayerStats,
            measure_type_detailed_defense="Advanced", per_mode_detailed="Totals", **common
        )[0],
        "team_stats_advanced": lambda: call(
            leaguedashteamstats.LeagueDashTeamStats,
            measure_type_detailed_defense="Advanced", per_mode_detailed="Totals", **common
        )[0],
        "lineups5_base": lambda: call(
            leaguedashlineups.LeagueDashLineups,
            group_quantity=5, measure_type_detailed_defense="Base", per_mode_detailed="Totals", **common
        )[0],
        "lineups5_advanced": lambda: call(
            leaguedashlineups.LeagueDashLineups,
            group_quantity=5, measure_type_detailed_defense="Advanced", per_mode_detailed="Totals", **common
        )[0],
    }


def pull_season_tables(seasons: list[str], refresh: bool) -> None:
    jobs = [(s, name, fn) for s in seasons for name, fn in season_tables(s).items()]
    for season, name, fn in tqdm(jobs, desc="season tables", unit="table"):
        path = DATA / season / f"{name}.parquet"
        stale = refresh and season == CURRENT_SEASON
        if path.exists() and not stale:
            continue
        save(fn(), path)


def game_ids(season: str) -> list[str]:
    path = DATA / season / "team_game_logs.parquet"
    if path.exists():
        logs = pd.read_parquet(path)
    else:
        logs = final_only(call(
            leaguegamelog.LeagueGameLog,
            player_or_team_abbreviation="T", season=season, season_type_all_star="Regular Season",
        )[0])
        save(logs, path)
    return sorted(final_only(logs)["GAME_ID"].astype(str).unique())  # finished games only


def pull_pbp(seasons: list[str]) -> None:
    for season in seasons:
        ids = game_ids(season)
        out = DATA / "pbp" / season
        todo = [g for g in ids if not (out / f"{g}.parquet").exists()]
        if season == CURRENT_SEASON:
            # Re-download saved games that were caught mid-game before this check existed.
            stale = [g for g in ids if (out / f"{g}.parquet").exists() and not is_complete(pd.read_parquet(out / f"{g}.parquet"))]
            if stale:
                print(f"{season}: re-downloading {len(stale)} unfinished game(s): {', '.join(stale)}")
            todo += stale
        failed = []
        for gid in tqdm(todo, desc=f"play-by-play {season}", unit="game"):
            try:
                df = call(playbyplayv3.PlayByPlayV3, game_id=gid)[0]
            except Exception as exc:
                failed.append(gid)
                tqdm.write(f"  gave up on {gid}: {exc!r}")
                continue
            if not is_complete(df):  # not played yet or still in progress: leave it for the next run
                (out / f"{gid}.parquet").unlink(missing_ok=True)
                continue
            save(fill_blank_subs(df, gid), out / f"{gid}.parquet")
        have = len(ids) - len(failed)
        print(f"{season}: {have}/{len(ids)} games saved" + (f", {len(failed)} failed (re-run to retry)" if failed else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seasons", nargs="+", default=DEFAULT_SEASONS, help="seasons for season-level tables")
    ap.add_argument("--pbp-seasons", nargs="*", default=[CURRENT_SEASON], help="seasons to pull play-by-play for")
    ap.add_argument("--skip-season-tables", action="store_true")
    ap.add_argument("--refresh", action="store_true", help=f"re-download {CURRENT_SEASON} season tables")
    args = ap.parse_args()

    if not args.skip_season_tables:
        pull_season_tables(args.seasons, args.refresh)
    if args.pbp_seasons:
        pull_pbp(args.pbp_seasons)


if __name__ == "__main__":
    main()
