"""Trade simulator (NTI-008).

For each team in a trade:
  1. Rotation before: players who played for the team in its last ROTATION_GAMES games
     before the date. Expected minutes = average minutes when playing x share of those
     games played. Players currently on a 5+ game absence (NTI-012) get 0.
  2. Rotation after: remove outgoing players, add incoming players at their expected
     minutes from the old team, then scale everyone so the team totals 240 minutes,
     with nobody above MAX_MIN.
  3. Team rating = sum over players of minutes / 48 x RAPM (points per 100 possessions).
     Players with no rating get REPLACEMENT.
  Predicted change = rating after - rating before.

Usage:
    .venv/bin/python -m nti.simulate --date 2026-12-09 \\
        --move "Jayson Tatum:BOS:DET" --move "Cade Cunningham:DET:BOS" [--healthy]
    .venv/bin/python -m nti.simulate --refresh --date today --move ...   # pull latest games first
    .venv/bin/python -m nti.simulate --trade-id 20250202-DAL-LAL-UTA
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from nti import rapm
from nti.availability import INJURY_STREAK

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

ROTATION_GAMES = 20
MAX_MIN = 40.0
TEAM_MIN = 240.0
REPLACEMENT = -2.0  # points per 100 for players the model has not seen
REPLACEMENT_ID = -1  # stands in for minutes no rotation player is projected to fill


def shrink_factor() -> float:
    """Backtest calibration (models/calibration.json): expected real change = factor x raw."""
    import json
    f = ROOT / "models" / "calibration.json"
    return float(json.loads(f.read_text())["shrink_factor"]) if f.exists() else 1.0


def season_for(date: pd.Timestamp) -> str:
    y = date.year if date.month >= 9 else date.year - 1
    return f"{y}-{str(y + 1)[-2:]}"


@lru_cache(maxsize=32)
def _ratings(as_of: str) -> pd.Series:
    r = rapm.fit(as_of)
    return r.set_index("player_id").rapm


@lru_cache(maxsize=4)
def _season(season: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    av = pd.read_parquet(PROC / f"availability_{season}.parquet")
    logs = pd.read_parquet(RAW / season / "player_game_logs.parquet")
    logs["GAME_DATE"] = pd.to_datetime(logs.GAME_DATE)
    return av, logs


def rotation(team_id: int, date: pd.Timestamp, healthy: bool = False) -> pd.DataFrame:
    """Expected minutes per game for a team's players just before `date`.

    healthy=True ignores current injuries and missed games: everyone at his minutes when playing.
    """
    av, _ = _season(season_for(date))
    t = av[(av.TEAM_ID == team_id) & (av.GAME_DATE < date)]
    games = t.drop_duplicates("GAME_ID").sort_values("GAME_DATE").tail(ROTATION_GAMES).GAME_ID
    w = t[t.GAME_ID.isin(games)]
    last = w[w.GAME_DATE == w.GAME_DATE.max()].set_index("PLAYER_ID")
    rows = []
    for pid, g in w.groupby("PLAYER_ID"):
        if pid not in last.index:
            continue  # no longer on the team
        playing = g[g.played]
        if playing.empty:
            continue
        injured = (not last.loc[pid, "played"]) and last.loc[pid, "absence_len"] >= INJURY_STREAK
        share = 1.0 if healthy else len(playing) / len(games)
        exp = 0.0 if (injured and not healthy) else float(playing.MIN.mean()) * share
        rows.append({"player_id": int(pid), "name": g.PLAYER_NAME.iloc[-1], "min_when_playing": float(playing.MIN.mean()),
                     "games_played": len(playing), "injured": bool(injured), "exp_min": exp})
    return pd.DataFrame(rows)


def scale(rot: pd.DataFrame) -> pd.DataFrame:
    """Fit expected minutes to 240 per game, nobody above MAX_MIN.

    Too many minutes: the deepest bench gives them up first (players keep their minutes in
    order of expected minutes until 240 is used). Too few (usually injuries): the gap goes to
    a "replacement-level minutes" row rated REPLACEMENT, because in real games those minutes
    go to end-of-bench players, not to the regulars. A newcomer then takes those minutes first.
    """
    m = rot.exp_min.to_numpy(dtype=float).copy()
    if m.sum() <= 0:
        return rot.assign(proj_min=0.0)
    if m.sum() > TEAM_MIN:
        order = np.argsort(-m, kind="stable")
        left = TEAM_MIN
        out = np.zeros_like(m)
        for i in order:
            out[i] = min(m[i], MAX_MIN, left)
            left -= out[i]
        return rot.assign(proj_min=out)
    m = np.minimum(m, MAX_MIN)
    out = rot.assign(proj_min=m)
    gap = TEAM_MIN - m.sum()
    if gap > 1e-6:
        filler = {c: np.nan for c in rot.columns} | {"player_id": REPLACEMENT_ID, "name": "(replacement-level minutes)",
                                                       "exp_min": 0.0, "injured": False, "proj_min": gap}
        out = pd.concat([out, pd.DataFrame([filler])], ignore_index=True)
    return out


def team_rating(rot: pd.DataFrame, ratings: pd.Series) -> float:
    r = rot.player_id.map(ratings).fillna(REPLACEMENT)
    return float((rot.proj_min / 48 * r).sum())


def simulate(date, moves: list[dict], ratings: pd.Series | None = None, healthy: bool = False) -> pd.DataFrame:
    """moves: [{'player_id', 'from_team', 'to_team'}, ...]. Returns one row per team."""
    date = pd.Timestamp(date)
    if ratings is None:
        ratings = _ratings(str(date.date()))
    teams = sorted({m["from_team"] for m in moves} | {m["to_team"] for m in moves})
    rots = {t: rotation(t, date, healthy) for t in teams}
    out = []
    for t in teams:
        before = scale(rots[t])
        leaving = {m["player_id"] for m in moves if m["from_team"] == t}
        incoming = [m for m in moves if m["to_team"] == t]
        after = rots[t][~rots[t].player_id.isin(leaving)]
        add = []
        for m in incoming:
            src = rots[m["from_team"]]
            row = src[src.player_id == m["player_id"]]
            if row.empty:  # did not play recently for the old team (e.g. injured all season)
                continue
            add.append(row)
        after = scale(pd.concat([after] + add, ignore_index=True))
        rb, ra = team_rating(before, ratings), team_rating(after, ratings)
        out.append({"team_id": t, "rating_before": rb, "rating_after": ra, "pred_change": ra - rb,
                    "rotation_after": after.assign(rapm=after.player_id.map(ratings).fillna(REPLACEMENT))})
    return pd.DataFrame(out)


def moves_for_trade(trade_id: str) -> tuple[pd.Timestamp, list[dict]]:
    mv = pd.read_parquet(PROC / "trade_moves.parquet")
    mv = mv[(mv.trade_id == trade_id) & mv.player_id.notna() & mv.from_team.notna() & mv.to_team.notna()]
    if mv.empty:
        raise ValueError(f"no matched players for {trade_id}")
    return mv.date.iloc[0], [{"player_id": int(r.player_id), "from_team": int(r.from_team), "to_team": int(r.to_team)}
                             for r in mv.itertuples()]


def _team_ids(season: str) -> dict[str, int]:
    t = pd.read_parquet(RAW / season / "team_game_logs.parquet", columns=["TEAM_ID", "TEAM_ABBREVIATION"])
    return t.drop_duplicates("TEAM_ABBREVIATION").set_index("TEAM_ABBREVIATION").TEAM_ID.to_dict()


def _player_id(name: str, team_id: int, season: str) -> int:
    _, logs = _season(season)
    from nti.trades import norm
    c = logs[(logs.PLAYER_NAME.map(norm) == norm(name))]
    ids = c[c.TEAM_ID == team_id].PLAYER_ID.unique() if c.PLAYER_ID.nunique() > 1 else c.PLAYER_ID.unique()
    if len(ids) != 1:
        raise SystemExit(f"could not find one player named {name!r} on that team this season")
    return int(ids[0])


def refresh_current() -> None:
    """Pull the current season's newest games and rebuild what depends on them."""
    import subprocess
    import sys
    from nti import availability, stints
    from pull_data import CURRENT_SEASON
    subprocess.run([sys.executable, str(ROOT / "pull_data.py"), "--refresh", "--seasons", CURRENT_SEASON,
                    "--pbp-seasons", CURRENT_SEASON], check=True, cwd=ROOT)
    stints.build_season(CURRENT_SEASON)
    availability.build_season(CURRENT_SEASON)
    rapm.all_stints.cache_clear()
    _ratings.cache_clear()
    _season.cache_clear()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trade-id")
    ap.add_argument("--date")
    ap.add_argument("--move", action="append", default=[], help='"Player Name:FROM:TO" with team abbreviations')
    ap.add_argument("--healthy", action="store_true", help="ignore current injuries (everyone healthy)")
    ap.add_argument("--refresh", action="store_true",
                    help="first download this season's latest games and rebuild its stints and availability")
    a = ap.parse_args()
    if a.refresh:
        refresh_current()
    if a.trade_id:
        date, moves = moves_for_trade(a.trade_id)
    else:
        date = pd.Timestamp(a.date).normalize()
        season = season_for(date)
        ids = _team_ids(season)
        moves = []
        for s in a.move:
            name, fr, to = s.rsplit(":", 2)
            moves.append({"player_id": _player_id(name, ids[fr], season), "from_team": ids[fr], "to_team": ids[to]})
    res = simulate(date, moves, healthy=a.healthy)
    abbr = {v: k for k, v in _team_ids(season_for(pd.Timestamp(date))).items()}
    k = shrink_factor()
    for r in res.itertuples():
        print(f"\n{abbr.get(r.team_id, r.team_id)}: {r.rating_before:+.2f} -> {r.rating_after:+.2f}  "
              f"roster change {r.pred_change:+.2f} pts/100, "
              f"expected real change {k * r.pred_change:+.2f} (x{k:.2f}, from backtest)")
        rot = r.rotation_after.sort_values("proj_min", ascending=False)
        print(rot[rot.proj_min > 0][["name", "proj_min", "rapm"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
