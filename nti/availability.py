"""Player availability from game logs (NTI-012).

A player is on a team from his first game for it to his last. Inside that span,
any team game he did not play in counts as a miss. After his last game for a team,
he is out until he next plays for anyone (or the season ends), unless he next
appears for a different team (traded or released), in which case the gap ends at
the move. Five or more straight misses is flagged as an injury.

Usage:
    .venv/bin/python -m nti.availability 2025-26 2026-27     # build seasons
    .venv/bin/python -m nti.availability --all               # every season in data/raw
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
INJURY_STREAK = 5
ROTATION_MIN = 12.0     # average minutes over recent games to count as a rotation player
ROTATION_WINDOW = 10


def build_season(season: str) -> pd.DataFrame:
    logs = pd.read_parquet(RAW / season / "player_game_logs.parquet")
    team_games = pd.read_parquet(RAW / season / "team_game_logs.parquet")
    for d in (logs, team_games):
        d["GAME_ID"] = d.GAME_ID.astype(str)
        d["GAME_DATE"] = pd.to_datetime(d.GAME_DATE)
    tg = team_games[["TEAM_ID", "GAME_ID", "GAME_DATE"]].sort_values(["TEAM_ID", "GAME_DATE"])
    played = logs[["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "GAME_ID", "GAME_DATE", "MIN"]]

    rows = []
    for pid, g in played.sort_values("GAME_DATE").groupby("PLAYER_ID"):
        name = g.PLAYER_NAME.iloc[-1]
        # consecutive runs with the same team
        run_id = (g.TEAM_ID != g.TEAM_ID.shift()).cumsum()
        runs = list(g.groupby(run_id))
        for i, (_, r) in enumerate(runs):
            team = int(r.TEAM_ID.iloc[0])
            start = r.GAME_DATE.min()
            next_run = runs[i + 1][1] if i + 1 < len(runs) else None
            if next_run is None:
                end = tg.GAME_DATE.max()  # out until season end if he never plays again
            else:
                end = r.GAME_DATE.max()   # moved to another team: span ends at his last game here
            sched = tg[(tg.TEAM_ID == team) & (tg.GAME_DATE >= start) & (tg.GAME_DATE <= end)]
            mins = r.set_index("GAME_ID").MIN
            s = sched.assign(PLAYER_ID=pid, PLAYER_NAME=name,
                             MIN=sched.GAME_ID.map(mins).fillna(0.0))
            s["played"] = s.GAME_ID.isin(mins.index)
            rows.append(s)
    av = pd.concat(rows, ignore_index=True).sort_values(["PLAYER_ID", "TEAM_ID", "GAME_DATE"])

    # length of each absence run, and position within it
    key = ["PLAYER_ID", "TEAM_ID"]
    brk = (av.played != av.groupby(key).played.shift()).cumsum()
    av["absence_len"] = av.groupby(brk).played.transform("size").where(~av.played, 0)
    av["injury"] = (~av.played) & (av.absence_len >= INJURY_STREAK)
    # absence runs at the end of the season with no return
    last_played = av[av.played].groupby(key).GAME_DATE.max().rename("last_played")
    av = av.join(last_played, on=key)
    av["no_return"] = (~av.played) & (av.GAME_DATE > av.last_played)
    av = av.drop(columns="last_played")
    av.insert(0, "season", season)
    OUT.mkdir(parents=True, exist_ok=True)
    av.to_parquet(OUT / f"availability_{season}.parquet", index=False)
    return av


def load(seasons: list[str] | None = None) -> pd.DataFrame:
    files = sorted(OUT.glob("availability_*.parquet"))
    if seasons:
        files = [f for f in files if f.stem.split("_")[1] in seasons]
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def team_status(av: pd.DataFrame, team_id: int, date: str | pd.Timestamp) -> pd.DataFrame:
    """Rotation players for a team as of a date, and whether each is available.

    Rotation: averaged ROTATION_MIN+ minutes over his last ROTATION_WINDOW games played
    for the team before the date. Status comes from the team's most recent game before
    the date: 'out' if he missed it, with the length of the absence so far.
    """
    date = pd.Timestamp(date)
    t = av[(av.TEAM_ID == team_id) & (av.GAME_DATE < date)]
    if t.empty:
        return pd.DataFrame(columns=["PLAYER_ID", "PLAYER_NAME", "avg_min", "status", "missed_in_row"])
    last_game = t.GAME_DATE.max()
    out = []
    for pid, g in t.groupby("PLAYER_ID"):
        recent = g[g.played].tail(ROTATION_WINDOW)
        if recent.empty or recent.MIN.mean() < ROTATION_MIN:
            continue
        last = g[g.GAME_DATE == last_game]
        if last.empty:
            continue  # no longer on the team
        tail = g.played.iloc[::-1]
        missed = int((~tail).cumprod().sum())
        out.append({"PLAYER_ID": pid, "PLAYER_NAME": g.PLAYER_NAME.iloc[-1], "avg_min": round(recent.MIN.mean(), 1),
                    "status": "available" if last.played.iloc[0] else "out", "missed_in_row": missed})
    return pd.DataFrame(out).sort_values("avg_min", ascending=False, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("seasons", nargs="*")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    seasons = sorted(p.name for p in RAW.iterdir() if p.is_dir() and p.name[:2] in ("19", "20")) if a.all else a.seasons
    for s in seasons:
        av = build_season(s)
        print(f"{s}: {len(av):,} player-games, {int((~av.played).sum()):,} misses, "
              f"{int(av.injury.sum()):,} in 5+ game absences")


if __name__ == "__main__":
    main()
