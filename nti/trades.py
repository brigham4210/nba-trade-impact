"""Trade history from Basketball Reference transaction pages (NTI-007).

Reads data/raw/transactions/NBA_<year>_transactions.html (year = season end year),
keeps trades made during the regular season, matches players to nba_api IDs, and
keeps moves where the player played for the old team before the trade and the new
team after it.

Outputs:
    data/processed/trades.parquet        one row per trade
    data/processed/trade_moves.parquet   one row per player moved (all moves, with a 'qualifies' flag)

Usage:
    .venv/bin/python -m nti.trades
"""

from __future__ import annotations

import html
import re
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
FIRST_BACKTEST_SEASON = "2012-13"

BREF_TO_NBA = {"BRK": "BKN", "CHO": "CHA", "PHO": "PHX"}
DAY_RE = re.compile(r"<li><span>([A-Z][a-z]+ \d{1,2}, \d{4})</span>(.*?)</li>", re.S)
P_RE = re.compile(r"<p>(.*?)</p>", re.S)
TEAM_RE = re.compile(r'<a data-attr-(from|to)="([A-Z]{3})"[^>]*>')
PLAYER_RE = re.compile(r'<a href="/players/\w/(\w+)\.html">([^<]+)</a>')
SUFFIX_RE = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b")


def season_of(year: int) -> str:
    return f"{year - 1}-{str(year)[-2:]}"


# Basketball Reference name -> name used in NBA stats (normalized form).
ALIASES = {"enes kanter": "enes freedom", "sviatoslav mykhailiuk": "svi mykhailiuk",
           "juan hernangomez": "juancho hernangomez", "wesley iwundu": "wes iwundu", "mohamed bamba": "mo bamba"}


def norm(name: str) -> str:
    s = html.unescape(name).replace("ı", "i").replace("ß", "ss")
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    s = re.sub(r"[^a-z ]", "", s.lower().replace("-", " "))
    s = " ".join(SUFFIX_RE.sub("", s).split())
    return ALIASES.get(s, s)


def parse_clause(text: str) -> list[dict]:
    """One 'X traded A to Y for B' clause -> list of player moves."""
    teams = list(TEAM_RE.finditer(text))
    src = next((m for m in teams if m[1] == "from"), None)
    dst = next((m for m in teams if m[1] == "to"), None)
    if not src or not dst:
        return []
    for_at = text.find(" for ", dst.end())
    moves = []
    for m in PLAYER_RE.finditer(text):
        if m.start() < dst.start():
            moves.append({"bref_id": m[1], "name": html.unescape(m[2]), "from": src[2], "to": dst[2]})
        elif for_at >= 0 and m.start() > for_at:
            moves.append({"bref_id": m[1], "name": html.unescape(m[2]), "from": dst[2], "to": src[2]})
    return moves


def parse_page(path: Path) -> list[dict]:
    year = int(re.search(r"NBA_(\d{4})_", path.name)[1])
    trades = []
    for day in DAY_RE.finditer(path.read_text(encoding="utf-8")):
        date = pd.to_datetime(day[1])
        for p in P_RE.finditer(day[2]):
            # Drop draft-pick notes like "(Jonathan Mogbo was later selected)": they link players who were not traded.
            text = re.sub(r"\([^()]*was later selected\)", "", p[1])
            if " traded " not in text:
                continue
            clauses = text.split(";") if text.startswith("In a ") else [text]
            moves = [m for c in clauses for m in parse_clause(c)]
            teams = sorted({t for m in TEAM_RE.finditer(text) for t in [m[2]]})
            plain = re.sub(r"<[^>]+>", "", text)
            trades.append({"season": season_of(year), "date": date, "teams": teams, "moves": moves,
                           "text": " ".join(html.unescape(plain).split())})
    return trades


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, moves = [], []
    for path in sorted((RAW / "transactions").glob("NBA_*_transactions.html")):
        season = season_of(int(re.search(r"NBA_(\d{4})_", path.name)[1]))
        logs_path = RAW / season / "player_game_logs.parquet"
        if not logs_path.exists():
            continue
        logs = pd.read_parquet(logs_path)
        logs["GAME_DATE"] = pd.to_datetime(logs.GAME_DATE)
        logs["key"] = logs.PLAYER_NAME.map(norm)
        abbr_to_id = logs.groupby("TEAM_ABBREVIATION").TEAM_ID.first().to_dict()
        first_day, last_day = logs.GAME_DATE.min(), logs.GAME_DATE.max()

        for t in parse_page(path):
            if not (first_day < t["date"] < last_day):
                continue  # offseason trade
            tid = f"{t['date']:%Y%m%d}-{'-'.join(t['teams'])}"
            rows.append({"trade_id": tid, "season": season, "date": t["date"],
                         "teams": [abbr_to_id.get(BREF_TO_NBA.get(x, x)) for x in t["teams"]],
                         "team_abbrs": [BREF_TO_NBA.get(x, x) for x in t["teams"]], "text": t["text"]})
            for m in t["moves"]:
                fr = abbr_to_id.get(BREF_TO_NBA.get(m["from"], m["from"]))
                to = abbr_to_id.get(BREF_TO_NBA.get(m["to"], m["to"]))
                cand = logs[logs.key == norm(m["name"])]
                ids = cand.PLAYER_ID.unique()
                if len(ids) > 1:  # same name: prefer the one who played for the old team
                    ids = cand[cand.TEAM_ID == fr].PLAYER_ID.unique()
                pid = int(ids[0]) if len(ids) == 1 else None
                p = logs[logs.PLAYER_ID == pid] if pid else logs.iloc[:0]
                before = p[(p.TEAM_ID == fr) & (p.GAME_DATE < t["date"])]
                after = p[(p.TEAM_ID == to) & (p.GAME_DATE > t["date"])]
                moves.append({"trade_id": tid, "season": season, "date": t["date"], "bref_id": m["bref_id"],
                              "player_name": m["name"], "player_id": pid, "from_team": fr, "to_team": to,
                              "games_before": len(before), "min_before": float(before.MIN.mean()) if len(before) else 0.0,
                              "games_after": len(after), "min_after": float(after.MIN.mean()) if len(after) else 0.0})

    trades = pd.DataFrame(rows).drop_duplicates("trade_id")
    mv = pd.DataFrame(moves).drop_duplicates(["trade_id", "bref_id"])
    mv["qualifies"] = (mv.games_before > 0) & (mv.games_after > 0)
    q = mv[mv.qualifies].groupby("trade_id").agg(n_players=("player_id", "size"),
                                                  minutes_moved=("min_before", "sum"))
    trades = trades.join(q, on="trade_id")
    trades["n_players"] = trades.n_players.fillna(0).astype(int)
    trades["minutes_moved"] = trades.minutes_moved.fillna(0.0)
    trades["backtest"] = (trades.season >= FIRST_BACKTEST_SEASON) & (trades.n_players > 0)
    OUT.mkdir(parents=True, exist_ok=True)
    trades.to_parquet(OUT / "trades.parquet", index=False)
    mv.to_parquet(OUT / "trade_moves.parquet", index=False)
    return trades, mv


def main() -> None:
    trades, mv = build()
    bt = trades[trades.backtest]
    print(f"midseason trades parsed: {len(trades)}  (moves: {len(mv)}, player not matched: {int(mv.player_id.isna().sum())})")
    print(f"backtest trades (2012-13 on, at least one player who played for both teams): {len(bt)}")
    print(bt.groupby("season").size().to_string())


if __name__ == "__main__":
    main()
