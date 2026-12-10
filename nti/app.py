"""Local web UI for the trade model (NTI-017).

    .venv/bin/python -m nti.app            # then open http://localhost:8765
    .venv/bin/python -m nti.app --port 9000

Python serves nti/web/index.html and a small JSON API that calls the model:
    GET  /api/meta                      teams, latest game date, shrink factor
    GET  /api/players?date=YYYY-MM-DD   players this season with their current team
    GET  /api/ratings?date=YYYY-MM-DD   player ratings (offense, defense, total)
    POST /api/simulate                  {"date", "healthy", "moves": [{"player_id", "from", "to"}]}
    POST /api/refresh                   download the newest games and rebuild this season
Only listens on 127.0.0.1.
"""

from __future__ import annotations

import argparse
import json
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

from nti import rapm
from nti import simulate as sim

WEB = Path(__file__).resolve().parent / "web"
LOCK = threading.Lock()  # the model's caches are not thread-safe; run one request at a time


class UserError(Exception):
    """A problem with the request that the page should show as-is."""


def _date(s: str | None) -> pd.Timestamp:
    if not s or s == "today":
        return pd.Timestamp("today").normalize()
    try:
        return pd.Timestamp(s).normalize()
    except ValueError:
        raise UserError(f"Not a date: {s!r}")


def _season_logs(date: pd.Timestamp) -> pd.DataFrame:
    season = sim.season_for(date)
    try:
        _, logs = sim._season(season)
    except FileNotFoundError:
        raise UserError(f"No data for the {season} season.")
    logs = logs[logs.GAME_DATE < date]
    if logs.empty:
        raise UserError(f"No games in the {season} season before {date.date()}.")
    return logs


def meta() -> dict:
    date = _date(None)
    logs = _season_logs(date)
    teams = (logs.sort_values("GAME_DATE").drop_duplicates("TEAM_ID", keep="last")
             [["TEAM_ID", "TEAM_ABBREVIATION", "TEAM_NAME"]].sort_values("TEAM_ABBREVIATION"))
    return {"season": sim.season_for(date), "latest_game": str(logs.GAME_DATE.max().date()),
            "shrink_factor": sim.shrink_factor(),
            "teams": [{"id": int(r.TEAM_ID), "abbr": r.TEAM_ABBREVIATION, "name": r.TEAM_NAME} for r in teams.itertuples()]}


def players(date: pd.Timestamp) -> list[dict]:
    logs = _season_logs(date).sort_values("GAME_DATE")
    last = logs.drop_duplicates("PLAYER_ID", keep="last")
    played = logs.groupby("PLAYER_ID").agg(gp=("GAME_ID", "size"), mpg=("MIN", "mean"))
    last = last.join(played, on="PLAYER_ID")
    return [{"id": int(r.PLAYER_ID), "name": r.PLAYER_NAME, "team": r.TEAM_ABBREVIATION, "team_id": int(r.TEAM_ID),
             "gp": int(r.gp), "mpg": round(float(r.mpg), 1)} for r in last.sort_values("PLAYER_NAME").itertuples()]


def ratings(date: pd.Timestamp) -> list[dict]:
    teams = {p["id"]: p["team"] for p in players(date)}
    names = rapm.names()
    try:
        detail = _detail(str(date.date()))
    except ValueError as exc:
        raise UserError(str(exc))
    out = []
    for row in detail.itertuples():
        if row.player_id not in teams:
            continue  # not in the league this season
        out.append({"id": int(row.player_id), "name": names.get(row.player_id, str(row.player_id)),
                    "team": teams[row.player_id], "off": round(float(row.o_rapm), 2), "def": round(float(row.d_rapm), 2),
                    "total": round(float(row.rapm), 2), "poss": int(row.off_poss)})
    return out


_detail_cache: dict[str, pd.DataFrame] = {}


def _detail(as_of: str) -> pd.DataFrame:
    if as_of not in _detail_cache:
        _detail_cache[as_of] = rapm.fit(as_of)
    return _detail_cache[as_of]


def simulate(body: dict) -> dict:
    date = _date(body.get("date"))
    healthy = bool(body.get("healthy"))
    raw = body.get("moves") or []
    if not raw:
        raise UserError("Add at least one player move.")
    logs = _season_logs(date)
    abbr_to_id = logs.drop_duplicates("TEAM_ABBREVIATION").set_index("TEAM_ABBREVIATION").TEAM_ID.to_dict()
    id_to_abbr = {v: k for k, v in abbr_to_id.items()}
    names = logs.drop_duplicates("PLAYER_ID", keep="last").set_index("PLAYER_ID").PLAYER_NAME.to_dict()
    moves, seen = [], set()
    for m in raw:
        try:
            pid = int(m["player_id"])
        except (KeyError, TypeError, ValueError):
            raise UserError("Pick a player for every move.")
        fr, to = m.get("from"), m.get("to")
        if pid not in names:
            raise UserError(f"Player {pid} has not played this season before {date.date()}.")
        if fr not in abbr_to_id or to not in abbr_to_id:
            raise UserError(f"Pick both teams for {names[pid]}.")
        if fr == to:
            raise UserError(f"{names[pid]}: the old and new team are the same.")
        if pid in seen:
            raise UserError(f"{names[pid]} is in the trade twice.")
        seen.add(pid)
        if not ((logs.PLAYER_ID == pid) & (logs.TEAM_ID == abbr_to_id[fr])).any():
            raise UserError(f"{names[pid]} has not played for {fr} this season.")
        moves.append({"player_id": pid, "from_team": int(abbr_to_id[fr]), "to_team": int(abbr_to_id[to])})

    try:
        ratings_s = sim._ratings(str(date.date()))
    except ValueError as exc:
        raise UserError(str(exc))
    res = sim.simulate(date, moves, ratings_s, healthy=healthy)
    k = sim.shrink_factor()
    warnings = []
    teams_out = []
    for r in res.itertuples():
        before = sim.scale(sim.rotation(r.team_id, date, healthy))
        before_min = dict(zip(before.player_id, before.proj_min))
        incoming = {m["player_id"] for m in moves if m["to_team"] == r.team_id}
        rot = r.rotation_after.sort_values("proj_min", ascending=False)
        for pid in incoming - set(rot.player_id):
            warnings.append(f"{names[pid]} has not played for his old team in its last {sim.ROTATION_GAMES} games, "
                            f"so he is left out of the new rotation.")
        rows = []
        for p in rot.itertuples():
            pid = int(p.player_id)
            injured_new = pid in incoming and bool(p.injured) and p.proj_min <= 0.05
            if injured_new:
                warnings.append(f"{p.name} is currently out (5+ straight games missed), so he gets 0 minutes with "
                                f"his new team. Tick \"Everyone healthy\" to see the trade once he is back.")
            if p.proj_min <= 0.05 and not injured_new:
                continue
            rows.append({"id": pid, "name": p.name, "min": round(float(p.proj_min), 1),
                         "min_before": round(float(before_min.get(pid, 0.0)), 1),
                         "rating": round(float(p.rapm), 2), "new": pid in incoming, "out": injured_new,
                         "replacement": pid == sim.REPLACEMENT_ID})
        leaving = [names[m["player_id"]] for m in moves if m["from_team"] == r.team_id]
        teams_out.append({"abbr": id_to_abbr.get(r.team_id, str(r.team_id)), "before": round(r.rating_before, 2),
                          "after": round(r.rating_after, 2), "roster_change": round(r.pred_change, 2),
                          "expected_change": round(k * r.pred_change, 2), "rotation": rows,
                          "in": [names[p] for p in incoming], "out": leaving})
    teams_out.sort(key=lambda t: -t["expected_change"])
    return {"date": str(date.date()), "healthy": healthy, "shrink_factor": k, "teams": teams_out, "warnings": warnings}


def refresh() -> dict:
    sim.refresh_current()
    _detail_cache.clear()
    return meta()


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)).encode(),
                   "application/json")

    def _api(self, fn, *args) -> None:
        try:
            with LOCK:
                self._json(200, fn(*args))
        except UserError as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:  # show something useful instead of a dead page
            traceback.print_exc()
            self._json(500, {"error": f"Model error: {exc}"})

    def do_GET(self) -> None:
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path in ("/", "/index.html"):
            self._send(200, (WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif u.path == "/api/meta":
            self._api(meta)
        elif u.path == "/api/players":
            self._api(lambda: players(_date(q.get("date"))))
        elif u.path == "/api/ratings":
            self._api(lambda: ratings(_date(q.get("date"))))
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return self._json(400, {"error": "Bad request body."})
        if self.path == "/api/simulate":
            self._api(simulate, body)
        elif self.path == "/api/refresh":
            self._api(refresh)
        else:
            self._send(404, b"not found", "text/plain")

    def log_message(self, fmt, *args) -> None:  # quieter console
        if "/api/" in (args[0] if args else ""):
            super().log_message(fmt, *args)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"Trade model UI: http://localhost:{a.port}   (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
