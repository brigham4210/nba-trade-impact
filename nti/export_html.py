"""Build a standalone HTML file of the trade UI (no server, no Python needed to open it).

    .venv/bin/python -m nti.export_html                     # snapshot as of today -> trade_ui.html
    .venv/bin/python -m nti.export_html --date 2026-02-05   # what the model would have said that day
    .venv/bin/python -m nti.export_html --check 200         # also compare 200 random trades with Python

The file embeds a data snapshot (players, ratings, each team's rotation, shrink factor) and a
JavaScript copy of the simulator (nti/web/local_model.js). It is frozen at its date: run this
again (after pull_data.py --refresh) to include newer games.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd

from nti import app
from nti import simulate as sim

ROOT = Path(__file__).resolve().parent.parent
WEB = Path(__file__).resolve().parent / "web"


def snapshot(date: pd.Timestamp) -> dict:
    logs = app._season_logs(date)
    plist = app.players(date)
    teams_by_player = logs.groupby("PLAYER_ID").TEAM_ABBREVIATION.unique()
    for p in plist:
        p["teams"] = sorted(teams_by_player.get(p["id"], []))
    abbr = logs.sort_values("GAME_DATE").drop_duplicates("TEAM_ID", keep="last")[["TEAM_ID", "TEAM_ABBREVIATION", "TEAM_NAME"]]
    rotations = {}
    for r in abbr.itertuples():
        a = sim.rotation(int(r.TEAM_ID), date, healthy=False)
        h = sim.rotation(int(r.TEAM_ID), date, healthy=True)
        hm = dict(zip(h.player_id, h.exp_min)) if len(h) else {}
        rotations[r.TEAM_ABBREVIATION] = [
            {"id": int(x.player_id), "name": x.name, "injured": bool(x.injured), "exp_min": float(x.exp_min),
             "exp_min_healthy": float(hm.get(x.player_id, x.exp_min))} for x in a.itertuples()]
    return {
        "date": str(date.date()), "made": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "season": sim.season_for(date), "latest_game": str(logs.GAME_DATE.max().date()),
        "shrink_factor": sim.shrink_factor(),
        "teams": [{"id": int(r.TEAM_ID), "abbr": r.TEAM_ABBREVIATION, "name": r.TEAM_NAME}
                  for r in abbr.sort_values("TEAM_ABBREVIATION").itertuples()],
        "players": plist, "ratings": _ratings_full(date), "rotations": rotations,
        "constants": {"TEAM_MIN": sim.TEAM_MIN, "MAX_MIN": sim.MAX_MIN, "REPLACEMENT": sim.REPLACEMENT,
                      "REPLACEMENT_ID": sim.REPLACEMENT_ID, "ROTATION_GAMES": sim.ROTATION_GAMES},
    }


def _ratings_full(date: pd.Timestamp) -> list[dict]:
    """Like nti.app.ratings, but at full precision so team numbers match Python exactly."""
    rows = app.ratings(date)
    full = app._detail(str(date.date())).set_index("player_id")
    for r in rows:
        f = full.loc[r["id"]]
        r.update(off=round(float(f.o_rapm), 6), **{"def": round(float(f.d_rapm), 6)}, total=round(float(f.rapm), 6))
    return rows


def build(snap: dict, out: Path) -> Path:
    page = (WEB / "index.html").read_text()
    data = json.dumps(snap, separators=(",", ":")).replace("</", "<\\/")
    inject = (f"<script>window.SNAPSHOT={data};</script>\n"
              f"<script>\n{(WEB / 'local_model.js').read_text()}\n</script>\n<script>")
    marker = "<script>\n'use strict';"
    assert page.count(marker) == 1, "index.html changed: cannot find the main script"
    page = page.replace(marker, inject + "\n'use strict';", 1)
    page = page.replace("<title>NBA Trade Impact</title>", f"<title>NBA Trade Impact ({snap['date']})</title>", 1)
    out.write_text(page, encoding="utf-8")
    return out


def check(snap: dict, date: pd.Timestamp, n: int, seed: int = 7) -> None:
    """Random trades through Python (nti.app.simulate) and JavaScript (Node); compare."""
    rng = random.Random(seed)
    teams = [t["abbr"] for t in snap["teams"]]
    by_team = {t: [p for p in snap["players"] if p["team"] == t] for t in teams}
    cases = []
    for _ in range(n):
        k = rng.choice([2, 2, 2, 3])
        ts = rng.sample(teams, k)
        moves = []
        for i, t in enumerate(ts):
            for p in rng.sample(by_team[t], min(len(by_team[t]), rng.choice([1, 1, 2]))):
                moves.append({"player_id": p["id"], "from": t, "to": ts[(i + 1) % k]})
        cases.append({"date": snap["date"], "healthy": rng.random() < 0.4, "moves": moves})
    py = [app.simulate(c) for c in cases]
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "snap.json").write_text(json.dumps(snap))
        (Path(d) / "cases.json").write_text(json.dumps(cases))
        js = subprocess.run(["node", "-e", f"""
            const {{makeModel}} = require({json.dumps(str(WEB / 'local_model.js'))});
            const fs = require('fs');
            const m = makeModel(JSON.parse(fs.readFileSync({json.dumps(d + '/snap.json')})));
            const cases = JSON.parse(fs.readFileSync({json.dumps(d + '/cases.json')}));
            process.stdout.write(JSON.stringify(cases.map(c => m.simulate(c))));
        """], capture_output=True, text=True, check=True)
    js = json.loads(js.stdout)
    worst, mismatched = 0.0, 0
    close = lambda x, y, tol: all(abs(u - v) <= tol for u, v in zip(x, y))  # last-digit rounding differs
    for a, b in zip(py, js):
        ta = {t["abbr"]: t for t in a["teams"]}
        tb = {t["abbr"]: t for t in b["teams"]}
        ok = ta.keys() == tb.keys() and sorted(a["warnings"]) == sorted(b["warnings"])
        for k in ta:
            if k not in tb:
                continue
            for f in ("before", "after", "roster_change", "expected_change"):
                worst = max(worst, abs(ta[k][f] - tb[k][f]))
            ra = {r["id"]: (r["min"], r["min_before"], r["rating"]) for r in ta[k]["rotation"]}
            rb = {r["id"]: (r["min"], r["min_before"], r["rating"]) for r in tb[k]["rotation"]}
            ok = ok and ra.keys() == rb.keys() and all(close(ra[i], rb[i], 0.11) for i in ra)
        mismatched += not ok
    print(f"checked {n} random trades: largest difference in any team number {worst:.3f} (0.01 = rounding), "
          f"trades with different rotations or warnings: {mismatched}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default="today")
    ap.add_argument("--out", default=str(ROOT / "trade_ui.html"))
    ap.add_argument("--check", type=int, default=0, metavar="N")
    a = ap.parse_args()
    date = app._date(a.date)
    snap = snapshot(date)
    out = build(snap, Path(a.out))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB), data through {snap['latest_game']}")
    if a.check:
        check(snap, date, a.check)


if __name__ == "__main__":
    main()
