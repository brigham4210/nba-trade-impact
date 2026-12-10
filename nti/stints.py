"""Build lineup stints from play-by-play (NTI-005).

A stint is a stretch of game time with the same 10 players on the floor.
For each stint we record both lineups, the seconds played, points and
estimated possessions for each side.

Usage:
    .venv/bin/python -m nti.stints 2026-27            # build one season
    .venv/bin/python -m nti.stints 2026-27 --check    # build and validate against box scores
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

CLOCK_RE = re.compile(r"PT(\d+)M([\d.]+)S")
SUB_RE = re.compile(r"^SUB: (.+) FOR (.+)$")
# Events that can be credited to a player who is not on the floor.
OFF_COURT = {"Technical", "Delay Technical", "Double Technical", "Non-Unsportsmanlike Technical"}


def plain(name: str) -> str:
    """Strip accents so 'Dončić' matches 'Doncic'."""
    return "".join(c for c in unicodedata.normalize("NFKD", name or "") if not unicodedata.combining(c)).strip()


def period_start(p: int) -> float:
    return (p - 1) * 720.0 if p <= 4 else 2880.0 + (p - 5) * 300.0


def period_len(p: int) -> float:
    return 720.0 if p <= 4 else 300.0


def elapsed(period: int, clock: str) -> float:
    m = CLOCK_RE.match(clock or "")
    left = int(m[1]) * 60 + float(m[2]) if m else 0.0
    return period_start(period) + period_len(period) - left


class NameResolver:
    """Map the short names in 'SUB: X FOR Y' to player IDs for one team in one game."""

    def __init__(self, pbp_names: dict[str, set[int]], roster: pd.DataFrame):
        self.pbp: dict[str, set[int]] = {}
        for n, ids in pbp_names.items():
            self.pbp.setdefault(plain(n), set()).update(ids)
        self.roster = roster.assign(PLAYER_NAME=roster.PLAYER_NAME.map(plain))  # PLAYER_ID, PLAYER_NAME, MIN

    def __call__(self, name: str) -> int | None:
        name = plain(name)
        ids = self.pbp.get(name)
        if ids and len(ids) == 1:
            return next(iter(ids))
        toks = name.split()
        prefix = [t for t in toks if t.endswith(".") and len(t) <= 5 and t not in ("Jr.", "Sr.")]
        rest = " ".join(t for t in toks if t not in prefix)
        cand = self.roster[self.roster.PLAYER_NAME.str.endswith(" " + rest) | (self.roster.PLAYER_NAME == rest)]
        if prefix and len(cand) > 1:
            p = prefix[0].rstrip(".")
            cand = cand[cand.PLAYER_NAME.str.startswith(p)]
        if len(cand) == 1:
            return int(cand.PLAYER_ID.iloc[0])
        if ids:
            return next(iter(ids))
        # Fallbacks: ignore suffixes ("Butler" vs "Butler III", "Boston Jr." vs "Brandon Boston"),
        # German spellings ("Pöltl" vs "Poeltl"), then any one word that matches a single player.
        key = _bare(rest)
        pb = {_bare(n): v for n, v in self.pbp.items()}
        if key in pb and len(pb[key]) == 1:
            return next(iter(pb[key]))
        bare_roster = self.roster.PLAYER_NAME.map(_bare)
        cand = self.roster[bare_roster.str.endswith(" " + key) | (bare_roster == key)]
        if len(cand) == 1:
            return int(cand.PLAYER_ID.iloc[0])
        # First-name abbreviation without a period: "Mark Morris" = Markieff, "Marc Morris" = Marcus.
        toks = key.split()
        if len(toks) >= 2:
            first, last = toks[0], " ".join(toks[1:])
            cand = self.roster[(bare_roster.str.endswith(" " + last)) &
                               bare_roster.map(lambda n: n.split()[0].startswith(first))]
            if len(cand) == 1:
                return int(cand.PLAYER_ID.iloc[0])
        words = set(toks)
        cand = self.roster[bare_roster.map(lambda n: bool(words & set(n.split())))]
        if len(cand) == 1:
            return int(cand.PLAYER_ID.iloc[0])
        return None


SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
# Surnames in old play-by-play -> surname the NBA uses now (renamed players).
SURNAME_ALIASES = {"kanter": "freedom", "mcclellan": "mac"}
UMLAUTS = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue"})


def _bare(name: str) -> str:
    """Lowercase, umlauts spelled out, accents and suffixes removed."""
    s = plain((name or "").translate(UMLAUTS)).lower().replace(".", "").replace(",", " ")
    return " ".join(SURNAME_ALIASES.get(t, t) for t in s.split() if t not in SUFFIXES)


def _new_side():
    return {"pts": 0, "fga": 0, "oreb": 0, "tov": 0, "fta": 0}


def build_game(pbp: pd.DataFrame, logs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return (stints, diagnostics) for one game."""
    if pbp.empty:
        raise ValueError("empty play-by-play (game not played yet when downloaded)")
    subs = pbp[pbp.actionType == "Substitution"].description.fillna("").str.strip()
    if (subs == "").any():
        raise ValueError(f"{int((subs == '').sum())} substitutions have no description; lineups unknown")
    # Team events (team rebounds, team turnovers) carry the team's ID as personId.
    pbp = pbp.assign(personId=pbp.personId.where(pbp.personId < 1_610_000_000, 0))
    # Rows are roughly chronological, but within one clock second they are not in the
    # order things happened. Sort by game time; within a second, substitutions go last so
    # free throws are credited to the players on the floor when the foul was called (this
    # matches official plus-minus); otherwise by action number.
    pbp = pbp.assign(_t=[elapsed(p, c) for p, c in zip(pbp.period, pbp.clock)],
                     _s=(pbp.actionType == "Substitution").astype(int))
    pbp = (pbp.sort_values(["period", "_t", "_s", "actionNumber"], kind="stable")
              .drop(columns=["_t", "_s"]).reset_index(drop=True))
    gid = str(pbp.gameId.iloc[0])
    loc = pbp[pbp.location.isin(["h", "v"]) & (pbp.teamId > 0)]
    home = int(loc[loc.location == "h"].teamId.mode().iloc[0])
    away = int(loc[loc.location == "v"].teamId.mode().iloc[0])
    side_of = {home: "h", away: "a"}

    rosters = {t: logs[(logs.GAME_ID == gid) & (logs.TEAM_ID == t)][["PLAYER_ID", "PLAYER_NAME", "MIN"]] for t in (home, away)}
    names: dict[int, dict[str, set[int]]] = {home: {}, away: {}}
    for r in pbp[(pbp.personId > 0) & pbp.teamId.isin([home, away])].itertuples():
        names[r.teamId].setdefault(r.playerName, set()).add(int(r.personId))
    resolve = {t: NameResolver(names[t], rosters[t]) for t in (home, away)}

    sh = pd.to_numeric(pbp.scoreHome.replace("", np.nan), errors="coerce").ffill().fillna(0).astype(int).to_numpy()
    sa = pd.to_numeric(pbp.scoreAway.replace("", np.nan), errors="coerce").ffill().fillna(0).astype(int).to_numpy()
    pbp["t"] = [elapsed(p, c) for p, c in zip(pbp.period, pbp.clock)]
    # Points from each scoring event, not from the running score: the running score can
    # briefly go backwards once rows are put in true order.
    is_ft = pbp.actionType == "Free Throw"
    desc = pbp.description.fillna("")
    if desc[is_ft].str.contains(r"\(\d+ PTS\)").any() or not is_ft.any():
        made_ft = is_ft & ~desc.str.startswith("MISS")
    else:
        # Stripped descriptions (e.g. game 0022600265): no "MISS"/"(N PTS)" text, so use the
        # score field, which is filled in only on scoring plays.
        made_ft = is_ft & (pbp.scoreHome.fillna("").str.strip() != "")
    pbp["pts"] = np.where(pbp.actionType == "Made Shot", pbp.shotValue, 0) + made_ft.astype(int)

    diag = {"game_id": gid, "unresolved": 0, "filled": 0, "trimmed": 0}
    stints = []
    prev_end = {home: [], away: []}

    for period, ev in pbp.groupby("period", sort=True):
        # Pass 1: who started the period.
        starters = {home: [], away: []}
        counts = {home: {}, away: {}}
        entered = {home: set(), away: set()}
        sub_in = {}  # row index -> resolved incoming player
        # Use logging order (action number) here: a player who checks in and acts in the same
        # second must not look like he started the period.
        for r in ev.sort_values(["t", "actionNumber"], kind="stable").itertuples():
            if r.teamId not in side_of:
                continue
            t = r.teamId
            if r.actionType == "Substitution":
                m = SUB_RE.match(r.description or "")
                inn = resolve[t](m[1]) if m else None
                if inn is None:
                    diag["unresolved"] += 1
                sub_in[r.Index] = inn
                out = int(r.personId)
                if out > 0 and out not in entered[t] and out not in starters[t]:
                    starters[t].append(out)
                counts[t][out] = counts[t].get(out, 0) + 1
                if inn is not None:
                    entered[t].add(inn)
            elif r.personId > 0 and not (r.actionType == "Foul" and r.subType in OFF_COURT):
                p = int(r.personId)
                counts[t][p] = counts[t].get(p, 0) + 1
                if p not in entered[t] and p not in starters[t]:
                    starters[t].append(p)
        for t in (home, away):
            if len(starters[t]) > 5:
                diag["trimmed"] += 1
                starters[t] = sorted(starters[t], key=lambda p: -counts[t].get(p, 0))[:5]
            if len(starters[t]) < 5:
                diag["filled"] += 1
                # Prefer players on the floor at the end of last period who did nothing this period,
                # then the rest of the roster by minutes played.
                cands = [p for p in prev_end[t] if p not in starters[t] and p not in entered[t]]
                cands += [int(p) for p in rosters[t].sort_values("MIN", ascending=False).PLAYER_ID
                          if int(p) not in starters[t] and int(p) not in entered[t] and int(p) not in cands]
                starters[t] += cands[: 5 - len(starters[t])]

        # Pass 2: walk the period and cut a stint at every substitution.
        on = {t: list(starters[t]) for t in (home, away)}
        t0 = period_start(period)
        stats = {"h": _new_side(), "a": _new_side()}
        last_miss_team = None

        def close(t_end):
            nonlocal stats, t0
            secs = t_end - t0
            if secs > 0 or stats["h"]["pts"] or stats["a"]["pts"]:
                row = {"game_id": gid, "period": period, "start": t0, "end": t_end, "seconds": secs,
                       "home_team": home, "away_team": away}
                for i, p in enumerate(sorted(on[home])[:5]):
                    row[f"h{i+1}"] = p
                for i, p in enumerate(sorted(on[away])[:5]):
                    row[f"a{i+1}"] = p
                for s in ("h", "a"):
                    for k, v in stats[s].items():
                        row[f"{s}_{k}"] = v
                stints.append(row)
            stats = {"h": _new_side(), "a": _new_side()}
            t0 = t_end

        for r in ev.itertuples():
            s = side_of.get(r.teamId)
            at = r.actionType
            if s is not None:
                stats[s]["pts"] += int(r.pts)
            if at == "Substitution":
                inn = sub_in[r.Index]
                if s is None:
                    continue
                if r.t > t0:
                    close(r.t)
                out = int(r.personId)
                lineup = on[r.teamId]
                if out in lineup:
                    lineup.remove(out)
                if inn is not None and inn not in lineup:
                    lineup.append(inn)
                continue
            if s is None:
                continue
            if at in ("Made Shot", "Missed Shot"):
                stats[s]["fga"] += 1
                last_miss_team = s if at == "Missed Shot" else None
            elif at == "Free Throw":
                if "Technical" not in (r.subType or ""):
                    stats[s]["fta"] += 1
                last_miss_team = s if (r.description or "").startswith("MISS") else None
            elif at == "Rebound":
                if last_miss_team == s:
                    stats[s]["oreb"] += 1
                last_miss_team = None
            elif at == "Turnover":
                stats[s]["tov"] += 1
        close(period_start(period) + period_len(period))
        prev_end = {t: list(on[t]) for t in (home, away)}

    df = pd.DataFrame(stints)
    for s in ("h", "a"):
        df[f"{s}_poss"] = df[f"{s}_fga"] - df[f"{s}_oreb"] + df[f"{s}_tov"] + 0.44 * df[f"{s}_fta"]
    df["poss"] = (df.h_poss + df.a_poss) / 2
    diag["final_home"], diag["final_away"] = int(sh.max()), int(sa.max())
    diag["stint_home"], diag["stint_away"] = int(df.h_pts.sum()), int(df.a_pts.sum())
    return df, diag


def _build_one(args):
    path, logs = args
    try:
        return build_game(pd.read_parquet(path), logs)
    except Exception as exc:  # keep going; report at the end
        return None, {"game_id": Path(path).stem, "error": repr(exc)}


def build_season(season: str, workers: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    logs = pd.read_parquet(RAW / season / "player_game_logs.parquet")
    logs["GAME_ID"] = logs.GAME_ID.astype(str)
    files = sorted((RAW / "pbp" / season).glob("*.parquet"))
    jobs = [(f, logs[logs.GAME_ID == f.stem]) for f in files]
    with ProcessPoolExecutor(workers) as ex:
        results = list(ex.map(_build_one, jobs, chunksize=8))
    stints = pd.concat([r[0] for r in results if r[0] is not None], ignore_index=True)
    stints.insert(0, "season", season)
    diags = pd.DataFrame([r[1] for r in results])
    OUT.mkdir(parents=True, exist_ok=True)
    stints.to_parquet(OUT / f"stints_{season}.parquet", index=False)
    return stints, diags


def player_game_totals(stints: pd.DataFrame) -> pd.DataFrame:
    """Seconds and plus-minus per player per game, from stints."""
    parts = []
    for s, opp, team in (("h", "a", "home_team"), ("a", "h", "away_team")):
        for i in range(1, 6):
            d = stints[["game_id", team, f"{s}{i}", "seconds", f"{s}_pts", f"{opp}_pts"]].copy()
            d.columns = ["game_id", "team_id", "player_id", "seconds", "pts_for", "pts_against"]
            parts.append(d)
    d = pd.concat(parts)
    g = d.groupby(["game_id", "team_id", "player_id"], as_index=False)[["seconds", "pts_for", "pts_against"]].sum()
    g["pm"] = g.pts_for - g.pts_against
    return g


def check(season: str, stints: pd.DataFrame, diags: pd.DataFrame) -> None:
    logs = pd.read_parquet(RAW / season / "player_game_logs.parquet")
    logs["GAME_ID"] = logs.GAME_ID.astype(str)
    logs = logs[logs.GAME_ID.isin(stints.game_id.unique())]  # only games we have play-by-play for
    errs = diags[diags.get("error").notna()] if "error" in diags else diags.iloc[:0]
    ok = diags.dropna(subset=["final_home"])
    score_ok = ((ok.final_home == ok.stint_home) & (ok.final_away == ok.stint_away)).mean()
    tot = player_game_totals(stints)
    m = logs.merge(tot, left_on=["GAME_ID", "PLAYER_ID"], right_on=["game_id", "player_id"], how="left")
    m["seconds"] = m.seconds.fillna(0)
    m["pm"] = m.pm.fillna(0)
    played = m[m.MIN > 0]
    min_err = (played.seconds / 60 - played.MIN).abs()
    pm_ok = (played.pm == played.PLUS_MINUS).mean()
    print(f"\n{season}: {len(ok)} games, {len(stints):,} stints, {len(errs)} games failed")
    print(f"  final score matches stint points: {score_ok:.1%}")
    print(f"  player minutes within 1 min of box score: {(min_err <= 1).mean():.1%}  (target 95%)")
    print(f"  player plus-minus exactly matches box score: {pm_ok:.1%}")
    print(f"  period lineups filled in: {int(ok.filled.sum())}, trimmed: {int(ok.trimmed.sum())}, "
          f"unresolved sub names: {int(ok.unresolved.sum())}")
    if len(errs):
        print("  failed:", errs.game_id.tolist()[:10])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("seasons", nargs="+")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    for season in a.seasons:
        stints, diags = build_season(season, a.workers)
        if a.check:
            check(season, stints, diags)


if __name__ == "__main__":
    main()
