"""Regularized adjusted plus-minus (NTI-006).

Each stint gives two observations: home offense vs away defense, and the reverse.
Target is points per 100 possessions (minus league average), weighted by possessions.
Each player has an offensive column (+1 when on offense) and a defensive column
(+1 when on defense). A home-court column absorbs home advantage. Ridge shrinks
low-minute players toward average.

Ratings for a date use only stints before that date. Older games count less:
weight halves every HALF_LIFE_DAYS.

Usage:
    .venv/bin/python -m nti.rapm --cv 2024-25 2025-26             # choose the ridge penalty
    .venv/bin/python -m nti.rapm --as-of 2026-12-08 --top 20        # ratings as of a date
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"

ALPHA = 3000.0           # ridge penalty; set from --cv
HALF_LIFE_DAYS = 365.0   # weight of a game halves every this many days
LOOKBACK_DAYS = 3 * 365  # ignore stints older than this


@lru_cache(maxsize=1)
def all_stints() -> pd.DataFrame:
    parts = []
    for f in sorted(PROC.glob("stints_*.parquet")):
        season = f.stem.split("_")[1]
        st = pd.read_parquet(f)
        dates = pd.read_parquet(RAW / season / "team_game_logs.parquet", columns=["GAME_ID", "GAME_DATE"])
        dates = dates.drop_duplicates("GAME_ID").set_index(dates.drop_duplicates("GAME_ID").GAME_ID.astype(str)).GAME_DATE
        st["date"] = pd.to_datetime(st.game_id.map(dates))
        parts.append(st)
    st = pd.concat(parts, ignore_index=True)
    full = st[[f"{s}{i}" for s in "ha" for i in range(1, 6)]].notna().all(axis=1)  # a few stints have only 4 known players
    st = st[full & (st.poss > 0)].reset_index(drop=True)
    for c in [f"{s}{i}" for s in "ha" for i in range(1, 6)]:
        st[c] = st[c].astype(int)
    return st


def design(st: pd.DataFrame, players: pd.Index) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Rows: 2 per stint. Columns: [offense per player | defense per player | home]."""
    n, P = len(st), len(players)
    H = np.column_stack([players.get_indexer(st[f"h{i}"]) for i in range(1, 6)])
    A = np.column_stack([players.get_indexer(st[f"a{i}"]) for i in range(1, 6)])
    rows = np.repeat(np.arange(2 * n), 10)
    # row 2k: home on offense; row 2k+1: away on offense
    cols = np.empty((2 * n, 10), dtype=int)
    cols[0::2] = np.hstack([H, A + P])
    cols[1::2] = np.hstack([A, H + P])
    X = sparse.csr_matrix((np.ones(rows.size), (rows, cols.reshape(-1))), shape=(2 * n, 2 * P + 1))
    home = np.zeros(2 * n)
    home[0::2] = 1
    X = sparse.hstack([X[:, : 2 * P], sparse.csr_matrix(home).T]).tocsr()
    pts = np.empty(2 * n)
    pts[0::2], pts[1::2] = st.h_pts.to_numpy(), st.a_pts.to_numpy()
    poss = np.repeat(st.poss.to_numpy(), 2)
    y = 100 * pts / poss
    groups = np.repeat(st.game_id.to_numpy(), 2)
    return X, y, poss, groups


def window(as_of, lookback_days: float = LOOKBACK_DAYS) -> pd.DataFrame:
    st = all_stints()
    as_of = pd.Timestamp(as_of)
    return st[(st.date < as_of) & (st.date >= as_of - pd.Timedelta(days=lookback_days))]


BOX_STATS = ["PTS", "FGA", "FTA", "FG3M", "FG3A", "OREB", "DREB", "AST", "STL", "BLK", "TOV", "PF"]
PRIOR_MIN_POSS = 2000     # players used to learn the box-score -> rating map
PRIOR_CLIP = (-6.0, 8.0)
SHRINK_MIN = 300.0        # minutes of league-average stats blended into each player's rates


@lru_cache(maxsize=1)
def all_logs() -> pd.DataFrame:
    parts = []
    for f in sorted(RAW.glob("*/player_game_logs.parquet")):
        d = pd.read_parquet(f, columns=["PLAYER_ID", "GAME_DATE", "MIN"] + BOX_STATS)
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d["GAME_DATE"] = pd.to_datetime(d.GAME_DATE)
    return d[d.MIN > 0]


def box_features(as_of, half_life: float = HALF_LIFE_DAYS, lookback_days: float = LOOKBACK_DAYS) -> pd.DataFrame:
    """Time-weighted per-36 box-score rates and minutes per game, from games before `as_of`."""
    as_of = pd.Timestamp(as_of)
    lg = all_logs()
    lg = lg[(lg.GAME_DATE < as_of) & (lg.GAME_DATE >= as_of - pd.Timedelta(days=lookback_days))]
    w = 0.5 ** ((as_of - lg.GAME_DATE).dt.days / half_life)
    agg = lg[BOX_STATS + ["MIN"]].mul(w, axis=0).assign(PLAYER_ID=lg.PLAYER_ID, w=w).groupby("PLAYER_ID").sum()
    # Shrink rates toward league average until a player has a few hundred minutes:
    # per-36 numbers from 20 minutes are mostly noise.
    league = agg[BOX_STATS].sum() / agg.MIN.sum()
    feats = (agg[BOX_STATS] + SHRINK_MIN * league).div(agg.MIN + SHRINK_MIN, axis=0) * 36
    feats["MPG"] = agg.MIN / agg.w
    return feats


def _prior(base: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    """Learn box-score -> (o_rapm, d_rapm) on well-measured players; predict for everyone."""
    from sklearn.linear_model import LinearRegression
    d = base.join(feats, on="player_id", how="inner")
    train = d[d.off_poss >= PRIOR_MIN_POSS]
    cols = BOX_STATS + ["MPG"]
    out = pd.DataFrame(index=base.player_id)
    for target in ("o_rapm", "d_rapm"):
        lr = LinearRegression().fit(train[cols], train[target], sample_weight=train.off_poss)
        pred = pd.Series(lr.predict(d[cols]), index=d.player_id).clip(*[c / 2 for c in PRIOR_CLIP])
        out[target] = pred
    return out.fillna(0.0)


def fit(as_of, alpha: float = ALPHA, half_life: float = HALF_LIFE_DAYS, prior: bool = True) -> pd.DataFrame:
    """Player ratings using only games before `as_of`.

    prior=True: ridge shrinks each player toward a box-score estimate instead of toward
    average. The box-score map is learned from plain RAPM of players with PRIOR_MIN_POSS+
    possessions in the same window, so no later data is used.
    """
    st = window(as_of)
    if st.empty:
        raise ValueError(f"no stints before {as_of}")
    players = pd.Index(np.unique(st[[f"{s}{i}" for s in "ha" for i in range(1, 6)]].to_numpy()))
    X, y, poss, _ = design(st, players)
    age = (pd.Timestamp(as_of) - st.date).dt.days.to_numpy()
    w = poss * np.repeat(0.5 ** (age / half_life), 2)
    mean = np.average(y, weights=w)
    P = len(players)
    on = np.asarray(X[:, :P].multiply(poss[:, None]).sum(axis=0)).ravel()  # offensive possessions on the floor

    def ridge(target):
        m = Ridge(alpha=alpha, fit_intercept=False, solver="sparse_cg", max_iter=2000, tol=1e-6)
        m.fit(X, target, sample_weight=w)
        return m.coef_

    coef = ridge(y - mean)
    b0 = np.zeros(X.shape[1])
    if prior:
        base = pd.DataFrame({"player_id": players.astype(int), "o_rapm": coef[:P], "d_rapm": -coef[P:2 * P], "off_poss": on})
        pr = _prior(base, box_features(as_of, half_life)).reindex(players.astype(int)).fillna(0.0)
        b0[:P] = pr.o_rapm.to_numpy()
        b0[P:2 * P] = -pr.d_rapm.to_numpy()
        coef = b0 + ridge(y - mean - X @ b0)
    out = pd.DataFrame({"player_id": players.astype(int), "o_rapm": coef[:P], "d_rapm": -coef[P:2 * P],
                        "off_poss": on, "prior": b0[:P] - b0[P:2 * P]})
    # Center so the possession-weighted average player is 0 (ratings are vs league average).
    shift_o = np.average(out.o_rapm, weights=out.off_poss)
    shift_d = np.average(out.d_rapm, weights=out.off_poss)
    out["o_rapm"] -= shift_o
    out["d_rapm"] -= shift_d
    out["rapm"] = out.o_rapm + out.d_rapm
    out.attrs.update(as_of=str(pd.Timestamp(as_of).date()), alpha=alpha, home_adv=float(coef[-1]),
                     league_ortg=mean + 5 * (shift_o - shift_d), prior=prior)
    return out.sort_values("rapm", ascending=False, ignore_index=True)


def cv(seasons: list[str], alphas=(250, 500, 1000, 2000, 3000, 5000, 10000, 20000), folds: int = 5) -> pd.DataFrame:
    """Pick the ridge penalty by holding out whole games."""
    st = all_stints()
    st = st[st.season.isin(seasons)]
    players = pd.Index(np.unique(st[[f"{s}{i}" for s in "ha" for i in range(1, 6)]].to_numpy()))
    X, y, w, groups = design(st, players)
    mean = np.average(y, weights=w)
    res = []
    for a in alphas:
        errs = []
        for tr, te in GroupKFold(folds).split(X, y, groups):
            m = Ridge(alpha=a, fit_intercept=False, solver="sparse_cg", max_iter=2000, tol=1e-6)
            m.fit(X[tr], y[tr] - mean, sample_weight=w[tr])
            pred = X[te] @ m.coef_ + mean
            errs.append(np.average((y[te] - pred) ** 2, weights=w[te]))
        res.append({"alpha": a, "weighted_mse": float(np.mean(errs))})
    base = np.average((y - mean) ** 2, weights=w)
    out = pd.DataFrame(res)
    out["vs_average"] = out.weighted_mse / base
    return out


def names() -> pd.Series:
    parts = [pd.read_parquet(f, columns=["PLAYER_ID", "PLAYER_NAME"]) for f in RAW.glob("*/player_game_logs.parquet")]
    return pd.concat(parts).drop_duplicates("PLAYER_ID", keep="last").set_index("PLAYER_ID").PLAYER_NAME


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", nargs="*", metavar="SEASON")
    ap.add_argument("--as-of")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--top", type=int, default=0)
    ap.add_argument("--min-poss", type=float, default=3000)
    a = ap.parse_args()
    if a.cv:
        print(cv(a.cv).to_string(index=False))
    if a.as_of:
        r = fit(a.as_of, a.alpha)
        MODELS.mkdir(exist_ok=True)
        r.to_parquet(MODELS / f"rapm_{r.attrs['as_of']}.parquet", index=False)
        print(f"as of {r.attrs['as_of']}: {len(r)} players, home advantage {r.attrs['home_adv']:+.2f} pts/100")
        if a.top:
            r["name"] = r.player_id.map(names())
            q = r[r.off_poss >= a.min_poss]
            print(q.head(a.top)[["name", "o_rapm", "d_rapm", "rapm", "off_poss"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
