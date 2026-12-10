"""Backtest the trade simulator on past trades (NTI-009).

For every backtest trade (2012-13 on) with 10+ games on both sides for a team:
  * predicted change: nti.simulate with ratings fit only on games before the trade date
  * actual change:   nti.outcomes (opponent- and home-adjusted net rating, 20 games after vs before)

Reports:
  * MAE of the model vs. a baseline that predicts no change
  * calibration: slope of actual change on predicted change (1.0 = right size, 0 = no signal)
  * breakdown by trade type
Writes models/backtest/results.parquet, summary.md and calibration.png.

Usage:
    .venv/bin/python -m nti.backtest                    # every season with stints
    .venv/bin/python -m nti.backtest --seasons 2025-26
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nti import simulate as sim

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
OUT = ROOT / "models" / "backtest"
STAR = 3.0          # RAPM at or above this counts as a star
DUMP_MIN = 5.0      # a team receiving at most this many minutes per game is dumping


def classify(team: int, moves: list[dict], ratings: pd.Series, rot_min: dict[int, float]) -> str:
    sent = [m for m in moves if m["from_team"] == team]
    got = [m for m in moves if m["to_team"] == team]
    got_min = sum(rot_min.get(m["player_id"], 0.0) for m in got)
    sent_min = sum(rot_min.get(m["player_id"], 0.0) for m in sent)
    stars_in = [m for m in got if ratings.get(m["player_id"], -9) >= STAR]
    stars_out = [m for m in sent if ratings.get(m["player_id"], -9) >= STAR]
    if stars_in and len(sent) >= 2:
        return "consolidation (gets a star for depth)"
    if stars_out and len(got) >= 2:
        return "breakup (sends a star for depth)"
    if sent_min >= 10 and got_min <= DUMP_MIN:
        return "dump (sends rotation minutes, gets little back)"
    if got_min >= 10 and sent_min <= DUMP_MIN:
        return "pickup (adds rotation minutes, sends little)"
    return "swap (rotation players both ways)"


def run(seasons: list[str] | None = None) -> pd.DataFrame:
    outcomes = pd.read_parquet(PROC / "trade_outcomes.parquet")
    outcomes = outcomes[outcomes.enough_games]
    have = {f.stem.split("_")[1] for f in PROC.glob("stints_*.parquet")}
    if seasons:
        outcomes = outcomes[outcomes.season.isin(seasons)]
    skipped = sorted(set(outcomes.season) - have)
    outcomes = outcomes[outcomes.season.isin(have)]
    rows = []
    for tid, oc in outcomes.groupby("trade_id"):
        try:
            date, moves = sim.moves_for_trade(tid)
        except ValueError:
            continue
        ratings = sim._ratings(str(pd.Timestamp(date).date()))
        res = sim.simulate(date, moves, ratings)
        rot_min = {}
        for t in {m["from_team"] for m in moves}:
            r = sim.scale(sim.rotation(t, pd.Timestamp(date)))
            rot_min.update(dict(zip(r.player_id, r.proj_min)))
        for r in res.itertuples():
            o = oc[oc.team_id == r.team_id]
            if o.empty:
                continue
            rows.append({"trade_id": tid, "season": o.season.iloc[0], "date": date, "team_id": r.team_id,
                         "pred_change": r.pred_change, "actual_change": float(o.change.iloc[0]),
                         "net_before": float(o.net_before.iloc[0]),
                         "type": classify(r.team_id, moves, ratings, rot_min)})
    df = pd.DataFrame(rows)
    df.attrs["skipped_seasons"] = skipped
    return df


def calibration(df: pd.DataFrame) -> tuple[float, float, float]:
    """Slope (with standard error) of actual on predicted, and correlation."""
    x, y = df.pred_change.to_numpy(), df.actual_change.to_numpy()
    if len(df) < 3 or np.var(x) == 0:
        return np.nan, np.nan, np.nan
    b = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    resid = y - (y.mean() + b * (x - x.mean()))
    se = np.sqrt(resid.var(ddof=2) / ((len(x) - 1) * np.var(x, ddof=1)))
    return float(b), float(se), float(np.corrcoef(x, y)[0, 1])


def shrink_factor(df: pd.DataFrame) -> float:
    """Least-squares factor k (no intercept) so that k x predicted best matches actual."""
    x, y = df.pred_change.to_numpy(), df.actual_change.to_numpy()
    return float((x @ y) / (x @ x)) if (x @ x) > 0 else 0.0


def calibrate(df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Leave-one-season-out: each season's predictions are shrunk with a factor fit on the
    other seasons. Returns per-season results and the factor fit on all seasons."""
    df = df.copy()
    rows = []
    for season, g in df.groupby("season"):
        k = shrink_factor(df[df.season != season])
        df.loc[g.index, "calibrated"] = k * g.pred_change
        rows.append({"season": season, "k": k, "n": len(g),
                     "mae_raw": (g.actual_change - g.pred_change).abs().mean(),
                     "mae_cal": (g.actual_change - k * g.pred_change).abs().mean(),
                     "mae_zero": g.actual_change.abs().mean()})
    per = pd.DataFrame(rows)
    per.attrs["calibrated"] = df.calibrated
    return per, shrink_factor(df)


def summarize(df: pd.DataFrame) -> str:
    mae = (df.actual_change - df.pred_change).abs().mean()
    base = df.actual_change.abs().mean()
    b, se, r = calibration(df)
    lines = [f"# Backtest: {df.trade_id.nunique()} trades, {len(df)} team results ({df.season.min()} to {df.season.max()})", "",
             "| | value |", "|---|---|",
             f"| MAE, model | {mae:.2f} pts/100 |",
             f"| MAE, predict no change | {base:.2f} pts/100 |",
             f"| Improvement | {100 * (1 - mae / base):.1f}% |",
             f"| Calibration slope (1 = right size, 0 = no signal) | {b:.2f} ± {se:.2f} |",
             f"| Correlation, predicted vs actual | {r:.2f} |", "",
             "## By trade type", "", "| type | n | mean predicted | mean actual | MAE model | MAE no change |",
             "|---|---|---|---|---|---|"]
    for t, g in df.groupby("type"):
        lines.append(f"| {t} | {len(g)} | {g.pred_change.mean():+.2f} | {g.actual_change.mean():+.2f} | "
                     f"{(g.actual_change - g.pred_change).abs().mean():.2f} | {g.actual_change.abs().mean():.2f} |")
    lines += ["", "## By predicted change (bins)", "", "| predicted | n | mean predicted | mean actual |", "|---|---|---|---|"]
    bins = pd.cut(df.pred_change, [-np.inf, -2, -0.5, 0.5, 2, np.inf])
    for k, g in df.groupby(bins, observed=True):
        lines.append(f"| {k} | {len(g)} | {g.pred_change.mean():+.2f} | {g.actual_change.mean():+.2f} |")
    per, k_all = calibrate(df)
    cal = per.attrs["calibrated"]
    mae_cal = (df.actual_change - cal).abs().mean()
    lines += ["", "## Shrink factor (leave one season out)", "",
              f"Each season's predictions are multiplied by a factor fit on the other seasons "
              f"(range {per.k.min():.2f} to {per.k.max():.2f}). Factor fit on all seasons: **{k_all:.2f}**.", "",
              "| | MAE pts/100 |", "|---|---|",
              f"| raw predictions | {mae:.3f} |", f"| shrunk predictions (out of sample) | {mae_cal:.3f} |",
              f"| predict no change | {base:.3f} |",
              f"| seasons where shrunk beats no change | {(per.mae_cal < per.mae_zero).sum()} of {len(per)} |", "",
              "| season | trades | factor | MAE raw | MAE shrunk | MAE no change |", "|---|---|---|---|---|---|"]
    for r in per.itertuples():
        lines.append(f"| {r.season} | {r.n} | {r.k:.2f} | {r.mae_raw:.2f} | {r.mae_cal:.2f} | {r.mae_zero:.2f} |")
    if df.attrs.get("skipped_seasons"):
        lines += ["", f"Seasons skipped (no stints yet): {', '.join(df.attrs['skipped_seasons'])}"]
    return "\n".join(lines)


def plot(df: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 5))
    ax.scatter(df.pred_change, df.actual_change, s=14, alpha=0.35, color="#1D7FDB", edgecolor="none", label="team result")
    bins = pd.qcut(df.pred_change, min(8, max(2, len(df) // 25)), duplicates="drop")
    g = df.groupby(bins, observed=True)[["pred_change", "actual_change"]].mean()
    ax.plot(g.pred_change, g.actual_change, "o-", color="#16202E", label="bin average")
    lim = max(2.0, df.pred_change.abs().max())
    ax.plot([-lim, lim], [-lim, lim], "--", color="#8792A5", lw=1, label="perfect calibration")
    ax.axhline(0, color="#CDD4DF", lw=0.8)
    ax.axvline(0, color="#CDD4DF", lw=0.8)
    ax.set_xlabel("Predicted change in net rating (pts/100)")
    ax.set_ylabel("Actual change, opponent-adjusted (pts/100)")
    ax.set_title("Trade backtest: predicted vs actual")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", nargs="*")
    a = ap.parse_args()
    df = run(a.seasons)
    if df.empty:
        raise SystemExit("no trades to backtest yet (stints missing for those seasons)")
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "results.parquet", index=False)
    text = summarize(df)
    import json
    _, k_all = calibrate(df)
    (ROOT / "models" / "calibration.json").write_text(json.dumps(
        {"shrink_factor": round(k_all, 4), "trades": int(df.trade_id.nunique()),
         "seasons": f"{df.season.min()} to {df.season.max()}"}, indent=2) + "\n")
    (OUT / "summary.md").write_text(text + "\n")
    plot(df, OUT / "calibration.png")
    print(text)


if __name__ == "__main__":
    main()
