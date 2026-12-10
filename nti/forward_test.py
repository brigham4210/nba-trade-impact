"""Forward test of player ratings: fit at a date, predict the next 60 days of stints.

Compares rating versions without using trades, so it can't overfit the trade backtest.
Score: possession-weighted squared error of points per 100 on each future stint,
relative to predicting league average (lower is better).

Usage:
    .venv/bin/python -m nti.forward_test
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nti import rapm

HORIZON_DAYS = 60
UNSEEN = -2.0  # players with no rating, same rule as the simulator


def score(r: pd.DataFrame, as_of: pd.Timestamp) -> tuple[float, float]:
    st = rapm.all_stints()
    fut = st[(st.date >= as_of) & (st.date < as_of + pd.Timedelta(days=HORIZON_DAYS))]
    o = r.set_index("player_id").o_rapm
    d = r.set_index("player_id").d_rapm
    def side(off, dfn):
        on = sum(fut[f"{off}{i}"].map(o).fillna(UNSEEN / 2).to_numpy() for i in range(1, 6))
        df = sum(fut[f"{dfn}{i}"].map(d).fillna(UNSEEN / 2).to_numpy() for i in range(1, 6))
        return on - df
    home = r.attrs["home_adv"]
    pred = np.concatenate([side("h", "a") + home, side("a", "h")])
    pts = np.concatenate([fut.h_pts, fut.a_pts])
    poss = np.concatenate([fut.poss, fut.poss])
    y = 100 * pts / poss - r.attrs["league_ortg"]
    return float(np.average((y - pred) ** 2, weights=poss)), float(np.average(y ** 2, weights=poss))


def main() -> None:
    rows = []
    for year in range(2014, 2027):
        for md in ("01-15", "03-01"):
            as_of = pd.Timestamp(f"{year}-{md}")
            row = {"as_of": as_of.date()}
            for name, prior in (("no_prior", False), ("box_prior", True)):
                mse, base = score(rapm.fit(as_of, prior=prior), as_of)
                row[name] = mse / base
            rows.append(row)
            print(f"{row['as_of']}  no prior {row['no_prior']:.4f}  box prior {row['box_prior']:.4f}", flush=True)
    df = pd.DataFrame(rows)
    better = (df.box_prior < df.no_prior).mean()
    print(f"\nmean error vs league average: no prior {df.no_prior.mean():.4f}, box prior {df.box_prior.mean():.4f}")
    print(f"box prior better on {better:.0%} of {len(df)} dates")


if __name__ == "__main__":
    main()
