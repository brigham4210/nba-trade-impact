"""Rebuild everything from the raw data, in order.

    .venv/bin/python -m nti.pipeline            # all steps
    .venv/bin/python -m nti.pipeline --skip-cv  # skip choosing the ridge penalty

Steps: stints (with checks) -> availability -> trades -> trade outcomes ->
ridge penalty cross-validation -> backtest.
"""

from __future__ import annotations

import argparse

from nti import availability, backtest, outcomes, rapm, stints, trades


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-cv", action="store_true")
    a = ap.parse_args()

    seasons = sorted(p.name for p in (stints.RAW / "pbp").iterdir() if p.is_dir())
    print("== stints ==")
    for s in seasons:
        st, diags = stints.build_season(s)
        stints.check(s, st, diags)

    print("\n== availability ==")
    for s in sorted(p.name for p in stints.RAW.iterdir() if p.is_dir() and p.name[:2] == "20"):
        availability.build_season(s)
    print("done")

    print("\n== trades ==")
    trades.main()

    print("\n== trade outcomes ==")
    outcomes.main()

    rapm.all_stints.cache_clear()
    if not a.skip_cv:
        full = [s for s in seasons if s != "2026-27"][-3:]
        print(f"\n== ridge penalty, cross-validated on {', '.join(full)} ==")
        print(rapm.cv(full).to_string(index=False))

    print("\n== backtest ==")
    df = backtest.run()
    backtest.OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(backtest.OUT / "results.parquet", index=False)
    text = backtest.summarize(df)
    (backtest.OUT / "summary.md").write_text(text + "\n")
    backtest.plot(df, backtest.OUT / "calibration.png")
    print(text)


if __name__ == "__main__":
    main()
