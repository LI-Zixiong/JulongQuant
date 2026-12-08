"""Build the volatility timing schedule used by the account engines.

History comes from the long panel (2015+) and is stitched to the live store for
the most recent months, so the trailing percentile always has enough data. The
schedule is a plain CSV of per-day target equity ratios; the account engine only
reads it when ``--timing-csv`` is passed, i.e. the gate is opt-in.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.backtest.timing import (
    VolTimingConfig,
    build_vol_timing,
    expand_to_daily,
    index_returns_from_prices,
)
from src.config.paths import V2
from src.pipeline.live_store import LiveStore

LEGACY_PANEL = V2 / "unified_daily_panel.parquet"


def _panel_returns(panel_path: Path) -> pd.Series:
    frame = pd.read_parquet(panel_path, columns=["time", "close"])
    frame["time"] = pd.to_datetime(frame["time"])
    return index_returns_from_prices(frame)


def build(panel_path: Path, out_path: Path, config: VolTimingConfig, start: str) -> pd.DataFrame:
    ret = _panel_returns(panel_path)
    store = LiveStore()
    end = pd.Timestamp(ret.index.max())
    start_ts = pd.Timestamp(start)
    tail = store.read("base_panel", start=end + pd.Timedelta(days=1), columns=["time", "close"])
    raw = pd.read_parquet(panel_path, columns=["time", "close"])
    raw["time"] = pd.to_datetime(raw["time"])
    # EW return series: panel up to its end, store afterwards (no overlap double count).
    r_panel = index_returns_from_prices(raw)
    r_store = index_returns_from_prices(tail.rename(columns={tail.columns[0]: "time"}))
    r_store = r_store[r_store.index > end]
    joined = pd.concat([r_panel, r_store]).sort_index()
    joined = joined[~joined.index.duplicated(keep="last")]
    timing = build_vol_timing(joined, config)
    dates = joined.index[joined.index >= start_ts]
    daily = expand_to_daily(timing, trading_dates=dates).dropna(subset=["target_equity_ratio"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(out_path, index=False)
    return daily


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Build the volatility timing schedule")
    parser.add_argument("--panel", type=Path, default=LEGACY_PANEL)
    parser.add_argument("--out", type=Path, default=V2 / "timing_vol.csv")
    parser.add_argument("--start", default="2024-12-04")
    parser.add_argument("--base", type=float, default=0.93)
    parser.add_argument("--defense", type=float, default=0.78)
    parser.add_argument("--quantile", type=float, default=0.85)
    parser.add_argument("--cadence", type=int, default=5)
    args = parser.parse_args(argv)
    cfg = VolTimingConfig(base_ratio=args.base, defense_ratio=args.defense,
                          quantile=args.quantile, cadence=args.cadence)
    daily = build(args.panel, args.out, cfg, args.start)
    defense = int((daily["target_equity_ratio"] < cfg.base_ratio).sum())
    print(f"timing rows={len(daily)} {daily['date'].min().date()}..{daily['date'].max().date()} "
          f"defense_days={defense}/{len(daily)} -> {args.out}")


if __name__ == "__main__":
    main()
