"""Timing layer: a target equity ratio decided on a fixed cadence, with provenance.

The signal is decision-lagged on purpose: the decision made at the close of day
``t`` is computed from data up to ``t`` and becomes effective on ``t`` itself
(the project executes at the same close), so a row carries

    decision_date  -- when the number was decided (close of that day)
    effective_from -- first trading day the budget applies to
    signal_available_at -- last input timestamp used by the computation

Three layers are recorded by the account engine: the strategy target, the
capped target (what the engine is willing to hold given configuration) and the
realised ratio (market value / equity at the close).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class VolTimingConfig:
    """20-day volatility percentile gate re-evaluated every ``cadence`` days."""

    base_ratio: float = 0.93
    defense_ratio: float = 0.78
    vol_window: int = 20
    quantile_window: int = 252
    quantile: float = 0.85
    cadence: int = 5
    min_periods: int = 120
    mode: str = "ladder"  # "ladder" (two-step) or "continuous" (size scaled by vol)

    def __post_init__(self) -> None:
        if not 0.0 < self.defense_ratio <= self.base_ratio <= 1.0:
            raise ValueError(
                f"need 0 < defense_ratio <= base_ratio <= 1, got "
                f"{self.defense_ratio} / {self.base_ratio}"
            )
        if self.cadence < 1:
            raise ValueError(f"cadence must be >= 1, got {self.cadence}")
        if not 0.5 <= self.quantile <= 1.0:
            raise ValueError(f"quantile must be in [0.5, 1.0], got {self.quantile}")
        if self.mode not in {"ladder", "continuous"}:
            raise ValueError(f"mode must be ladder|continuous, got {self.mode!r}")


def index_returns_from_prices(prices: pd.DataFrame, *, time_col: str = "time", close_col: str = "close") -> pd.Series:
    """Equal-weight daily return series over whatever stocks the frame holds."""
    frame = prices[[time_col, close_col]].copy()
    frame["time"] = pd.to_datetime(frame[time_col])
    frame = frame.sort_values("time")
    level = frame.groupby("time")[close_col].mean()
    return level.pct_change()


def build_vol_timing(
    returns: pd.Series,
    config: VolTimingConfig | None = None,
    *,
    decision_dates: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Return per-decision rows with target ratio and provenance.

    ``returns`` must already be free of future data (a plain return series).
    Every row is computed with information available at the close of
    ``decision_date``; ``signal_available_at`` equals that close.
    """
    config = config or VolTimingConfig()
    ret = pd.Series(returns).copy()
    ret.index = pd.to_datetime(ret.index)
    ret = ret.sort_index().dropna()
    vol = ret.rolling(config.vol_window, min_periods=config.vol_window).std() * np.sqrt(252)
    # Percentile of today's vol within its own trailing history (causal).
    pct = vol.rolling(config.quantile_window, min_periods=config.min_periods).apply(
        lambda window: float((window[:-1] <= window[-1]).mean()) if len(window) > 1 else np.nan,
        raw=True,
    )
    # Reference vol: the level that historically sat at ``quantile``.  Using the
    # same trailing window keeps the continuous rule causal.
    vol_ref = vol.rolling(config.quantile_window, min_periods=config.min_periods).quantile(
        config.quantile
    )
    if decision_dates is None:
        decision_dates = vol.index
    decision_dates = pd.DatetimeIndex(sorted(pd.to_datetime(decision_dates)))
    rows = []
    for i, day in enumerate(decision_dates):
        if i % config.cadence:
            continue
        if day not in pct.index:
            continue
        p = pct.loc[day]
        if not np.isfinite(p):
            continue
        triggered = bool(p > config.quantile)
        vol_today = float(vol.loc[day])
        ref = vol_ref.loc[day]
        if triggered and config.mode == "continuous" and np.isfinite(ref) and ref > 0 and vol_today > 0:
            ratio = max(config.defense_ratio, config.base_ratio * min(1.0, float(ref) / vol_today))
            reason = f"vol20 {vol_today:.3f} > ref {float(ref):.3f}, scaled {config.base_ratio:.2f}->{ratio:.3f}"
        elif triggered:
            ratio = config.defense_ratio
            reason = f"vol20 pct {p:.3f} > {config.quantile:.2f}"
        else:
            ratio = config.base_ratio
            reason = f"vol20 pct {p:.3f} <= {config.quantile:.2f}"
        rows.append(
            {
                "decision_date": day,
                "effective_from": day,
                "signal_available_at": day,
                "vol_pct": float(p),
                "vol_est": vol_today,
                "vol_ref": float(ref) if np.isfinite(ref) else np.nan,
                "target_equity_ratio": ratio,
                "mode": config.mode,
                "decision_reason": reason,
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        raise ValueError("timing produced no decisions; check the return series length")
    return out


def expand_to_daily(timing: pd.DataFrame, trading_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Forward-fill the decision rows onto every trading day (no look-ahead)."""
    frame = timing.copy()
    frame["effective_from"] = pd.to_datetime(frame["effective_from"])
    frame = frame.sort_values("effective_from")
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(trading_dates)))
    merged = pd.merge_asof(
        pd.DataFrame({"date": dates}),
        frame[
            [
                "effective_from",
                "target_equity_ratio",
                "decision_reason",
                "decision_date",
                "signal_available_at",
                "vol_est",
                "vol_pct",
            ]
        ],
        left_on="date",
        right_on="effective_from",
        direction="backward",
    )
    return merged.rename(columns={"effective_from": "decision_effective_from"})


def write_timing_csv(
    prices_path: str | Path,
    output_path: str | Path,
    config: VolTimingConfig | None = None,
    *,
    time_col: str = "time",
    close_col: str = "close",
) -> pd.DataFrame:
    """Build the daily timing table used by the account engine."""
    prices = pd.read_parquet(prices_path, columns=[time_col, close_col])
    ret = index_returns_from_prices(prices, time_col=time_col, close_col=close_col)
    timing = build_vol_timing(ret, config)
    daily = expand_to_daily(timing, trading_dates=ret.index)
    daily = daily.dropna(subset=["target_equity_ratio"])
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(out, index=False)
    return daily


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build the volatility timing schedule")
    parser.add_argument("--prices", default="temp/prices_store_20241120_20261203.parquet")
    parser.add_argument("--out", default="dataset/processed/v2/timing_vol.csv")
    parser.add_argument("--base", type=float, default=0.93)
    parser.add_argument("--defense", type=float, default=0.78)
    parser.add_argument("--quantile", type=float, default=0.85)
    parser.add_argument("--cadence", type=int, default=5)
    parser.add_argument("--mode", default="ladder")
    args = parser.parse_args()
    cfg = VolTimingConfig(base_ratio=args.base, defense_ratio=args.defense,
                          quantile=args.quantile, cadence=args.cadence, mode=args.mode)
    d = write_timing_csv(args.prices, args.out, cfg)
    print(f"rows={len(d)} dates={d.date.min().date()}..{d.date.max().date()} "
          f"defense={int((d.target_equity_ratio < cfg.base_ratio).sum())}")
