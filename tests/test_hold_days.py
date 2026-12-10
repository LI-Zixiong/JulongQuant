"""Hold days: no new entries, positions keep their shares, exits slide forward."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.real_backtest import RealBacktestConfig, run_real_backtest


def _panel(days: int = 6, names: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.bdate_range("2026-01-05", periods=days)
    rows = []
    for d in dates:
        for i in range(names):
            rows.append({"time": d, "stock_id": f"00000{i}", "open": 10.0, "close": 10.0,
                         "pre_close": 10.0, "high": 10.0, "low": 10.0, "volume": 1e6,
                         "limit_status": 0})
    px = pd.DataFrame(rows)
    preds = []
    for d in dates:
        for i in range(names):
            preds.append({"time": d, "stock_id": f"00000{i}", "y_pred": 1.0 - i * 0.1, "bayes_score": 1.0 - i * 0.1})
    return pd.DataFrame(preds), px


def _cfg(**kw) -> RealBacktestConfig:
    base = dict(capital=300_000, max_stocks=3, position_sizing="budget", bin_edges=(0.0, 0.5, 0.9),
                bin_lots=(1, 1, 2), commission_rate=0.0, min_commission=0.0, stamp_tax_rate=0.0,
                buy_slippage_bps={}, sell_slippage_bps={}, cash_ratio=1.0)
    base.update(kw)
    return RealBacktestConfig(**base)


def test_hold_day_holds_shares_and_defers_exit() -> None:
    preds, px = _panel()
    dates = sorted(preds["time"].unique())
    hold = {dates[2], dates[3]}
    res = run_real_backtest(preds, px, config=_cfg(), hold_only=hold)
    daily = res["position_snapshots"]
    trades = res["trade_log"]
    # no SELL on a hold day
    sells = trades[trades["action"] == "SELL"]
    assert not set(pd.to_datetime(sells["date"])) & hold
    # position survives the hold days and is only closed afterwards
    assert daily is not None
    held = daily[(pd.to_datetime(daily["date"]) == dates[3]) & (daily["stock_id"] == "000000")]
    assert not held.empty and float(held["shares"].iloc[0]) > 0


def test_no_hold_days_matches_plain_run() -> None:
    preds, px = _panel()
    a = run_real_backtest(preds, px, config=_cfg())
    b = run_real_backtest(preds, px, config=_cfg(), hold_only=set())
    assert np.isclose(float(a["daily_nav"].iloc[-1]), float(b["daily_nav"].iloc[-1]), atol=1e-9)
