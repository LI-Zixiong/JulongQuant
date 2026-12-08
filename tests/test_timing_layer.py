"""Timing layer: causality, cadence, forward fill, and engine three-layer bookkeeping."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest.real_backtest import RealBacktestConfig, run_real_backtest
from src.backtest.timing import VolTimingConfig, build_vol_timing, expand_to_daily


def _returns(n: int = 400, seed: int = 7) -> pd.Series:
    rng = np.random.default_rng(seed)
    vol = 0.01 + 0.02 * np.abs(np.sin(np.arange(n) / 40.0))
    shocks = rng.normal(0.0, 1.0, n)
    ret = shocks * vol
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.Series(ret, index=idx)


def test_timing_is_causal() -> None:
    ret = _returns(400)
    full = build_vol_timing(ret, VolTimingConfig())
    cut = ret.iloc[:300]
    part = build_vol_timing(cut, VolTimingConfig())
    merged = full.merge(part, on="decision_date", suffixes=("_f", "_p"))
    assert len(merged) > 10
    assert np.allclose(merged["target_equity_ratio_f"], merged["target_equity_ratio_p"])
    assert merged["decision_date"].max() <= cut.index[-1]


def test_timing_cadence() -> None:
    ret = _returns(400)
    cfg = VolTimingConfig(cadence=5)
    timing = build_vol_timing(ret, cfg)
    gaps = np.diff(ret.index.get_indexer(timing["decision_date"]))
    assert set(gaps.tolist()) == {5}


def test_expand_has_no_look_ahead() -> None:
    ret = _returns(300)
    timing = build_vol_timing(ret, VolTimingConfig(cadence=5))
    dates = ret.index
    daily = expand_to_daily(timing, dates).set_index("date")
    first = timing["effective_from"].min()
    assert daily.loc[:first].iloc[:-1]["target_equity_ratio"].isna().all()
    filled = daily.loc[first:]["target_equity_ratio"]
    assert filled.notna().all()
    # Each row must equal the latest decision at or before that date.
    for day, row in daily.loc[first:].iloc[::17].iterrows():
        prior = timing[timing["effective_from"] <= day]
        assert row["target_equity_ratio"] == pytest.approx(prior["target_equity_ratio"].iloc[-1])


def _panel(n_days: int = 40, n_stocks: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.bdate_range("2024-01-02", periods=n_days)
    stocks = [f"00000{i}" for i in range(1, n_stocks + 1)]
    rng = np.random.default_rng(3)
    rows, px = [], []
    for d in dates:
        for i, s in enumerate(stocks):
            px.append({"time": d, "stock_id": s, "close": 10.0 + i, "pre_close": 10.0 + i,
                       "open": 10.0 + i, "high": 10.0 + i, "low": 10.0 + i,
                       "up_limit": 12.0 + i, "down_limit": 8.0 + i})
            rows.append({"time": d, "stock_id": s, "y_pred": float(i) + rng.normal(0, 1e-6)})
    return pd.DataFrame(rows), pd.DataFrame(px)


def test_engine_records_three_layers(tmp_path) -> None:
    pred, prices = _panel()
    dates = sorted(prices["time"].unique())
    schedule = pd.DataFrame({
        "date": dates,
        "decision_effective_from": dates,
        "target_equity_ratio": [0.4] * len(dates),
        "decision_reason": ["test 0.40"] * len(dates),
        "decision_date": dates,
    })
    csv = tmp_path / "timing.csv"
    schedule.to_csv(csv, index=False)
    cfg = RealBacktestConfig(capital=100_000.0, max_stocks=3, pred_col="y_pred",
                             position_sizing="budget", cash_ratio=0.98,
                             commission_rate=0.0, min_commission=0.0, stamp_tax_rate=0.0,
                             timing_csv=str(csv))
    res = run_real_backtest(pred, prices, config=cfg)
    target = res["daily_target_ratio"]
    capped = res["daily_capped_ratio"]
    realized = res["daily_realized_ratio"]
    source = res["daily_budget_source"]
    assert (target.round(6) == 0.4).all()
    assert (capped.round(6) == 0.4).all()
    assert (source == "timing").all()
    # Realised exposure cannot exceed the target by more than one day of drift
    # plus a lot-size rounding step on a 100k book.
    assert (realized <= target + 0.05).all()
    assert res["summary"]["mean_realized_ratio"] == pytest.approx(float(realized.mean()))


def test_continuous_mode_bounds_and_monotonicity() -> None:
    ret = _returns(600, seed=11)
    ladder = build_vol_timing(ret, VolTimingConfig(mode="ladder"))
    cont = build_vol_timing(ret, VolTimingConfig(mode="continuous"))
    assert (cont["target_equity_ratio"] >= 0.78 - 1e-9).all()
    assert (cont["target_equity_ratio"] <= 0.93 + 1e-9).all()
    hot = cont[cont["vol_pct"] > 0.85]
    assert len(hot) > 0
    # Inside the trigger zone the budget scales down from base toward the floor.
    assert (hot["target_equity_ratio"] <= 0.93 + 1e-9).all()
    assert (hot["target_equity_ratio"] >= 0.78 - 1e-9).all()
    assert (hot["target_equity_ratio"] < 0.93 - 1e-9).any()
    # At the reference vol the trim is zero; above it the budget is strictly lower.
    at_ref = hot[(hot["vol_est"] <= hot["vol_ref"]) & hot["vol_ref"].notna()]
    assert np.allclose(at_ref["target_equity_ratio"], 0.93)
    above = hot[(hot["vol_est"] > hot["vol_ref"]) & hot["vol_ref"].notna()]
    assert (above["target_equity_ratio"] < 0.93).all()
    # Deeper excess vol must not increase the budget.
    pairs = above.sort_values("vol_est")
    if len(pairs) > 2:
        ratio_to_ref = pairs["vol_est"] / pairs["vol_ref"]
        order = np.argsort(ratio_to_ref.to_numpy())
        budgets = pairs["target_equity_ratio"].to_numpy()[order]
        assert np.all(np.diff(budgets) <= 1e-9)
    cool = cont[cont["vol_pct"] <= 0.85]
    assert np.allclose(cool["target_equity_ratio"], 0.93)


def _flat_panel(days: int, stocks: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.bdate_range("2024-01-02", periods=days)
    pred, prices = [], []
    for d in dates:
        for i, s in enumerate(stocks):
            pred.append({"time": d, "stock_id": s, "y_pred": float(len(stocks) - i)})
            prices.append({"time": d, "stock_id": s, "close": 10.0, "pre_close": 10.0})
    return pd.DataFrame(pred), pd.DataFrame(prices)


def test_budget_cut_reduces_existing_positions(tmp_path) -> None:
    stocks = ["000001", "000002", "000003"]
    pred, prices = _flat_panel(4, stocks)
    dates = sorted(prices["time"].unique())
    ratios = [0.9, 0.4, 0.4, 0.4]
    schedule = pd.DataFrame({
        "date": dates,
        "target_equity_ratio": ratios,
        "decision_reason": ["s"] * len(dates),
    })
    csv = tmp_path / "timing.csv"
    schedule.to_csv(csv, index=False)
    cfg = RealBacktestConfig(capital=100_000.0, max_stocks=3, pred_col="y_pred",
                             position_sizing="budget", cash_ratio=0.98,
                             commission_rate=0.0, min_commission=0.0, stamp_tax_rate=0.0,
                             timing_csv=str(csv))
    res = run_real_backtest(pred, prices, config=cfg)
    mv = res["daily_market_value"]
    # Day 2 budget is cut: the same names must be trimmed, not merely paused.
    assert mv.iloc[1] < mv.iloc[0] * 0.75
    assert res["daily_n_sells"].iloc[1] >= 1
    realized = res["daily_realized_ratio"]
    assert realized.iloc[1] <= 0.4 + 0.08


def test_blocked_sell_notional_recorded(tmp_path) -> None:
    stocks = ["000001", "000002"]
    pred, prices = _flat_panel(3, stocks)
    dates = sorted(prices["time"].unique())
    # Day 2: 000002 disappears from the target and trades at its down limit.
    pred = pred[~((pred["time"] == dates[1]) & (pred["stock_id"] == "000002"))]
    prices["up_limit"] = 11.0
    prices["down_limit"] = 9.0
    mask = (prices["time"] == dates[1]) & (prices["stock_id"] == "000002")
    prices.loc[mask, ["close", "pre_close"]] = [9.0, 10.0]
    schedule = pd.DataFrame({"date": dates, "target_equity_ratio": [0.9] * len(dates),
                             "decision_reason": ["s"] * len(dates)})
    csv = tmp_path / "timing.csv"
    schedule.to_csv(csv, index=False)
    cfg = RealBacktestConfig(capital=100_000.0, max_stocks=2, pred_col="y_pred",
                             position_sizing="budget", cash_ratio=0.98,
                             commission_rate=0.0, min_commission=0.0, stamp_tax_rate=0.0,
                             timing_csv=str(csv))
    res = run_real_backtest(pred, prices, config=cfg)
    notional = res["daily_blocked_sell_notional"]
    assert notional.iloc[1] > 0
    assert res["summary"]["total_blocked_sell_notional"] == pytest.approx(float(notional.sum()))
