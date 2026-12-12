from __future__ import annotations

import pandas as pd
import pytest

from src.account.execution import RealBacktestConfig, run_real_backtest


def _pred_and_prices() -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.to_datetime(["2026-07-20", "2026-07-21", "2026-07-22"])
    scores = {"000001": [2.0, 2.0, 1.0], "000002": [1.0, 1.0, 2.0]}
    pred_rows, price_rows = [], []
    for day_index, date in enumerate(dates):
        for stock, series in scores.items():
            pred_rows.append({"time": date, "stock_id": stock,
                              "ew_score": series[day_index]})
            price_rows.append({"time": date, "stock_id": stock, "close": 10.0,
                               "pre_close": 10.0, "up_limit": 11.0,
                               "down_limit": 9.0})
    return pd.DataFrame(pred_rows), pd.DataFrame(price_rows)


def _config() -> RealBacktestConfig:
    return RealBacktestConfig(
        capital=200_000, max_stocks=1, pred_col="ew_score",
        position_sizing="budget", cash_ratio=0.5, min_commission=0.0,
        buy_slippage_bps={1: 0, 2: 0, 3: 0}, sell_slippage_bps=0.0,
        buffer_exit_n=1, buffer_mode="fixed", start_date="2026-07-20",
    )


def _dividends(pay_date: str) -> pd.DataFrame:
    return pd.DataFrame([{
        "stock_id": "000001", "record_date": "2026-07-20",
        "ex_date": "2026-07-21", "pay_date": pay_date,
        "cash_div_tax": 0.10, "stk_div": 0.0,
    }])


def test_unpaid_dividend_is_reported_as_receivable() -> None:
    pred, prices = _pred_and_prices()
    result = run_real_backtest(pred, prices, _config(),
                               dividends=_dividends("2026-07-30"))
    ledger = result["dividend_ledger"]
    assert len(ledger) == 1
    row = ledger.iloc[0]
    assert row["status"] == "receivable"
    assert row["amount"] == pytest.approx(1000.0)
    assert pd.isna(row["paid_date"])
    recon = result["summary"]["dividend_reconciliation"]
    assert recon["balanced"] is True
    assert recon["open_events"] == 1
    assert recon["open_amount"] == pytest.approx(1000.0)
    assert recon["earliest_open_ex_date"] == "2026-07-21"
    assert result["summary"]["dividend_receivable_end"] == pytest.approx(1000.0)


def test_paid_dividend_reaches_realized_pnl_and_reconciles() -> None:
    pred, prices = _pred_and_prices()
    result = run_real_backtest(pred, prices, _config(),
                               dividends=_dividends("2026-07-22"))
    ledger = result["dividend_ledger"]
    assert ledger.iloc[0]["status"] == "paid"
    assert pd.Timestamp(ledger.iloc[0]["paid_date"]) == pd.Timestamp("2026-07-22")
    recon = result["summary"]["dividend_reconciliation"]
    assert recon == {
        "events": 1, "accrued": pytest.approx(1000.0),
        "cash_paid": pytest.approx(1000.0),
        "receivable_end": pytest.approx(0.0), "open_events": 0,
        "open_amount": pytest.approx(0.0), "earliest_open_ex_date": None,
        "balanced": True,
    }
    trades = result["trade_log"]
    sell = trades[(trades["action"] == "SELL")
                  & (trades["stock_id"] == "000001")].iloc[0]
    buy = trades[(trades["action"] == "BUY")
                 & (trades["stock_id"] == "000001")].iloc[0]
    assert sell["dividend_income"] == pytest.approx(1000.0)
    expected = (sell["gross"] - buy["gross"] - buy["fee"]
                - sell["fee"] + 1000.0)
    assert sell["realized_pnl"] == pytest.approx(expected)


def test_website_yesterday_return_includes_ex_dividend_gap() -> None:
    from website.convert_data import _yesterday_performance

    snapshots = pd.DataFrame([
        {"date": pd.Timestamp("2026-07-21"), "stock_id": "000001",
         "last_price": 10.0, "shares": 1000, "lots": 10, "dividend_income": 0.0},
        {"date": pd.Timestamp("2026-07-22"), "stock_id": "000001",
         "last_price": 9.9, "shares": 1000, "lots": 10, "dividend_income": 100.0},
    ])
    trades = pd.DataFrame(columns=["date", "action", "stock_id", "price", "fee"])
    previous, rows = _yesterday_performance(
        snapshots, trades, pd.Timestamp("2026-07-22"))
    assert previous == "2026-07-21"
    row = rows[0]
    assert row["dividend_income"] == pytest.approx(100.0)
    assert row["return_pct"] == pytest.approx(0.0)
    assert row["gross_pnl"] == pytest.approx(0.0)
    assert row["net_pnl"] == pytest.approx(0.0)
