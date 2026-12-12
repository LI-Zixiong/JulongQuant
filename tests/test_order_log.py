"""Order-level audit trail: every blocked buy/sell must leave a reason.

The website ledger previously published an always-empty ``orders`` table, so
operators could not tell why a signal did not become a position.  These tests
pin both the per-decision rows and the ledger hand-off.
"""

import pandas as pd

from src.account.execution import RealBacktestConfig, run_real_backtest
from src.reporting.live_ledger import _website_ledger_tables

D1 = pd.Timestamp("2026-07-20")
D2 = pd.Timestamp("2026-07-21")
D3 = pd.Timestamp("2026-07-22")


def _config(**kwargs) -> RealBacktestConfig:
    base = dict(
        start_date=D1,
        capital=200_000.0,
        max_stocks=50,
        pred_col="ew_score",
        commission_rate=0.0003,
        min_commission=5.0,
        stamp_tax_rate=0.0005,
        buy_slippage_bps={1: 0, 2: 0, 3: 0},
        sell_slippage_bps=0.0,
        cash_ratio=0.98,
        buffer_exit_n=50,
        buffer_mode="expand",
        lot_size=100,
    )
    base.update(kwargs)
    return RealBacktestConfig(**base)


def _row(stock_id: str, score: float) -> dict:
    return {"stock_id": stock_id, "ew_score": score, "rank_pct": 0.99}


def _price(stock_id: str, close: float, pre_close: float, **extra) -> dict:
    row = {
        "time": extra.pop("time"),
        "stock_id": stock_id,
        "close": close,
        "pre_close": pre_close,
        "up_limit": pre_close * 1.1,
        "down_limit": pre_close * 0.9,
        "amount": 1e8,
        "turnover_rate": 2.0,
        "vol": 1e6,
    }
    row.update(extra)
    return row


def test_blocked_buys_record_missing_quote_suspension_and_missing_score():
    pred = pd.DataFrame(
        [_row("000001", 3.0), _row("000002", 2.0), _row("000003", 1.0)],
    )
    pred["time"] = D1
    prices = pd.DataFrame([
        _price("000001", 10.0, 10.0, time=D1),
        # 000002 has no row at all -> no_quote
        _price("000003", 10.0, 10.0, time=D1, suspended=1),
        _price("000001", 10.0, 10.0, time=D2),
        _price("000003", 10.0, 10.0, time=D2, suspended=1),
        _price("000001", 10.0, 10.0, time=D3),
        _price("000003", 10.0, 10.0, time=D3, suspended=1),
    ])
    result = run_real_backtest(pred, prices, _config())

    orders = result["order_log"]
    buys = orders[orders["side"] == "BUY"]
    reasons = dict(zip(buys["stock_id"], buys["reason"]))
    assert reasons["000002"] == "no_quote"
    assert reasons["000003"] == "suspended"
    assert "000001" not in set(buys["stock_id"])
    assert set(buys["status"]) == {"blocked"}
    assert result["summary"]["order_rows"] == len(orders)


def test_turnover_limit_defers_buy_and_records_reason():
    pred = pd.DataFrame([
        {"time": D1, "stock_id": "000001", "ew_score": 2.0, "rank_pct": 0.99},
        {"time": D2, "stock_id": "000001", "ew_score": 2.0, "rank_pct": 0.99},
    ])
    prices = pd.DataFrame([
        _price("000001", 10.0, 10.0, time=D1),
        _price("000001", 10.0, 10.0, time=D2),
    ])
    cfg = _config(max_daily_turnover=0.00004)  # 8 CNY of turnover on 200k equity
    result = run_real_backtest(pred, prices, cfg)
    orders = result["order_log"]
    turnover = orders[orders["reason"] == "turnover_limit"]
    assert not turnover.empty
    assert (turnover["side"] == "BUY").all()
    assert result["trade_log"].empty


def test_industry_cap_rejects_plan_and_records_reason():
    pred = pd.DataFrame([
        {"time": D1, "stock_id": "000001", "ew_score": 2.0, "rank_pct": 0.99},
        {"time": D1, "stock_id": "000002", "ew_score": 1.0, "rank_pct": 0.99},
    ])
    prices = pd.DataFrame([
        _price("000001", 10.0, 10.0, time=D1),
        _price("000002", 10.0, 10.0, time=D1),
        _price("000001", 10.0, 10.0, time=D2),
        _price("000002", 10.0, 10.0, time=D2),
    ])
    cfg = _config(industry_cap=0.01)
    result = run_real_backtest(
        pred, prices, cfg, industry_map={"000001": "A", "000002": "A"},
    )
    capped = result["order_log"]
    capped = capped[capped["reason"] == "industry_cap"]
    assert len(capped) == 1
    assert capped.iloc[0]["side"] == "BUY"


def test_limit_down_exit_is_blocked_with_reason_sell():
    pred = pd.DataFrame([
        {"time": D1, "stock_id": "000001", "ew_score": 2.0, "rank_pct": 0.99},
        {"time": D2, "stock_id": "000002", "ew_score": 2.0, "rank_pct": 0.99},
    ])
    prices = pd.DataFrame([
        _price("000001", 10.0, 10.0, time=D1),
        _price("000002", 10.0, 10.0, time=D1),
        _price("000001", 9.0, 10.0, time=D2, down_limit=9.0),
        _price("000002", 10.0, 10.0, time=D2),
        _price("000001", 9.0, 10.0, time=D3, down_limit=9.0),
        _price("000002", 10.0, 10.0, time=D3),
    ])
    result = run_real_backtest(pred, prices, _config())
    orders = result["order_log"]
    sells = orders[(orders["side"] == "SELL") & (orders["stock_id"] == "000001")]
    assert not sells.empty
    assert sells.iloc[0]["reason"] == "limit_down"
    assert "000001" in set(
        result["position_snapshots"].loc[
            result["position_snapshots"]["date"] == D2, "stock_id"
        ]
    )


def test_website_ledger_publishes_order_rows_instead_of_empty_table():
    pred = pd.DataFrame([
        {"time": D1, "stock_id": "000001", "ew_score": 2.0, "rank_pct": 0.99},
        {"time": D1, "stock_id": "000002", "ew_score": 1.0, "rank_pct": 0.99},
    ])
    prices = pd.DataFrame([
        _price("000001", 10.0, 10.0, time=D1),
        _price("000001", 10.0, 10.0, time=D2),
        _price("000002", 10.0, 10.0, time=D2),
    ])
    cfg = _config()
    result = run_real_backtest(pred, prices, cfg)
    assert not result["order_log"].empty

    daily, trades, orders = _website_ledger_tables(result, cfg)
    assert list(orders.columns) == ["date", "stock_id", "side", "shares", "status", "reason"]
    assert len(orders) == len(result["order_log"])
    assert (orders["reason"] == "no_quote").any()
