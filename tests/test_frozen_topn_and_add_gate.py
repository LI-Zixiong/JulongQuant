"""B9a regressions.

1. Research: the Top-N list is frozen before the limit-up block, blocked slots are
   not backfilled, and survivors share the full budget (account semantics).
2. Account: a held name that is limit-up on the delta-buy day must not be topped up.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.backtest.portfolio import PortfolioConfig, build_portfolio_weights
from src.backtest.real_backtest import (
    RealBacktestConfig,
    _add_blocked_by_price,
    _build_buy_targets,
    run_real_backtest,
)


def test_topn_blocked_name_is_not_backfilled_and_survivors_share_budget() -> None:
    date = pd.Timestamp("2026-07-21")
    stocks = [f"{i:06d}" for i in range(1, 52)]
    pred = pd.DataFrame(
        {
            "time": [date] * 51,
            "stock_id": stocks,
            "ew_score": [float(100 - i) for i in range(51)],
            "limit_status": [2] + [0] * 50,  # rank 1 is limit-up
        }
    )
    config = PortfolioConfig(strategy="top_n", top_n=50, pred_col="ew_score", stock_col="stock_id")
    weights = build_portfolio_weights(pred, config)

    held = weights[weights > 0]
    assert "000001" not in held.index  # blocked, not replaced
    assert "000051" not in held.index  # 51st never backfills
    assert len(held) == 49
    assert held.sum() == pytest.approx(1.0)
    assert (held - 1 / 49).abs().max() < 1e-9


def _account_config() -> RealBacktestConfig:
    return RealBacktestConfig(
        capital=300000.0,
        max_stocks=3,
        pred_col="ew_score",
        position_sizing="budget",
        cash_ratio=0.98,
        commission_rate=0.0,
        min_commission=0.0,
        stamp_tax_rate=0.0,
        buy_slippage_bps={1: 0.0, 2: 0.0, 3: 0.0},
        sell_slippage_bps=0.0,
        buffer_exit_n=3,
        buffer_mode="fixed",
        max_position_ratio=1.0,
        bin_edges=(0.0, 0.5, 0.9),
        bin_lots=(1, 1, 2),
    )


def _panels(limit_up_on_last_day: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    # The engine skips the first prediction date, so day 1 is the real entry.
    d0 = pd.Timestamp("2026-07-20")
    d1 = pd.Timestamp("2026-07-21")
    d2 = pd.Timestamp("2026-07-22")
    ids = ["000001", "000002", "000003"]

    scores = {"000001": 1.0, "000002": 0.66, "000003": 0.33}
    pred_rows = []
    for date in (d0, d1):
        for sid in ids:
            pred_rows.append({"time": date, "stock_id": sid, "ew_score": scores[sid]})
    pred_rows.append({"time": d2, "stock_id": "000001", "ew_score": 1.0})  # only A survives
    pred = pd.DataFrame(pred_rows)

    price_rows = []
    for date in (d0, d1):
        for sid in ids:
            price_rows.append({"time": date, "stock_id": sid, "close": 10.0, "pre_close": 10.0,
                               "up_limit": 11.0, "down_limit": 9.0, "is_paused": False})
    for sid in ids:
        is_blocked = (sid == "000001" and limit_up_on_last_day)
        price_rows.append({"time": d2, "stock_id": sid,
                           "close": 11.0 if is_blocked else 10.0, "pre_close": 10.0,
                           "up_limit": 11.0, "down_limit": 9.0, "is_paused": False})
    return pred, pd.DataFrame(price_rows)


_PRICE_COLS = {"close", "pre_close", "up_limit", "down_limit", "is_paused"}


def _held_positions(exit_date: pd.Timestamp) -> list[dict]:
    return [
        {
            "position_id": f"p{i}", "stock_id": sid, "shares": shares,
            "lots": shares // 100, "entry_open": 10.0, "entry_gross": shares * 10.0,
            "buy_fee": 0.0, "signal_date": exit_date - pd.Timedelta(days=2),
            "entry_date": exit_date - pd.Timedelta(days=2),
            "target_exit_date": exit_date, "last_price": 10.0,
        }
        for i, (sid, shares) in enumerate([("000001", 19600), ("000002", 9800)])
    ]


def _price_row(close: float) -> dict:
    return {"close": close, "pre_close": 10.0, "up_limit": 11.0, "down_limit": 9.0,
            "is_paused": False}


def test_held_limit_up_name_keeps_its_target_but_add_is_blocked() -> None:
    """A held name at limit-up stays in the target list (so it is not forced out),
    yet its *delta* cannot be executed — the account must hold, not buy."""
    day = pd.Timestamp("2026-07-22")
    next_day = pd.Timestamp("2026-07-23")
    day_pred = pd.DataFrame({"time": [day], "stock_id": ["000001"], "ew_score": [1.0]})
    px = {"000001": _price_row(11.0), "000002": _price_row(10.0)}
    # 000001 is the only name left in the top list, so its budget target triples.
    targets, _, _, _ = _build_buy_targets(
        day, {day: [(day, next_day, day_pred)]}, px, _held_positions(day),
        cash=18000.0, config=_account_config(), stock_col="stock_id",
        price_cols=_PRICE_COLS,
    )
    assert "000001" in targets, "held limit-up name must not be dropped from the target set"
    assert targets["000001"]["shares"] > 19600
    assert _add_blocked_by_price(_price_row(11.0), "000001", _account_config(), _PRICE_COLS)
    assert not _add_blocked_by_price(_price_row(10.0), "000001", _account_config(), _PRICE_COLS)


def test_suspended_name_is_blocked_for_adds() -> None:
    row = {**_price_row(10.0), "is_paused": True}
    assert _add_blocked_by_price(row, "000001", _account_config(), _PRICE_COLS)
