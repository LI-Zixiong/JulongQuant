"""Regime-defence regressions for the timing study.

Two defects reported in the 2026-12-05 review, both reproduced here:

1. The pre-start warmup replayed the cutoff date and the main loop replayed it
   again, so one recovery step was consumed twice (0.80 -> 0.86 -> 0.92).
2. A missing regime row was read as "risk cleared", so an active defence
   auto-exited on the gap day.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.backtest.real_backtest import RealBacktestConfig, run_real_backtest

D_PREV = pd.Timestamp("2026-07-17")
D0 = pd.Timestamp("2026-07-20")
D1 = pd.Timestamp("2026-07-21")
D2 = pd.Timestamp("2026-07-22")
D3 = pd.Timestamp("2026-07-23")

DANGER = 0.80
NORMAL = 0.98
STEPS = 3
ONE_STEP = DANGER + (1 / STEPS) * (NORMAL - DANGER)  # 0.86
TWO_STEPS = DANGER + (2 / STEPS) * (NORMAL - DANGER)  # 0.92


def _panels() -> tuple[pd.DataFrame, pd.DataFrame]:
    ids = ["000001", "000002", "000003"]
    scores = {"000001": 1.0, "000002": 0.66, "000003": 0.33}
    pred = pd.DataFrame(
        [{"time": d, "stock_id": s, "ew_score": scores[s]} for d in (D0, D1, D2, D3) for s in ids]
    )
    price = pd.DataFrame(
        [
            {"time": d, "stock_id": s, "close": 10.0, "pre_close": 10.0,
             "up_limit": 11.0, "down_limit": 9.0, "is_paused": False}
            for d in (D0, D1, D2, D3) for s in ids
        ]
    )
    return pred, price


def _config(regime_csv, start_date: pd.Timestamp) -> RealBacktestConfig:
    return RealBacktestConfig(
        capital=300000.0,
        max_stocks=3,
        pred_col="ew_score",
        position_sizing="budget",
        cash_ratio=NORMAL,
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
        regime_csv_path=str(regime_csv),
        regime_defense_score=0.0,
        regime_danger_ratio=DANGER,
        regime_recovery_steps=STEPS,
        start_date=str(start_date.date()),
    )


def _write_regime(path, rows) -> None:
    pd.DataFrame(
        [{"date": d.date().isoformat(), "bull": bull, "regime_score": score} for d, bull, score in rows]
    ).to_csv(path, index=False)


def test_warmup_does_not_double_advance_recovery(tmp_path) -> None:
    regime_csv = tmp_path / "regime.csv"
    # D0 is the danger day before start; D1 clears it, so the first processed
    # day must show ONE recovery step (0.86), not two (0.92).
    _write_regime(regime_csv, [(D_PREV, 1.0, 1.0), (D0, 0.0, -5.0), (D1, 0.0, 2.0), (D2, 0.0, 3.0)])
    pred, price = _panels()

    result = run_real_backtest(pred, price, _config(regime_csv, D1))

    by_date = result["daily_cash_ratio"]
    assert by_date[D1] == pytest.approx(ONE_STEP)
    assert by_date[D2] == pytest.approx(TWO_STEPS)


def test_missing_regime_row_keeps_defence_active(tmp_path) -> None:
    regime_csv = tmp_path / "regime_gap.csv"
    # D1 is absent from the CSV; it must not be treated as "cleared".
    _write_regime(regime_csv, [(D_PREV, 1.0, 1.0), (D0, 0.0, -5.0), (D2, 0.0, 2.0)])
    pred, price = _panels()

    result = run_real_backtest(pred, price, _config(regime_csv, D0))

    by_date = result["daily_cash_ratio"]
    assert by_date[D0] == pytest.approx(DANGER)
    assert by_date[D1] == pytest.approx(DANGER)  # gap: hold the dangerous budget
    assert by_date[D2] == pytest.approx(ONE_STEP)  # risk cleared only on D2
    assert result["summary"]["regime_missing_days"] >= 1


def test_cash_ratio_schedule_overrides_budget(tmp_path) -> None:
    pred, price = _panels()
    config = _config(tmp_path / "unused.csv", D0)
    config.regime_csv_path = ""
    config.regime_defense_score = None
    config.cash_ratio_schedule = {
        D0.date().isoformat(): 0.78,
        D2.date().isoformat(): 0.98,
    }

    result = run_real_backtest(pred, price, config)

    by_date = result["daily_cash_ratio"]
    assert by_date[D0] == pytest.approx(0.78)
    assert by_date[D1] == pytest.approx(0.78)  # held until the next schedule date
    assert by_date[D2] == pytest.approx(0.98)
