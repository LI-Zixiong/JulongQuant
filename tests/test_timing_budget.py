"""Budget precedence regressions for the timing study.

The 2026-12-07 review reproduced a silent overwrite: the per-day
``cash_ratio_schedule`` was assigned first, then the regime branch recomputed
``cash_ratio_current`` on the same day, so a research schedule was discarded
whenever a regime CSV was supplied.

Contract under test:
* schedule only  -> the schedule value holds for the rest of the run;
* regime only    -> danger days use ``regime_danger_ratio``;
* both present   -> the schedule wins, and the conflict is counted.
"""

from __future__ import annotations

import pandas as pd

from src.backtest.real_backtest import RealBacktestConfig, run_real_backtest

D = [pd.Timestamp("2026-07-20"), pd.Timestamp("2026-07-21"), pd.Timestamp("2026-07-22")]
NORMAL = 0.98
TARGET = 0.70
DANGER = 0.50


def _panels():
    ids = ["000001", "000002"]
    scores = {"000001": 1.0, "000002": 0.5}
    pred = pd.DataFrame(
        [{"time": d, "stock_id": s, "ew_score": scores[s]} for d in D for s in ids]
    )
    price = pd.DataFrame(
        [
            {"time": d, "stock_id": s, "close": 10.0, "pre_close": 10.0,
             "up_limit": 11.0, "down_limit": 9.0, "is_paused": False}
            for d in D for s in ids
        ]
    )
    return pred, price


def _config(tmp_path, schedule=None, regime=None):
    kwargs = dict(
        capital=200000.0,
        max_stocks=2,
        pred_col="ew_score",
        position_sizing="budget",
        cash_ratio=NORMAL,
        commission_rate=0.0,
        min_commission=0.0,
        stamp_tax_rate=0.0,
        buy_slippage_bps={1: 0.0, 2: 0.0, 3: 0.0},
        sell_slippage_bps=0.0,
        buffer_exit_n=2,
        buffer_mode="fixed",
        max_position_ratio=1.0,
        bin_edges=(0.0, 0.5, 0.9),
        bin_lots=(1, 1, 2),
        cash_ratio_schedule=schedule,
    )
    if regime is not None:
        path = tmp_path / "regime.csv"
        pd.DataFrame(
            [{"date": d.date().isoformat(), "bull": bull, "regime_score": score} for d, bull, score in regime]
        ).to_csv(path, index=False)
        kwargs.update(
            regime_csv_path=str(path),
            regime_defense_score=0.0,
            regime_danger_ratio=DANGER,
            regime_recovery_steps=1,
        )
    return RealBacktestConfig(**kwargs)


def _run(cfg):
    pred, price = _panels()
    return run_real_backtest(pred, price, cfg)


def _ratios(result) -> list[float]:
    """Per-day cash ratio the engine actually applied."""
    return [round(float(v), 6) for v in result["daily_cash_ratio"].tolist()]


def test_schedule_only_holds_its_value(tmp_path) -> None:
    cfg = _config(tmp_path, schedule={d.date().isoformat(): TARGET for d in D})
    result = _run(cfg)
    assert result["summary"]["budget_source_counts"]["schedule"] >= 1
    assert result["summary"]["budget_conflict_days"] == 0
    assert _ratios(result) == [TARGET, TARGET, TARGET]


def test_regime_only_uses_danger_ratio(tmp_path) -> None:
    regime = [(D[0], 0, -0.10), (D[1], 0, -0.20), (D[2], 0, -0.30)]  # falling, below threshold
    cfg = _config(tmp_path, regime=regime)
    result = _run(cfg)
    assert result["summary"]["budget_source_counts"]["regime"] >= 1
    # The first row has no prior score, so `falling` is undefined there and
    # defence starts on the second day; from then on the danger ratio holds.
    assert _ratios(result) == [NORMAL, DANGER, DANGER]


def test_schedule_wins_over_regime_on_same_day(tmp_path) -> None:
    regime = [(D[0], 0, 0.0), (D[1], 0, 0.0), (D[2], 0, 0.0)]
    cfg = _config(tmp_path, schedule={d.date().isoformat(): TARGET for d in D}, regime=regime)
    result = _run(cfg)
    summary = result["summary"]
    assert summary["budget_conflict_days"] >= 1
    assert summary["budget_source_counts"]["schedule"] >= 1
    # The schedule value must be the one actually applied on every day.
    assert _ratios(result) == [TARGET, TARGET, TARGET]
