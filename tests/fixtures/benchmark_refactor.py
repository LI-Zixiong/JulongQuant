"""Deterministic synthetic baseline for the factor and account code paths.

Run in the repository root with PYTHONPATH=tests/fixtures python -m benchmark_refactor.
The prediction reader is mocked for the compute timing. No production paths are used.
"""
from __future__ import annotations

import argparse
import json
import statistics
import tempfile
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.portfolio.live_scores import load_live_predictions
from src.utils.backtest_metrics import calculate_ic_series
from src.account.execution import RealBacktestConfig, run_real_backtest
from src.pipeline.factor_panel import FactorPanelConfig, winsorize_zscore

SEED = 20261210
FIXTURES = Path(__file__).resolve().parent
LEGS = ("alpha", "beta", "gamma", "delta")
WEIGHTS = {"alpha": 1.0, "beta": 2.0, "gamma": 3.0, "delta": 4.0}


def frames():
    """40 dates × 500 stocks, shuffled, with ties, missing values and limits."""
    rng = np.random.default_rng(SEED)
    dates = pd.bdate_range("2026-01-05", periods=40)
    stocks = [f"{i:06d}" for i in range(1, 501)]
    frame = pd.MultiIndex.from_product(
        [dates, stocks], names=["time", "stock_id"],
    ).to_frame(index=False)
    n = len(frame)
    frame["industry"] = np.tile(np.arange(500) % 12, len(dates))
    frame["close"] = rng.uniform(7.0, 34.0, n).round(2)
    frame["pre_close"] = (frame["close"] / rng.uniform(0.97, 1.03, n)).round(2)
    frame["up_limit"] = (frame["pre_close"] * 1.1).round(2)
    frame["down_limit"] = (frame["pre_close"] * 0.9).round(2)
    frame["is_paused"] = False
    frame.loc[::997, "close"] = frame.loc[::997, "up_limit"]
    frame.loc[::1147, "is_paused"] = True
    factors = [f"F{i:03d}" for i in range(16)] + ["F055IND"]
    for name in factors[:-1]:
        frame[f"{name}_raw"] = rng.standard_normal(n)
        frame.loc[::211, f"{name}_raw"] = np.nan
    frame["F055IND_raw"] = frame["industry"]
    for leg in LEGS:
        frame[leg] = rng.standard_normal(n).round(2)
        frame.loc[::301, leg] = np.nan
    frame["y_true"] = rng.standard_normal(n)
    return frame.sample(frac=1, random_state=SEED), dates, factors


def time_three(fn):
    ns = []
    for _ in range(3):
        started = perf_counter_ns()
        result = fn()
        ns.append(perf_counter_ns() - started)
    return result, round(statistics.median(ns) / 1e6, 6)


def run():
    frame, dates, factors = frames()
    factor_input = frame[["time", "industry", *[f"{n}_raw" for n in factors]]]
    factor_cfg = FactorPanelConfig(
        industry_col="industry", neutralize_factors=tuple(factors[:3]),
    )

    def transform():
        return winsorize_zscore(factor_input.copy(), factors, factor_cfg)

    fact, factor_ms = time_three(transform)
    factor_live = winsorize_zscore(factor_input.copy(), factors, factor_cfg, dates[-2:])

    with tempfile.TemporaryDirectory(dir=FIXTURES) as root:
        inputs = {}
        for leg in LEGS:
            path = Path(root) / f"predictions_live_{leg}.parquet"
            path.touch()
            inputs[path] = frame[["time", "stock_id", leg]].rename(columns={leg: "y_pred"})

        def synthetic_read(path, columns=None):
            table = inputs[Path(path)]
            return table.copy() if columns is None else table[columns].copy()

        def score():
            return load_live_predictions(Path(root), 10, dates[11], LEGS, WEIGHTS)

        with patch("pandas.read_parquet", side_effect=synthetic_read):
            scores, score_ms = time_three(score)

    prices = frame[["time", "stock_id", "close", "pre_close", "up_limit",
                    "down_limit", "is_paused"]]
    pred_one = scores.loc[scores["time"].eq(dates[11])]
    prices_one = prices.loc[prices["time"].eq(dates[11])]
    prices_many = prices.loc[prices["time"].isin(dates[11:17])]
    pred_many = scores.loc[scores["time"].isin(dates[11:17])]

    def account(pred_df, price_df):
        config = RealBacktestConfig(
            capital=200_000.0, max_stocks=50, buffer_exit_n=65,
            pred_col="ew_score", cash_ratio=0.98, commission_rate=0.0003,
            min_commission=5.0, stamp_tax_rate=0.0005, start_date=dates[11],
        )
        return run_real_backtest(pred_df, price_df, config)

    single_day, account_ms = time_three(lambda: account(pred_one, prices_one))
    ledger = account(pred_many, prices_many)
    ic_input = scores.merge(frame[["time", "stock_id", "y_true"]], on=["time", "stock_id"])
    ic = calculate_ic_series(ic_input, date_col="time", y_pred_col="ew_score")
    rank_ic = calculate_ic_series(
        ic_input, date_col="time", y_pred_col="ew_score", method="spearman",
    )
    return {
        "milliseconds": {
            "winsorize_zscore": factor_ms,
            "live_account_smooth_rank": score_ms,
            "real_backtest_one_day": account_ms,
        },
        "factor": fact, "factor_live": factor_live, "scores": scores,
        "ic": ic, "rank_ic": rank_ic, "ledger": ledger, "single_day": single_day,
    }


def compare(baseline, result):
    for name in ("factor", "factor_live", "scores"):
        pd.testing.assert_frame_equal(baseline[name], result[name], check_exact=True)
    for name in ("ic", "rank_ic"):
        pd.testing.assert_series_equal(
            baseline[name], result[name], rtol=0, atol=1e-12,
        )
    for name in ("ledger", "single_day"):
        before, after = baseline[name], result[name]
        for table in ("trade_log", "position_snapshots"):
            pd.testing.assert_frame_equal(before[table], after[table], check_exact=True)
        pd.testing.assert_series_equal(
            before["daily_nav"], after["daily_nav"], rtol=1e-9, atol=0,
        )
    nav = (baseline["ledger"]["daily_nav"], result["ledger"]["daily_nav"])
    print("max NAV relative difference:", float((nav[1].div(nav[0]) - 1).abs().max()))
    for name in ("ic", "rank_ic"):
        print(f"max {name} absolute difference:", float((baseline[name] - result[name]).abs().max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save-baseline", type=Path)
    group.add_argument("--check-baseline", type=Path)
    args = parser.parse_args()
    result = run()
    print(json.dumps(result["milliseconds"], indent=2))
    print("ledger NAV:", result["ledger"]["daily_nav"].to_list())
    print("ledger trades:", len(result["ledger"]["trade_log"]))
    if args.save_baseline:
        pd.to_pickle(result, args.save_baseline)
    if args.check_baseline:
        compare(pd.read_pickle(args.check_baseline), result)


if __name__ == "__main__":
    main()
