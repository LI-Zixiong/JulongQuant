from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.pipeline.prediction_coverage import (
    CoverageGap,
    PredictionCoverageError,
    coverage_gaps,
    ensure_coverage,
    prediction_dates,
    trading_dates,
)

DATES = [pd.Timestamp("2026-08-03"), pd.Timestamp("2026-08-04"),
         pd.Timestamp("2026-08-05")]


def _write_predictions(exp_dir: Path, model: str,
                       dates: list[pd.Timestamp]) -> None:
    exp_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {"time": date, "stock_id": f"{index:06d}", "y_pred": 0.1}
        for date in dates
        for index in range(2)
    ]
    pd.DataFrame(rows).to_parquet(
        exp_dir / f"predictions_live_{model}.parquet", index=False,
    )


def _write_prices(path: Path) -> None:
    rows = [{"time": date, "stock_id": "000001"} for date in DATES]
    pd.DataFrame(rows).to_parquet(path, index=False)


def test_prediction_dates_ignores_missing_file(tmp_path: Path) -> None:
    assert prediction_dates(tmp_path, "ghost") == set()


def test_gaps_reports_the_exact_model_day(tmp_path: Path) -> None:
    _write_predictions(tmp_path, "alpha", DATES)
    _write_predictions(tmp_path, "beta", [DATES[0], DATES[2]])
    gaps = coverage_gaps(tmp_path, ("alpha", "beta"), DATES)
    assert len(gaps) == 1
    assert gaps[0].model == "beta"
    assert gaps[0].missing_dates == (DATES[1],)
    assert "1 missing day" in gaps[0].describe()


def test_missing_model_file_covers_every_day(tmp_path: Path) -> None:
    _write_predictions(tmp_path, "alpha", DATES)
    gaps = coverage_gaps(tmp_path, ("alpha", "never-run"), DATES)
    assert gaps == [CoverageGap(model="never-run",
                                missing_dates=tuple(DATES))]


def test_complete_coverage_passes_and_reports_window(tmp_path: Path) -> None:
    _write_predictions(tmp_path, "alpha", DATES)
    prices = tmp_path / "prices.parquet"
    _write_prices(prices)
    info = ensure_coverage(
        tmp_path, ("alpha",), DATES[0], DATES[-1], price_path=prices,
    )
    assert info["trade_days"] == 3
    assert info["first_date"] == "2026-08-03"
    assert info["last_date"] == "2026-08-05"


def test_ensure_coverage_raises_with_backfill_hint(tmp_path: Path) -> None:
    _write_predictions(tmp_path, "alpha", [DATES[0]])
    prices = tmp_path / "prices.parquet"
    _write_prices(prices)
    with pytest.raises(PredictionCoverageError) as caught:
        ensure_coverage(
            tmp_path, ("alpha",), DATES[0], DATES[-1], price_path=prices,
        )
    message = str(caught.value)
    assert "alpha: 2 missing day(s)" in message
    assert "Rerun the prediction step" in message
    assert caught.value.gaps[0].missing_dates == (DATES[1], DATES[2])


def test_trading_dates_uses_price_file_when_store_is_absent(tmp_path: Path) -> None:
    prices = tmp_path / "prices.parquet"
    _write_prices(prices)
    assert trading_dates(DATES[0], DATES[1], price_path=prices) == DATES[:2]
    assert trading_dates(DATES[0], None, price_path=prices) == DATES
    with pytest.raises(ValueError, match="cannot resolve the trading calendar"):
        trading_dates(DATES[0], DATES[-1])
