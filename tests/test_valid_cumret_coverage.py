"""B3 acceptance: valid cumret must cover stocks that have no next-day row."""

import numpy as np
import pandas as pd

from src.train.train_torch import _compute_valid_cumret


def _meta(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_missing_next_day_row_counts_as_zero() -> None:
    meta = _meta(
        [
            {"time": "2024-01-02", "stock_id": "000001", "ret_daily": 0.0},
            {"time": "2024-01-02", "stock_id": "000002", "ret_daily": 0.0},
            {"time": "2024-01-03", "stock_id": "000001", "ret_daily": 0.10},
        ]
    )
    y_pred = np.array([2.0, 1.0, 0.5])
    result = _compute_valid_cumret(
        y_true=np.zeros(3), y_pred=y_pred, meta=meta, date_col="time", top_n=2
    )
    assert result["n_dates"] == 1
    assert np.isclose(result["cumret"], 0.05), result
    assert np.isclose(result["fwd_coverage"], 0.5), result
    assert result["missing_fwd"] == 1


def test_full_coverage_unchanged() -> None:
    meta = _meta(
        [
            {"time": "2024-01-02", "stock_id": "000001", "ret_daily": 0.0},
            {"time": "2024-01-03", "stock_id": "000001", "ret_daily": 0.10},
        ]
    )
    result = _compute_valid_cumret(
        y_true=np.zeros(2),
        y_pred=np.array([1.0, 0.0]),
        meta=meta,
        date_col="time",
        top_n=1,
    )
    assert np.isclose(result["cumret"], 0.10), result
    assert np.isclose(result["fwd_coverage"], 1.0), result
    assert result["missing_fwd"] == 0


def test_empty_meta_returns_zeros() -> None:
    result = _compute_valid_cumret(
        y_true=np.zeros(2),
        y_pred=np.array([1.0, 0.0]),
        meta=_meta([{"time": "2024-01-02", "ret_daily": 0.0}] * 2),
        date_col="time",
        top_n=1,
    )
    assert result["fwd_coverage"] == 0.0
    assert result["missing_fwd"] == 0
    assert np.isnan(result["cumret"])
