"""B4 acceptance: data-quality guards must fail loudly, not silently degrade."""

import numpy as np
import pandas as pd
import pytest

from src.pipeline.factor_panel import (
    FactorPanelConfig,
    run_factor_panel_checks,
    winsorize_zscore,
)

CONFIG = FactorPanelConfig()


def _frame(values: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "time": pd.to_datetime(["2024-01-02"] * len(values)),
            "stock_id": [f"{i:06d}" for i in range(len(values))],
            "F001SIZE_raw": values,
        }
    )


def test_missing_raw_column_raises() -> None:
    df = _frame([1.0, 2.0, 3.0])
    with pytest.raises(KeyError, match="F002LIQ_raw"):
        winsorize_zscore(df, ["F002LIQ"], CONFIG)


def test_allow_missing_whitelist_skips() -> None:
    df = _frame([1.0, 2.0, 3.0])
    out = winsorize_zscore(df, ["F002LIQ"], CONFIG, allow_missing=frozenset({"F002LIQ"}))
    assert "F002LIQ" not in out.columns


def test_all_nan_factor_raises_before_fillna() -> None:
    df = _frame([np.nan] * 10)
    with pytest.raises(ValueError, match="NaN for 100.0% of rows"):
        winsorize_zscore(df, ["F001SIZE"], CONFIG)


def test_partial_nan_is_filled_and_warned(capsys: pytest.CaptureFixture[str]) -> None:
    df = _frame([1.0, 2.0, 3.0, 4.0, np.nan, np.nan])
    out = winsorize_zscore(df, ["F001SIZE"], CONFIG)
    assert out["F001SIZE"].notna().all()
    assert "NaN before fillna" in capsys.readouterr().out


def test_audit_measures_missing_on_raw_basis() -> None:
    n = 4
    panel = pd.DataFrame(
        {
            "time": pd.to_datetime(["2024-01-02"] * n),
            "stock_id": [f"{i:06d}" for i in range(n)],
            "F001SIZE_raw": [1.0, np.nan, np.nan, 4.0],
            "F001SIZE": [0.0, 0.0, 0.0, 0.0],
        }
    )
    audit = run_factor_panel_checks(panel, CONFIG, ["F001SIZE"])
    assert audit["factor_missing_rate"]["F001SIZE"] == pytest.approx(0.5)
    assert audit["factor_missing_rate_basis"] == "raw"
