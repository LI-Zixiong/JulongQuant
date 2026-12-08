"""Industry id mapping must be fit on train only."""

import numpy as np
import pandas as pd

from src.experiment.industry import (
    UNKNOWN_ID,
    apply_industry_ids,
    build_industry_mapping,
    describe_industry_coverage,
)


def _frame(industry_values, stock_ids=None):
    n = len(industry_values)
    return pd.DataFrame(
        {
            "time": pd.bdate_range("2024-01-01", periods=n),
            "stock_id": stock_ids or [f"{i:06d}" for i in range(n)],
            "industry_sw": industry_values,
        }
    )


def test_mapping_uses_train_only_and_flags_unseen():
    train = _frame([1.0, 2.0, 1.0])
    valid = _frame([1.0, 3.0])
    test = _frame([2.0, np.nan])

    ind_to_id, n_ids, coverage = build_industry_mapping(train, valid, test)

    assert ind_to_id == {1: 1, 2: 2}
    assert n_ids == 3
    assert coverage["train"]["unseen"] == 0
    assert coverage["valid"] == {"rows": 2, "unseen": 1, "unseen_ratio": 0.5}
    assert coverage["test"] == {"rows": 1, "unseen": 0, "unseen_ratio": 0.0}


def test_apply_maps_unseen_and_missing_to_unknown():
    ind_to_id = {1: 1, 2: 2}
    df = _frame([1.0, 3.0, np.nan])

    apply_industry_ids(df, ind_to_id)

    assert df["industry_id"].tolist() == [1, UNKNOWN_ID, UNKNOWN_ID]
    assert str(df["industry_id"].dtype) == "int64"


def test_empty_train_yields_no_mapping():
    ind_to_id, n_ids, coverage = build_industry_mapping(_frame([np.nan, np.nan]))
    assert ind_to_id == {}
    assert n_ids == 0
    assert coverage == {}


def test_coverage_description_reports_unseen_ratio():
    _, _, coverage = build_industry_mapping(_frame([1.0]), _frame([1.0, 9.0]))
    text = describe_industry_coverage("lightgbm", coverage)
    assert "valid=1/2(50.0000%)" in text
