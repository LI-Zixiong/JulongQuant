"""腿权重的归一化与加权得分（不依赖真实预测文件）。"""
from __future__ import annotations

import pandas as pd
import pytest

from src.portfolio.live_scores import _combine_leg_score


def _frame() -> pd.DataFrame:
    return pd.DataFrame({
        "time": pd.to_datetime(["2026-12-08"] * 3),
        "stock_id": ["000001", "000002", "000003"],
        "a_rank": [1.0, 0.5, 0.0],
        "b_rank": [0.0, 0.5, 1.0],
    })


def test_equal_weight_is_mean() -> None:
    df = _combine_leg_score(_frame(), ("a", "b"), None)
    assert list(df["ew_score"]) == [0.5, 0.5, 0.5]


def test_weights_are_renormalised() -> None:
    df = _combine_leg_score(_frame(), ("a", "b"), {"a": 3.0, "b": 1.0})
    assert list(df["ew_score"]) == pytest.approx([0.75, 0.5, 0.25])


def test_zero_weight_ignores_leg() -> None:
    df = _combine_leg_score(_frame(), ("a", "b"), {"a": 1.0, "b": 0.0})
    assert list(df["ew_score"]) == [1.0, 0.5, 0.0]


def test_all_zero_raises() -> None:
    with pytest.raises(ValueError):
        _combine_leg_score(_frame(), ("a", "b"), {"a": 0.0, "b": 0.0})
