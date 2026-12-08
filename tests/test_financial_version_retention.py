"""Financial statement archives must keep every announced version of a period.

A restatement arrives as a second row with the same (ts_code, end_date,
report_type) but a later ann_date.  The archive primary key therefore has to
include ann_date; otherwise the older row is silently overwritten and an as-of
replay can never see what was public on the first disclosure date.
"""
from __future__ import annotations

import pandas as pd
import pytest

from scripts.dataset.tushare_pull.common import PRIMARY_KEYS, _merge_into


@pytest.mark.parametrize("iface", ["income", "balancesheet", "cashflow"])
def test_statement_keys_include_ann_date(iface: str) -> None:
    assert "ann_date" in PRIMARY_KEYS[iface]


def test_merge_keeps_original_and_restated_row(tmp_path) -> None:
    path = tmp_path / "income" / "2020-04.parquet"
    original = pd.DataFrame({
        "ts_code": ["600518.SH"], "end_date": ["20181231"], "report_type": ["1"],
        "ann_date": ["20190430"], "revenue": [2.6e10],
    })
    _merge_into(path, original, PRIMARY_KEYS["income"])

    restated = pd.DataFrame({
        "ts_code": ["600518.SH"], "end_date": ["20181231"], "report_type": ["1"],
        "ann_date": ["20200618"], "revenue": [1.7e10],
    })
    _merge_into(path, restated, PRIMARY_KEYS["income"])

    out = pd.read_parquet(path)
    assert len(out) == 2
    assert sorted(out["ann_date"]) == ["20190430", "20200618"]
    assert out.set_index("ann_date")["revenue"].loc["20190430"] == 2.6e10


def test_merge_still_dedupes_identical_announcement(tmp_path) -> None:
    path = tmp_path / "income" / "2020-04.parquet"
    row = pd.DataFrame({
        "ts_code": ["000001.SZ"], "end_date": ["20181231"], "report_type": ["1"],
        "ann_date": ["20190307"], "revenue": [1.0e10],
    })
    _merge_into(path, row, PRIMARY_KEYS["income"])
    _merge_into(path, row, PRIMARY_KEYS["income"])

    out = pd.read_parquet(path)
    assert len(out) == 1
