"""Tests for LiveStore.remove_dates (data-correction generation)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "live_store_under_test", ROOT / "src/pipeline/live_store.py"
)
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _module
_spec.loader.exec_module(_module)
LiveStore = _module.LiveStore


def _frame(dates, n=5) -> pd.DataFrame:
    rows = []
    for d in dates:
        for i in range(n):
            rows.append({
                "time": pd.Timestamp(d),
                "stock_id": f"{i:06d}",
                "value": float(i),
            })
    return pd.DataFrame(rows)


@pytest.fixture()
def store(tmp_path: Path) -> LiveStore:
    s = LiveStore(tmp_path)
    s.bootstrap({
        "base_panel": _frame(["2026-07-30", "2026-07-31", "2026-08-03"]),
        "factor_panel": _frame(["2026-07-31", "2026-08-03"], n=4),
    })
    return s


def test_remove_last_date_rolls_back_watermark(store: LiveStore) -> None:
    with store.begin() as txn:
        txn.remove_dates("base_panel", ["2026-08-03"])
        txn.commit(metadata={"operation": "test_remove"})

    assert store.pointer().generation == 2
    assert store.latest_date("base_panel") == pd.Timestamp("2026-07-31")
    base = store.read("base_panel")
    assert set(base["time"].dt.date) == {pd.Timestamp("2026-07-30").date(),
                                         pd.Timestamp("2026-07-31").date()}


def test_remove_partial_month_keeps_partition_and_watermark(store: LiveStore) -> None:
    with store.begin() as txn:
        txn.remove_dates("base_panel", ["2026-07-30"])
        txn.commit(metadata={"operation": "test_remove_partial"})

    assert store.latest_date("base_panel") == pd.Timestamp("2026-08-03")
    base = store.read("base_panel")
    assert set(base["time"].dt.date) == {pd.Timestamp("2026-07-31").date(),
                                         pd.Timestamp("2026-08-03").date()}


def test_remove_empty_partition_drops_mapping(store: LiveStore) -> None:
    with store.begin() as txn:
        txn.remove_dates("factor_panel", ["2026-08-03"])
        txn.commit(metadata={"operation": "test_remove_factor"})

    assert store.latest_date("factor_panel") == pd.Timestamp("2026-07-31")
    factor = store.read("factor_panel")
    assert set(factor["time"].dt.date) == {pd.Timestamp("2026-07-31").date()}


def test_remove_dates_does_not_touch_other_datasets(store: LiveStore) -> None:
    with store.begin() as txn:
        txn.remove_dates("base_panel", ["2026-08-03"])
        txn.commit(metadata={"operation": "test_remove_isolated"})

    factor = store.read("factor_panel")
    assert set(factor["time"].dt.date) == {pd.Timestamp("2026-07-31").date(),
                                           pd.Timestamp("2026-08-03").date()}
