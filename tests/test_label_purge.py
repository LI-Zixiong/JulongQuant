"""Per-row label purge across split boundaries."""

import numpy as np
import pandas as pd
import pytest

from src.experiment.data import attach_label_end
from src.experiment.split import (
    purge_cross_boundary_labels,
    split_panel_by_date_ratio,
)


def _panel(dates: pd.DatetimeIndex, stocks, drop=None) -> pd.DataFrame:
    frames = []
    for stock in stocks:
        df = pd.DataFrame(
            {
                "time": dates,
                "stock_id": stock,
                "close": np.arange(len(dates), dtype="float64") + 10.0,
            }
        )
        if drop is not None:
            df = df.drop(index=list(drop) if stock == "000002" else [])
        frames.append(df)
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.sort_values(["stock_id", "time"]).reset_index(drop=True)
    panel["5d_next_raw"] = panel.groupby("stock_id")["close"].transform(
        lambda x: x.shift(-5) / x - 1
    )
    panel["label_end"] = attach_label_end(panel, "time", "stock_id", "5d_next_raw")
    return panel


def test_label_end_matches_target_arithmetic():
    dates = pd.bdate_range("2024-01-01", periods=40)
    panel = _panel(dates, ["000001", "000002"])

    sample = panel.dropna(subset=["label_end"]).iloc[::7]
    close_at_end = np.array(
        [panel.loc[(panel.stock_id == r.stock_id) & (panel.time == r.label_end), "close"].iloc[0]
         for r in sample.itertuples()]
    )
    expected = close_at_end / sample["close"].to_numpy() - 1
    np.testing.assert_allclose(sample["5d_next_raw"].to_numpy(), expected, rtol=1e-12)


def test_ratio_split_drops_train_rows_settling_in_valid():
    dates = pd.bdate_range("2024-01-01", periods=60)
    panel = _panel(dates, ["000001", "000002", "000003"])
    valid_start = dates[int(len(dates) * 0.6)]

    train, valid, test, _, _ = split_panel_by_date_ratio(
        panel,
        date_col="time",
        stock_col="stock_id",
        split_ratio=(0.6, 0.2, 0.2),
        purge=0,
        label_end_col="label_end",
    )

    assert (train["label_end"] < valid_start).all()
    test_start = dates[int(len(dates) * 0.8)]
    assert (valid["label_end"] < test_start).all()
    assert (test["label_end"] <= dates[-1]).all()


def test_suspended_stock_label_spanning_boundary_is_dropped():
    dates = pd.bdate_range("2024-01-01", periods=60)
    suspended = list(range(20, 45))
    panel = _panel(dates, ["000001", "000002"], drop=suspended)
    valid_start = dates[int(len(dates) * 0.6)]

    unpurged, _, _, _, _ = split_panel_by_date_ratio(
        panel,
        date_col="time",
        stock_col="stock_id",
        split_ratio=(0.6, 0.2, 0.2),
        purge=0,
    )
    assert (unpurged["label_end"] >= valid_start).any()

    train, valid, _, _, _ = split_panel_by_date_ratio(
        panel,
        date_col="time",
        stock_col="stock_id",
        split_ratio=(0.6, 0.2, 0.2),
        purge=0,
        label_end_col="label_end",
    )
    assert len(train) < len(unpurged)
    assert (train["label_end"] < valid_start).all()
    assert (valid["label_end"] <= dates[-1]).all()


def test_missing_label_end_column_raises():
    dates = pd.bdate_range("2024-01-01", periods=30)
    panel = _panel(dates, ["000001"])
    panel = panel.drop(columns=["label_end"])

    with pytest.raises(ValueError, match="label_end"):
        split_panel_by_date_ratio(
            panel,
            date_col="time",
            stock_col="stock_id",
            split_ratio=(0.6, 0.2, 0.2),
            label_end_col="label_end",
        )


def test_purge_helper_keeps_null_label_end_out_of_train():
    train = pd.DataFrame({"label_end": pd.to_datetime(["2024-01-02", None])})
    valid = pd.DataFrame({"label_end": pd.to_datetime(["2024-01-04"])})
    test = pd.DataFrame({"label_end": pd.to_datetime(["2024-01-06"])})

    out_train, out_valid, out_test = purge_cross_boundary_labels(
        train,
        valid,
        test,
        label_end_col="label_end",
        valid_start=pd.Timestamp("2024-01-03"),
        test_start=pd.Timestamp("2024-01-04"),
        last_price_date=pd.Timestamp("2024-01-05"),
    )

    assert len(out_train) == 1
    assert len(out_valid) == 0
    assert len(out_test) == 0


def test_boundaries_split_keeps_last_settled_signal_date():
    """With per-row label_end the tail clamp must not double-count the horizon."""
    import pandas as pd

    from src.experiment.split import split_panel_by_dates

    dates = pd.bdate_range("2024-01-01", periods=40)
    rows = []
    for i, d in enumerate(dates):
        rows.append({"time": d, "stock_id": "000001", "label_end": dates[min(i + 5, 39)]})
    df = pd.DataFrame(rows)

    _, _, test_df, _, _ = split_panel_by_dates(
        df=df,
        date_col="time",
        stock_col="stock_id",
        boundaries=("2024-01-01", "2024-01-10", "2024-01-10", "2024-01-20",
                    "2024-01-20", "2024-02-28"),
        purge=2,
        target_horizon=5,
        label_end_col="label_end",
        last_price_date=dates[-1],
    )

    assert not test_df.empty
    # label_end is capped at the last date, so every test row settles
    # within the panel and the naive horizon clamp would have cut 5 days.
    assert test_df["time"].max() == dates[-1]
