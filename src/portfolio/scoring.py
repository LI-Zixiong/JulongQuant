"""Causal transformations of prediction scores."""

from typing import Iterable

import pandas as pd


def smooth_predictions(df: pd.DataFrame, model_cols: Iterable[str], window: int) -> pd.DataFrame:
    """Apply causal per-stock trailing rolling mean to model predictions.

    window=1 is the raw prediction. The operation uses only current and past
    predictions for the same stock, so it does not introduce future leakage.
    """
    if window < 1:
        raise ValueError(f"smooth window must be >= 1, got {window}")

    out = df.sort_values(["stock_id", "time"]).reset_index(drop=True).copy()
    if window == 1:
        return out.sort_values(["time", "stock_id"]).reset_index(drop=True)

    groups = out.groupby("stock_id", sort=False, observed=True)
    for col in model_cols:
        if groups.ngroups:
            rolled = groups[col].rolling(window, min_periods=1).mean()
            out[col] = rolled.droplevel(0)
        else:
            # GroupBy.rolling requires at least one group. Preserve transform's
            # empty and all-missing-key results, including their dtypes.
            out[col] = out.groupby("stock_id", sort=False)[col].transform(
                lambda x: x.rolling(window, min_periods=1).mean()
            )
    return out.sort_values(["time", "stock_id"]).reset_index(drop=True)
