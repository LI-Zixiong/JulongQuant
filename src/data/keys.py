"""Normalize the stock and date keys shared by live and research readers."""

import pandas as pd


def normalize_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize time and stock_id keys for safe joins."""
    out = df.copy()
    out["time"] = pd.to_datetime(out["time"]).dt.normalize()
    out["stock_id"] = out["stock_id"].astype(str).str.strip().str.zfill(6)
    return out
