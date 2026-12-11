"""Read execution prices from the configured live store or a panel snapshot."""

from pathlib import Path

import pandas as pd

from src.data.keys import normalize_keys
from src.pipeline.live_store import LiveStore

OPTIONAL_PRICE_COLUMNS = (
    "up_limit", "high_limit", "limit_up_price", "down_limit", "low_limit",
    "limit_down_price", "is_paused", "paused", "suspend", "suspended",
    "is_suspended", "trade_status", "is_st", "st", "risk_warning",
)


def load_prices(path: Path, start: pd.Timestamp, store: LiveStore | None = None) -> pd.DataFrame:
    if store is not None and store.exists():
        prices = store.read("base_panel", start=start)
        required = {"time", "stock_id", "close", "pre_close"}
        missing = required - set(prices.columns)
        if not missing:
            return prices[prices["time"] >= start].copy()
    try:
        import pyarrow.parquet as pq
        available = set(pq.ParquetFile(path).schema.names)
        columns = [c for c in ("time", "stock_id", "close", "pre_close", *OPTIONAL_PRICE_COLUMNS)
                   if c in available]
        prices = pd.read_parquet(path, columns=columns)
    except Exception:
        prices = pd.read_parquet(path)
    required = {"time", "stock_id", "close", "pre_close"}
    missing = required - set(prices.columns)
    if missing:
        raise ValueError(f"Unified panel missing price columns: {sorted(missing)}")
    prices = normalize_keys(prices)
    return prices[prices["time"] >= start].copy()
