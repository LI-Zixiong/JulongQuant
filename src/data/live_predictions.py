"""Read the persisted live and veto score schemas."""

from pathlib import Path

import pandas as pd

from src.data.keys import normalize_keys


def read_live_prediction(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing live prediction: {path}")
    return normalize_keys(pd.read_parquet(path))


def read_veto_prediction(path: Path | str) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"veto prediction file not found: {path}")
    veto = pd.read_parquet(path, columns=["time", "stock_id", "y_pred"]).copy()
    veto["time"] = pd.to_datetime(veto["time"])
    veto["stock_id"] = veto["stock_id"].astype(str).str.zfill(6)
    return veto
