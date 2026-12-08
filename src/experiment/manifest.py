"""Machinery for the reproducible run contract in ``run_manifest.json``.

A manifest is only useful for attribution if it pins the things a retrain must
reproduce bit-for-bit: the panel file (hash), the ordered feature list each model
consumed, the industry mapping, the strategy parameters, and the prediction
files produced.  Everything here is read-only and returns plain dicts.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


def file_sha256(path: str | Path, chunk_bytes: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_parquet(
    path: str | Path,
    *,
    date_col: str = "time",
    stock_col: str | None = "stock_id",
) -> dict:
    """Hash + shape + span of a panel file. Reads only the needed columns."""
    path = Path(path)
    meta = pq.ParquetFile(path).metadata
    out: dict = {
        "path": str(path),
        "sha256": file_sha256(path),
        "rows": int(meta.num_rows),
        "bytes": int(path.stat().st_size),
    }
    names = set(meta.schema.names)
    cols = [c for c in (date_col, stock_col) if c in names]
    if date_col in names:
        dates = pd.read_parquet(path, columns=[date_col])
        span = pd.to_datetime(dates[date_col])
        out["date_min"] = str(span.min())
        out["date_max"] = str(span.max())
        out["n_dates"] = int(span.nunique())
    if stock_col and stock_col in names and cols:
        stocks = pd.read_parquet(path, columns=[stock_col])
        out["n_stocks"] = int(stocks[stock_col].astype(str).nunique())
    return out


def build_run_contract(
    *,
    data_path: str | Path,
    features: dict[str, list[str]],
    strategy: dict,
) -> dict:
    """Contract block stored at run start.

    ``features`` maps model name to the ordered feature list it consumed — the
    column order is part of the model, especially for DLinear/sequence models.
    """
    ordered = {name: list(cols) for name, cols in features.items()}
    return {
        "data": fingerprint_parquet(data_path),
        "features": ordered,
        "feature_counts": {name: len(cols) for name, cols in ordered.items()},
        "strategy": dict(strategy),
    }


def add_industry_contract(contract: dict, mapping_path: str | Path | None) -> dict:
    if mapping_path is None:
        contract["industry_mapping"] = None
        return contract
    path = Path(mapping_path)
    if not path.exists():
        contract["industry_mapping"] = {"path": str(path), "exists": False}
        return contract
    import json

    payload = json.loads(path.read_text(encoding="utf-8"))
    ids = payload.get("id_to_code", payload) if isinstance(payload, dict) else payload
    contract["industry_mapping"] = {
        "path": str(path),
        "exists": True,
        "sha256": file_sha256(path),
        "n_ids": len(ids),
        "ind_rank": payload.get("ind_rank") if isinstance(payload, dict) else None,
    }
    return contract


def add_prediction_contract(contract: dict, predictions: dict[str, str | Path]) -> dict:
    contract["predictions"] = {
        name: fingerprint_parquet(path)
        for name, path in predictions.items()
        if Path(path).exists()
    }
    return contract
