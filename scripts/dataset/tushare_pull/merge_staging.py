"""Merge per-stock staging files into monthly parquet (primary-key de-dup).

Usage:
    python -m scripts.dataset.tushare_pull.merge_staging [--only income]
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from scripts.dataset.tushare_pull.common import (
    RAW_ROOT, PRIMARY_KEYS, chunk_save,
)

# interface -> chunk_key for partitioning
CHUNK_KEYS = {
    "income": "end_date",
    "balancesheet": "end_date",
    "cashflow": "end_date",
    "namechange": "start_date",
    "dividend": "ex_date",
    "forecast": "end_date",
    "express": "end_date",
    "stk_holdernumber": "end_date",
    "share_float": "float_date",
    "pledge_stat": "end_date",
}


def merge_one(interface: str) -> int:
    staging = RAW_ROOT / "_staging" / interface
    if not staging.exists():
        return 0
    files = sorted(staging.glob("*.parquet"))
    if not files:
        return 0
    frames = [pd.read_parquet(f) for f in files]
    all_df = pd.concat(frames, ignore_index=True)
    chunk_save(all_df, interface, CHUNK_KEYS[interface],
               PRIMARY_KEYS.get(interface))
    # Remove consumed staging files
    for f in files:
        f.unlink()
    if not any(staging.iterdir()):
        staging.rmdir()
    return len(files)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=None)
    args = parser.parse_args()
    interfaces = [args.only] if args.only else list(CHUNK_KEYS)
    for name in interfaces:
        n = merge_one(name)
        print(f"{name}: merged {n} staging files", flush=True)
    # Clean empty _staging root
    root = RAW_ROOT / "_staging"
    if root.exists() and not any(root.iterdir()):
        root.rmdir()
    print("\nmerge complete.", flush=True)


if __name__ == "__main__":
    main()
