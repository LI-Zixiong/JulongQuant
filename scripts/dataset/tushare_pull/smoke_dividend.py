"""Isolated smoke test for the fixed dividend merge logic.

Pulls nothing itself; consumes the 5 stocks staged by
`by_stock --only dividend --smoke` and runs the REAL chunk_save path into a
throwaway directory, asserting:
  1. no rows are collapsed by the primary key;
  2. every empty-ex_date row lands in _unknown (not silently dropped);
  3. no 实施-with-ex_date row sits in _unknown;
  4. no duplicate primary keys inside any partition;
  5. every 实施 row without ex_date has a record_date/imp_ann_date fallback.

Usage:
    python -m scripts.dataset.tushare_pull.by_stock --only dividend --smoke
    python -m scripts.dataset.tushare_pull.smoke_dividend
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

import scripts.dataset.tushare_pull.common as common

SMOKE_OUT = Path("temp/smoke_dividend_out")


def main() -> None:
    staging = common.RAW_ROOT / "_staging" / "dividend"
    files = sorted(staging.glob("*.parquet"))
    if not files:
        raise SystemExit("no staging files; run by_stock --only dividend --smoke first")

    frames = [pd.read_parquet(f) for f in files]
    all_df = pd.concat(frames, ignore_index=True)
    print(f"staging rows: {len(all_df)} from {len(files)} stocks")

    # Route chunk_save to a throwaway directory without touching the real store.
    common.RAW_ROOT = SMOKE_OUT
    if SMOKE_OUT.exists():
        shutil.rmtree(SMOKE_OUT)
    common.chunk_save(all_df, "dividend", "ex_date",
                      common.PRIMARY_KEYS["dividend"])

    out = SMOKE_OUT / "dividend"
    merged = pd.concat(
        [pd.read_parquet(f) for f in sorted(out.glob("*.parquet"))],
        ignore_index=True,
    )
    key = common.PRIMARY_KEYS["dividend"]

    failures: list[str] = []

    # 1. No collapse: merged rows == staging rows (dedup must be a no-op here).
    if len(merged) != len(all_df):
        failures.append(
            f"rows collapsed: staging={len(all_df)} merged={len(merged)}")

    # 2. All empty-ex_date rows preserved in _unknown.
    empty = all_df["ex_date"].isna().sum()
    unknown = pd.read_parquet(out / "_unknown.parquet")
    if len(unknown) != empty:
        failures.append(f"_unknown={len(unknown)} vs empty-ex_date={empty}")

    # 3. No implemented-with-ex_date rows in _unknown.
    imp_unknown = unknown[
        (unknown["div_proc"] == "实施") & unknown["ex_date"].notna()
    ]
    if not imp_unknown.empty:
        failures.append(f"{len(imp_unknown)} implemented rows with ex_date in _unknown")

    # 4. No duplicate primary keys in any partition.
    dups = int(merged.duplicated(key).sum())
    if dups:
        failures.append(f"{dups} duplicate primary keys after merge")

    # 5. Implemented rows without ex_date have a fallback date.
    imp_no_ex = unknown[(unknown["div_proc"] == "实施") & unknown["ex_date"].isna()]
    no_fallback = imp_no_ex[
        imp_no_ex["record_date"].isna() & imp_no_ex["imp_ann_date"].isna()
    ]
    if not imp_no_ex.empty and not no_fallback.empty:
        failures.append(
            f"{len(no_fallback)} implemented rows lack both record_date and imp_ann_date")

    print(f"merged rows: {len(merged)} | _unknown rows: {len(unknown)} "
          f"(empty-ex_date={empty}) | implemented-no-ex_date: {len(imp_no_ex)}")
    print(f"partitions: {sorted(p.name for p in out.glob('*.parquet'))}")
    print()
    if failures:
        print("SMOKE FAILED:")
        for f in failures:
            print("  -", f)
        raise SystemExit(1)
    print("SMOKE PASSED: fixed dividend primary key preserves all rows.")


if __name__ == "__main__":
    main()
