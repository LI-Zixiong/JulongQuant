"""Dividend event coverage for the account ledger.

The ledger needs every dividend event whose ex-date or pay-date falls inside the
replay window.  The bulk archive (`dataset/raw/tushare/dividend/`) is partitioned
by ex-date and lags by months, so this script pulls the recent window directly
from Tushare by ex-date, appends it to the archive, and writes one consolidated
coverage file that the daily postprocess passes to `live_portfolio`.

Usage:
    python -m scripts.dataset.tushare_pull.dividend_events            # incremental
    python -m scripts.dataset.tushare_pull.dividend_events --start 2026-06-01 --end 2026-11-20
    python -m scripts.dataset.tushare_pull.dividend_events --dry-run
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from src.config.paths import PROCESSED
from src.pipeline.tushare_client import pro

OUT = PROCESSED / "v2" / "dividend_events.parquet"
WATERMARK = PROCESSED / "v2" / "dividend_events.watermark.json"
ARCHIVE = Path("dataset/raw/tushare/dividend")
COLUMNS = [
    "ts_code", "end_date", "ann_date", "div_proc", "stk_div", "stk_bo_rate",
    "stk_co_rate", "cash_div", "cash_div_tax", "record_date", "ex_date",
    "pay_date", "div_listdate", "imp_ann_date",
]
KEY = ["ts_code", "end_date", "ann_date", "div_proc"]


def _pull_day(day: pd.Timestamp) -> pd.DataFrame:
    for attempt in range(3):
        try:
            df = pro.dividend(ex_date=day.strftime("%Y%m%d"))
            if df is None or df.empty:
                return pd.DataFrame(columns=COLUMNS)
            return df
        except Exception as exc:  # noqa: BLE001 - transient network / rate limit
            if attempt == 2:
                raise
            print(f"  [retry] {day.date()}: {str(exc)[:80]}", flush=True)
            time.sleep(2 * (attempt + 1))
    return pd.DataFrame(columns=COLUMNS)


def _load_archive(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    if not ARCHIVE.exists():
        return pd.DataFrame(columns=COLUMNS)
    frames = []
    for path in sorted(ARCHIVE.glob("*.parquet")):
        frame = pd.read_parquet(path)
        if "ex_date" not in frame.columns or frame.empty:
            continue
        ex = pd.to_datetime(frame["ex_date"], errors="coerce")
        keep = frame[ex.between(start, end)]
        if not keep.empty:
            frames.append(keep)
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat(frames, ignore_index=True)


def _business_days(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    return list(pd.bdate_range(start, end))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=None, help="YYYY-MM-DD; default = watermark+1")
    parser.add_argument("--end", default=None, help="YYYY-MM-DD; default = today")
    parser.add_argument("--days", type=int, default=400, help="default lookback when no watermark")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    end = pd.Timestamp(args.end) if args.end else pd.Timestamp.today().normalize()
    if args.start:
        start = pd.Timestamp(args.start)
    elif WATERMARK.exists():
        raw = json.loads(WATERMARK.read_text(encoding="utf-8"))
        start = pd.Timestamp(raw["last_ex_date"]) + pd.Timedelta(days=1)
    else:
        start = end - pd.Timedelta(days=args.days)
    if start > end:
        print(f"nothing to do: start {start.date()} > end {end.date()}")
        return 0

    print(f"dividend coverage {start.date()} .. {end.date()}", flush=True)
    pulled = []
    for day in _business_days(start, end):
        frame = _pull_day(day)
        pulled.append(frame)
        time.sleep(0.12)
    fresh = pd.concat(pulled, ignore_index=True) if pulled else pd.DataFrame(columns=COLUMNS)
    print(f"  pulled rows: {len(fresh)}", flush=True)

    archive = _load_archive(start, end)
    merged = pd.concat([archive, fresh], ignore_index=True)
    for col in ("ex_date", "record_date", "pay_date"):
        merged[col] = pd.to_datetime(merged[col], errors="coerce")
    merged = merged.dropna(subset=["ex_date"])
    merged = merged[merged["ex_date"].between(start, end)]
    merged = merged.drop_duplicates(subset=KEY, keep="last").sort_values("ex_date")

    existing = pd.DataFrame()
    if args.out.exists():
        existing = pd.read_parquet(args.out)
        for col in ("ex_date", "record_date", "pay_date"):
            existing[col] = pd.to_datetime(existing[col], errors="coerce")
    combined = pd.concat([existing, merged], ignore_index=True)
    combined = combined.dropna(subset=["ex_date"]).drop_duplicates(subset=KEY, keep="last")
    combined = combined.sort_values("ex_date").reset_index(drop=True)

    window = combined["ex_date"].between(start, end)
    print(f"  coverage file rows: {len(combined)} (+{int(window.sum())} in this window), "
          f"ex_date {combined['ex_date'].min().date()} .. {combined['ex_date'].max().date()}", flush=True)
    if args.dry_run:
        print("dry run: nothing written")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(args.out, index=False)
    WATERMARK.write_text(json.dumps({
        "last_ex_date": str(combined["ex_date"].max().date()),
        "updated": str(pd.Timestamp.now()),
        "rows": len(combined),
        "window_rows": int(window.sum()),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
