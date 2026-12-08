"""Batch 2: pull per-stock interfaces (10 financial/event interfaces).

Resumable by per-stock watermark (end date), with a look-back overlap window
to absorb Tushare-side revisions.  Interfaces without time params re-pull
their full history each run (watermark records last refresh time only).

Usage:
    python -m scripts.dataset.tushare_pull.by_stock --start 20120101 [--smoke]
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from src.pipeline.tushare_client import pro
from scripts.dataset.tushare_pull.common import (
    RAW_ROOT, PRIMARY_KEYS, Progress, RateLimiter, call_with_retry,
    load_progress, save_progress,
)

LOOKBACK_DAYS = 60
SAVE_EVERY = 25


def stock_universe() -> list[str]:
    """All A-share codes (L/D/P/G) from stock_basic raw pull."""
    path = RAW_ROOT / "stock_basic" / "all.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"stock_basic not pulled yet: {path}. Run misc first.")
    df = pd.read_parquet(path)
    return sorted(df["ts_code"].astype(str).unique())


def interface_specs(start: str, end: str) -> dict[str, dict]:
    """fn(code, start, end); time_aware=False interfaces ignore start/end
    and re-pull full history each run."""
    return {
        "income": dict(fn=lambda c, s, e: pro.income(
            ts_code=c, start_date=s, end_date=e, report_type="1"),
            chunk_key="end_date", time_aware=True),
        "balancesheet": dict(fn=lambda c, s, e: pro.balancesheet(
            ts_code=c, start_date=s, end_date=e, report_type="1"),
            chunk_key="end_date", time_aware=True),
        "cashflow": dict(fn=lambda c, s, e: pro.cashflow(
            ts_code=c, start_date=s, end_date=e, report_type="1"),
            chunk_key="end_date", time_aware=True),
        "namechange": dict(fn=lambda c, s, e: pro.namechange(
            ts_code=c, start_date=s, end_date=e),
            chunk_key="start_date", time_aware=True),
        "forecast": dict(fn=lambda c, s, e: pro.forecast(
            ts_code=c, start_date=s, end_date=e),
            chunk_key="end_date", time_aware=True),
        "express": dict(fn=lambda c, s, e: pro.express(
            ts_code=c, start_date=s, end_date=e),
            chunk_key="end_date", time_aware=True),
        "stk_holdernumber": dict(fn=lambda c, s, e: pro.stk_holdernumber(
            ts_code=c, start_date=s, end_date=e),
            chunk_key="end_date", time_aware=True),
        "dividend": dict(fn=lambda c, s, e: pro.dividend(ts_code=c),
            chunk_key="ex_date", time_aware=False),
        "share_float": dict(fn=lambda c, s, e: pro.share_float(ts_code=c),
            chunk_key="float_date", time_aware=True),
        "pledge_stat": dict(fn=lambda c, s, e: pro.pledge_stat(ts_code=c),
            chunk_key="end_date", time_aware=False),
    }


def save_staging(frame, interface: str, code: str) -> bool:
    """Write one stock's raw rows to a staging parquet (no merge yet)."""
    if frame is None or frame.empty:
        return False
    d = RAW_ROOT / "_staging" / interface
    d.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(d / f"{code}.parquet", index=False)
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="20120101")
    parser.add_argument("--end", default=None)
    parser.add_argument("--smoke", action="store_true",
                        help="pull only 5 sample stocks")
    parser.add_argument("--only", default=None)
    args = parser.parse_args()
    if args.end is None:
        args.end = datetime.now().strftime("%Y%m%d")

    stocks = stock_universe()
    if args.smoke:
        stocks = [s for s in stocks if s.startswith(("000001", "600000",
                                                     "300750", "688981",
                                                     "002415"))][:5]
    print(f"stocks: {len(stocks)}", flush=True)

    specs = interface_specs(args.start, args.end)
    if args.only:
        specs = {args.only: specs[args.only]}

    limiter = RateLimiter()
    end_ts = pd.Timestamp(args.end)
    for name, spec in specs.items():
        progress_path = RAW_ROOT / f"{name}.progress.json"
        watermarks = load_progress(progress_path, "stocks")
        if not isinstance(watermarks, dict):
            watermarks = {}
        todo = []
        for code in stocks:
            wm = watermarks.get(code, "")
            if spec["time_aware"] and wm and wm >= args.end:
                continue
            todo.append(code)
        print(f"\n=== {name}: {len(todo)} remaining "
              f"(total {len(stocks)}) ===", flush=True)
        prog = Progress(name, len(todo), every=100)
        saved_count = 0
        for code in todo:
            wm = watermarks.get(code, "")
            if spec["time_aware"] and wm:
                start_dt = pd.Timestamp(wm) - timedelta(days=LOOKBACK_DAYS)
                s = max(pd.Timestamp(args.start), start_dt).strftime("%Y%m%d")
            else:
                s = args.start
            try:
                df = call_with_retry(spec["fn"], code, s, args.end)
                save_staging(df, name, code)
                if df is None or df.empty:
                    (RAW_ROOT / f"{name}.empty.txt").open("a",
                                                          encoding="utf-8").write(
                        f"{code}\t{s}\t{args.end}\n")
            except Exception as exc:  # noqa: BLE001
                print(f"  FAIL {name} {code}: {exc}", flush=True)
                (RAW_ROOT / f"{name}.errors.txt").open("a", encoding="utf-8").write(
                    f"{code}\t{exc}\n")
                continue  # NOT marked done: retried on next run
            watermarks[code] = args.end
            saved_count += 1
            if saved_count % SAVE_EVERY == 0:
                try:
                    save_progress(progress_path, "stocks", watermarks)
                except Exception as exc:  # noqa: BLE001 - staleness is resumable
                    print(f"  [warn] progress save failed (resumable): {exc}",
                          flush=True)
            prog.tick()
            limiter.wait()
        try:
            save_progress(progress_path, "stocks", watermarks)
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] final progress save failed (resumable): {exc}",
                  flush=True)
    print("\nby_stock pull complete. Run merge_staging.py to build monthly "
          "parquet files.", flush=True)


if __name__ == "__main__":
    main()
