"""Batch 1: pull per-trade-date interfaces (daily/adj_factor/daily_basic/stk_limit).

Usage:
    python -m scripts.dataset.tushare_pull.by_date --start 20120101 --end 20261231 [--smoke]
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.pipeline.tushare_client import pull_trade_dates, pro
from scripts.dataset.tushare_pull.common import (
    RAW_ROOT, PRIMARY_KEYS, Progress, RateLimiter, call_with_retry,
    chunk_save, load_progress, save_progress,
)

DAILY_BASIC_FIELDS = (
    "ts_code,trade_date,close,turnover_rate,turnover_rate_f,volume_ratio,"
    "pe,pe_ttm,pb,ps,ps_ttm,dv_ratio,dv_ttm,total_share,float_share,"
    "free_share,total_mv,circ_mv,limit_status"
)

INTERFACES = {
    "daily": lambda d: pro.daily(trade_date=d),
    "adj_factor": lambda d: pro.adj_factor(trade_date=d),
    "daily_basic": lambda d: pro.daily_basic(
        trade_date=d, fields=DAILY_BASIC_FIELDS),
    "stk_limit": lambda d: pro.stk_limit(trade_date=d),
}

# A normal trade date returns ~5000+ rows per interface; anything below this
# is a partial/empty response and must be retried, not marked done.
MIN_ROWS_PER_DATE = 1000
SAVE_EVERY = 25


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="20120101")
    parser.add_argument("--end", default=None,
                        help="inclusive end date YYYYMMDD (default: today)")
    parser.add_argument("--smoke", action="store_true",
                        help="pull only 3 recent trade dates")
    parser.add_argument("--only", default=None,
                        help="pull a single interface (daily/adj_factor/"
                             "daily_basic/stk_limit)")
    parser.add_argument("--force", action="store_true",
                        help="ignore progress; re-pull all dates in range")
    args = parser.parse_args()
    if args.end is None:
        args.end = datetime.now().strftime("%Y%m%d")

    dates = pull_trade_dates(args.start, args.end)
    if args.smoke:
        dates = dates[-3:]
    print(f"trade dates: {len(dates)} "
          f"({dates[0] if dates else '-'} ~ {dates[-1] if dates else '-'})",
          flush=True)

    interfaces = INTERFACES
    if args.only:
        if args.only not in INTERFACES:
            raise SystemExit(
                f"unknown interface: {args.only}; choose from {list(INTERFACES)}")
        interfaces = {args.only: INTERFACES[args.only]}

    limiter = RateLimiter()
    for name, fn in interfaces.items():
        progress_path = RAW_ROOT / f"{name}.progress.json"
        done = set(load_progress(progress_path, "dates"))
        if args.force and not args.smoke:
            # Reset so a crash mid-way resumes from the remaining dates
            # instead of re-pulling everything on the next --force run.
            done = set()
            save_progress(progress_path, "dates", done)
        todo = dates if args.force else [d for d in dates if d not in done]
        if args.force:
            print(f"  --force: re-pulling all {len(todo)} dates", flush=True)
        print(f"\n=== {name}: {len(todo)} remaining ===", flush=True)
        prog = Progress(name, len(todo), every=100)
        saved_count = 0
        for d in todo:
            saved = False
            try:
                df = call_with_retry(fn, d)
                if df is None or len(df) < MIN_ROWS_PER_DATE:
                    raise RuntimeError(
                        f"empty/partial response: {0 if df is None else len(df)} rows")
                saved = chunk_save(df, name, "trade_date",
                                   PRIMARY_KEYS.get(name))
            except Exception as exc:  # noqa: BLE001
                print(f"  FAIL {name} {d}: {exc}", flush=True)
                (RAW_ROOT / f"{name}.errors.txt").open("a", encoding="utf-8").write(
                    f"{d}\t{exc}\n")
                continue  # NOT marked done: retried on next run
            done.add(d)
            saved_count += 1
            if saved_count % SAVE_EVERY == 0:
                try:
                    save_progress(progress_path, "dates", done)
                except Exception as exc:  # noqa: BLE001 - staleness is resumable
                    print(f"  [warn] progress save failed (resumable): {exc}",
                          flush=True)
            prog.tick()
            limiter.wait()
        try:
            save_progress(progress_path, "dates", done)
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] final progress save failed (resumable): {exc}",
                  flush=True)
    print("\nby_date pull complete.", flush=True)


if __name__ == "__main__":
    main()
