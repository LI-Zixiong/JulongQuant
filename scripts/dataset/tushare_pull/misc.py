"""Batch 3: misc interfaces with per-task resume manifests.

Usage:
    python -m scripts.dataset.tushare_pull.misc [--smoke]
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.pipeline.tushare_client import pro
from scripts.dataset.tushare_pull.common import (
    DISCLOSURE_DATE_FIELDS, RAW_ROOT, PRIMARY_KEYS, Progress, RateLimiter,
    call_with_retry, chunk_save, date_range_monthly, disclosure_row_guard,
    load_progress, record_interface_error, save_progress,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--end", default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.end is None:
        args.end = datetime.now().strftime("%Y%m%d")
    start = "20120101"
    limiter = RateLimiter()
    end_ts = pd.Timestamp(args.end)

    # 1) stock_basic (all statuses)
    print("=== stock_basic ===", flush=True)
    fields = ("ts_code,symbol,name,area,industry,fullname,enname,cnspell,"
              "market,exchange,curr_type,list_status,list_date,delist_date,"
              "is_hs,act_name,act_ent_type")
    p = RAW_ROOT / "stock_basic.progress.json"
    done = set(load_progress(p, "done"))
    for status in ("L", "D", "P", "G"):
        if status in done:
            continue
        df = call_with_retry(pro.stock_basic, list_status=status, fields=fields)
        chunk_save(df, "stock_basic", None, PRIMARY_KEYS.get("stock_basic"))
        done.add(status)
        save_progress(p, "done", done)
        limiter.wait()

    # 2) index_daily for ZZ500/ZZ1000
    p = RAW_ROOT / "index_daily.progress.json"
    done = set(load_progress(p, "done"))
    for code in ("000905.SH", "000852.SH"):
        if code in done:
            continue
        print(f"=== index_daily {code} ===", flush=True)
        df = call_with_retry(pro.index_daily, ts_code=code,
                             start_date=start, end_date=args.end)
        chunk_save(df, "index_daily", "trade_date",
                   PRIMARY_KEYS.get("index_daily"))
        done.add(code)
        save_progress(p, "done", done)
        limiter.wait()

    # 3) disclosure_date per real quarter end
    print("=== disclosure_date ===", flush=True)
    p = RAW_ROOT / "disclosure_date.progress.json"
    done = set(load_progress(p, "done"))
    quarters = pd.period_range("2012Q1", end_ts.to_period("Q"), freq="Q")
    qends = [q.end_time.normalize().strftime("%Y%m%d")
             for q in quarters if q.end_time.normalize() <= end_ts]
    todo_q = [q for q in qends if q not in done]
    if args.smoke:
        todo_q = todo_q[:4]
    for q in todo_q:
        df = call_with_retry(pro.disclosure_date, end_date=q,
                             fields=DISCLOSURE_DATE_FIELDS)
        chunk_save(df, "disclosure_date", "end_date",
                   PRIMARY_KEYS.get("disclosure_date"))
        warning = disclosure_row_guard(q, 0 if df is None else len(df))
        if warning:
            print(f"  [warn] {warning}", flush=True)
            record_interface_error("disclosure_date", q, warning)
            limiter.wait()
            continue
        done.add(q)
        save_progress(p, "done", done)
        limiter.wait()

    # 4) index_classify (SW list)
    print("=== index_classify ===", flush=True)
    p = RAW_ROOT / "index_classify.progress.json"
    done = set(load_progress(p, "done"))
    for level in ("L1", "L2"):
        for src in ("SW2014", "SW2021"):
            key = f"{level}_{src}"
            if key in done:
                continue
            df = call_with_retry(pro.index_classify, level=level, src=src)
            chunk_save(df, "index_classify", None,
                       PRIMARY_KEYS.get("index_classify"))
            done.add(key)
            save_progress(p, "done", done)
            limiter.wait()

    # 5) index_weight: ZZ500/ZZ1000 monthly (resume by month)
    print("=== index_weight (ZZ500/ZZ1000 monthly) ===", flush=True)
    p = RAW_ROOT / "index_weight.progress.json"
    done = set(load_progress(p, "done"))
    months = date_range_monthly(start, args.end)
    if args.smoke:
        months = months[-1:]
    todo_m = [(c, f"{m0}~{m1}") for c in ("000905.SH", "000852.SH")
              for m0, m1 in months if f"{c}_{m0}~{m1}" not in done]
    prog = Progress("index_weight", len(todo_m))
    for code, mkey in todo_m:
        m0, m1 = mkey.split("~")
        df = call_with_retry(pro.index_weight, index_code=code,
                             start_date=m0, end_date=m1)
        chunk_save(df, "index_weight", "trade_date",
                   PRIMARY_KEYS.get("index_weight"))
        done.add(f"{code}_{mkey}")
        save_progress(p, "done", done)
        prog.tick()
        limiter.wait()

    # 6) SW2014 L1 industry constituents via index_member (PIT mapping)
    print("=== index_member (SW2014 L1) ===", flush=True)
    cls = pd.read_parquet(RAW_ROOT / "index_classify" / "all.parquet")
    sw = cls[(cls["level"] == "L1") & (cls["src"] == "SW2014")]
    if sw.empty:
        raise RuntimeError(
            "SW2014 L1 classification missing from index_classify; "
            "refusing to fall back to another version.")
    sw_codes = sorted(sw["index_code"].unique())
    p = RAW_ROOT / "index_member.progress.json"
    done = set(load_progress(p, "done"))
    todo_sw = [c for c in sw_codes if c not in done]
    if args.smoke:
        todo_sw = todo_sw[:3]
    prog_sw = Progress("index_member", len(todo_sw))
    for code in todo_sw:
        df = call_with_retry(pro.index_member, index_code=code)
        chunk_save(df, "index_member", None, PRIMARY_KEYS.get("index_member"))
        done.add(code)
        save_progress(p, "done", done)
        prog_sw.tick()
        limiter.wait()

    print("\nmisc pull complete.", flush=True)


if __name__ == "__main__":
    main()
