"""Pull financial statements only for stocks with disclosure_date in window.

Used by --weekly to avoid full-market per-stock scans of income/balancesheet/
cashflow.  The disclosure_date table is refreshed first; only stocks whose
actual/ann disclosure date falls in (last_financial_pull, end] are pulled via
per-stock Tushare calls (financial endpoints remain per-stock only).

Usage:
    python -m scripts.dataset.tushare_pull.by_disclosure_financial \
        --end 20260825
    python -m scripts.dataset.tushare_pull.by_disclosure_financial \
        --end 20260825 --smoke
    python -m scripts.dataset.tushare_pull.by_disclosure_financial \
        --end 20260825 --full-scan
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

from src.config.paths import LIVE_PULL_STATE

import pandas as pd

from src.pipeline.tushare_client import pro
from scripts.dataset.tushare_pull.common import (
    DISCLOSURE_DATE_FIELDS,
    RAW_ROOT,
    PRIMARY_KEYS,
    Progress,
    RateLimiter,
    call_with_retry,
    chunk_save,
    disclosure_row_guard,
    load_progress,
    record_interface_error,
    save_progress,
)
from scripts.dataset.tushare_pull.by_stock import (
    SAVE_EVERY,
    interface_specs,
    save_staging,
    stock_universe,
)

FINANCIAL_INTERFACES = ("income", "balancesheet", "cashflow")
LOOKBACK_DAYS = 60
DEFAULT_STATE = LIVE_PULL_STATE


def recent_quarter_ends(end_date: str) -> list[str]:
    """Quarter-end report periods whose disclosure window may cover end_date."""
    end_ts = pd.Timestamp(end_date)
    end_q = end_ts.to_period("Q")
    out: list[str] = []
    for i in range(7, -1, -1):
        qend = (end_q - i).end_time.strftime("%Y%m%d")
        if qend <= end_date:
            out.append(qend)
    return out


def update_disclosure_dates(
    end_date: str,
    quarters: list[str] | None = None,
) -> bool:
    """Refresh disclosure_date for report periods (global API).

    quarters: explicit YYYYMMDD period ends.  None keeps the default recent
    eight-quarter window used by --weekly.
    """
    qends = (
        list(quarters) if quarters is not None
        else recent_quarter_ends(end_date)
    )
    if not qends:
        return True
    done = set(load_progress(RAW_ROOT / "disclosure_date.progress.json", "done"))
    limiter = RateLimiter()
    ok = True
    for qend in qends:
        try:
            df = call_with_retry(
                pro.disclosure_date,
                end_date=qend,
                fields=DISCLOSURE_DATE_FIELDS,
            )
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"  [warn] disclosure_date({qend}) failed: {exc}", flush=True)
            continue
        finally:
            limiter.wait()
        if df is None or df.empty:
            ok = False
            message = (
                f"disclosure_date({qend}): empty response for a period end "
                "<= end_date. Check the period format (the API expects "
                "YYYYMMDD, not YYYY-MM). Watermark NOT advanced."
            )
            print(f"  [warn] {message}", flush=True)
            record_interface_error("disclosure_date", qend, message)
            continue
        chunk_save(df, "disclosure_date", "end_date",
                   PRIMARY_KEYS.get("disclosure_date"))
        warning = disclosure_row_guard(qend, len(df))
        if warning:
            ok = False
            print(f"  [warn] {warning}", flush=True)
            record_interface_error("disclosure_date", qend, warning)
            continue
        done.add(qend)
        print(f"  [disclosure_date] {qend}: {len(df)} rows", flush=True)
    save_progress(RAW_ROOT / "disclosure_date.progress.json", "done", done)
    return ok


def load_disclosure_dates() -> pd.DataFrame:
    d = RAW_ROOT / "disclosure_date"
    files = sorted(d.glob("*.parquet")) if d.exists() else []
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def candidate_stocks(last: str, end: str) -> set[str]:
    """Stocks with a disclosure actual/ann date in (last, end].

    Returns Tushare ts_code values (e.g. 000001.SZ) for direct API use.
    """
    dd = load_disclosure_dates()
    if dd.empty or "ts_code" not in dd:
        return set()
    for col in ("actual_date", "ann_date"):
        if col in dd.columns:
            dd[col] = pd.to_datetime(dd[col], errors="coerce")
    mask = pd.Series(False, index=dd.index)
    for col in ("actual_date", "ann_date"):
        if col in dd.columns:
            mask |= dd[col].gt(pd.Timestamp(last)) & dd[col].le(pd.Timestamp(end))
    return set(dd.loc[mask, "ts_code"].astype(str))


def current_last_financial_pull(
    state_path: Path,
    interfaces: tuple[str, ...],
) -> str:
    """Global financial pull watermark.

    `pull_state.json#last_financial_pull` is authoritative once the filtered
    weekly has run.  If the state is missing, fall back to the minimum
    per-stock watermark for a safe first-run lower bound.
    """
    state_ts: pd.Timestamp | None = None
    if state_path.exists():
        try:
            data = json.loads(state_path.read_text(encoding="utf-8-sig"))
            raw = data.get("last_financial_pull")
            if raw:
                state_ts = pd.Timestamp(raw)
        except Exception:  # noqa: BLE001
            state_ts = None

    if state_ts is not None:
        return state_ts.strftime("%Y%m%d")

    wm_min: pd.Timestamp | None = None
    for iface in interfaces:
        watermarks = load_progress(RAW_ROOT / f"{iface}.progress.json", "stocks")
        if not isinstance(watermarks, dict) or not watermarks:
            continue
        vals = [pd.Timestamp(v) for v in watermarks.values() if v]
        if vals:
            m = min(vals)
            wm_min = m if wm_min is None or m < wm_min else wm_min

    last = wm_min if wm_min is not None else pd.Timestamp("20120101")
    return last.strftime("%Y%m%d")


def update_last_financial_pull(state_path: Path, end_date: str) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if state_path.exists():
        data = json.loads(state_path.read_text(encoding="utf-8"))
    data["last_financial_pull"] = pd.Timestamp(end_date).strftime("%Y-%m-%d")
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    tmp.replace(state_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end", default=None)
    parser.add_argument("--start", default="20120101")
    parser.add_argument("--smoke", action="store_true",
                        help="pull only first 5 candidate stocks per interface")
    parser.add_argument("--only", default=None)
    parser.add_argument("--full-scan", action="store_true",
                        help="ignore disclosure filter; pull all stocks")
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    args = parser.parse_args()
    if args.end is None:
        args.end = datetime.now().strftime("%Y%m%d")

    stocks = set(stock_universe())
    print(f"stocks: {len(stocks)}", flush=True)

    had_error = False
    if not args.full_scan:
        if not update_disclosure_dates(args.end):
            had_error = True
            print("WARNING: disclosure_date refresh incomplete; "
                  "last_financial_pull will not advance.", flush=True)
        last = current_last_financial_pull(args.state, FINANCIAL_INTERFACES)
        candidates = candidate_stocks(last, args.end) & stocks
        print(f"last_financial_pull: {last}", flush=True)
        print(f"disclosure candidates: {len(candidates)}", flush=True)
    else:
        candidates = stocks
        print("full-scan: candidates = all stocks", flush=True)

    if args.smoke:
        candidates = set(sorted(candidates)[:5])
        print(f"smoke candidates: {len(candidates)}", flush=True)

    specs = interface_specs(args.start, args.end)
    interfaces = list(FINANCIAL_INTERFACES)
    if args.only:
        if args.only not in FINANCIAL_INTERFACES:
            raise SystemExit(
                f"unknown financial interface: {args.only}; "
                f"choose from {list(FINANCIAL_INTERFACES)}")
        interfaces = [args.only]

    limiter = RateLimiter()
    end_ts = args.end
    for name in interfaces:
        progress_path = RAW_ROOT / f"{name}.progress.json"
        watermarks = load_progress(progress_path, "stocks")
        if not isinstance(watermarks, dict):
            watermarks = {}
        todo = [
            code for code in candidates
            if not (watermarks.get(code, "") and watermarks[code] >= end_ts)
        ]
        print(f"\n=== {name}: {len(todo)} remaining "
              f"(candidates {len(candidates)}) ===", flush=True)
        prog = Progress(name, len(todo), every=100)
        saved_count = 0
        for code in todo:
            wm = watermarks.get(code, "")
            if wm:
                start_dt = pd.Timestamp(wm) - timedelta(days=LOOKBACK_DAYS)
                s = max(pd.Timestamp(args.start), start_dt).strftime("%Y%m%d")
            else:
                s = args.start
            try:
                df = call_with_retry(specs[name]["fn"], code, s, args.end)
                save_staging(df, name, code)
                if df is None or df.empty:
                    (RAW_ROOT / f"{name}.empty.txt").open("a",
                                                          encoding="utf-8").write(
                        f"{code}\t{s}\t{args.end}\n")
            except Exception as exc:  # noqa: BLE001
                had_error = True
                print(f"  FAIL {name} {code}: {exc}", flush=True)
                (RAW_ROOT / f"{name}.errors.txt").open("a", encoding="utf-8").write(
                    f"{code}\t{exc}\n")
                continue  # NOT marked done: retried on next run
            watermarks[code] = args.end
            saved_count += 1
            if saved_count % SAVE_EVERY == 0:
                try:
                    save_progress(progress_path, "stocks", watermarks)
                except Exception as exc:  # noqa: BLE001
                    print(f"  [warn] progress save failed (resumable): {exc}",
                          flush=True)
            prog.tick()
            limiter.wait()
        try:
            save_progress(progress_path, "stocks", watermarks)
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] final progress save failed (resumable): {exc}",
                  flush=True)

    if not args.smoke and not had_error:
        update_last_financial_pull(args.state, args.end)
        print(f"last_financial_pull updated to {args.end}", flush=True)
    elif had_error:
        print("WARNING: some financial pulls failed; last_financial_pull "
              "NOT advanced. Failed stocks will be retried next run.",
              flush=True)
    print("\nby_disclosure_financial complete. Run merge_staging.py to build "
          "monthly parquet files.", flush=True)


if __name__ == "__main__":
    main()
