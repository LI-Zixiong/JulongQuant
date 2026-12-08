"""Shared helpers: rate limit, retry, progress, chunked save, resume."""
from __future__ import annotations

from src.config.paths import RAW_TUSHARE

import json
import time
from pathlib import Path

import pandas as pd

RAW_ROOT = RAW_TUSHARE
SLEEP = 0.35

# Business primary keys for de-dup (keep="last" absorbs revisions).
PRIMARY_KEYS = {
    "daily": ["ts_code", "trade_date"],
    "adj_factor": ["ts_code", "trade_date"],
    "daily_basic": ["ts_code", "trade_date"],
    "stk_limit": ["ts_code", "trade_date"],
    "index_daily": ["ts_code", "trade_date"],
    "stock_basic": ["ts_code"],
    "disclosure_date": ["ts_code", "end_date"],
    "index_classify": ["index_code", "level", "src"],
    "index_weight": ["index_code", "con_code", "trade_date"],
    "index_member": ["index_code", "con_code", "in_date"],
    # ann_date is part of the key so a restatement (a second row for the same
    # period announced later) is retained instead of overwriting the original
    # version.  Without it the archive only ever holds the latest revision and
    # an as-of replay cannot recover what was public on the first disclosure
    # date.  Tushare currently emits one row per period, so this is retention
    # for future revisions rather than a backfill.
    "income": ["ts_code", "end_date", "report_type", "ann_date"],
    "balancesheet": ["ts_code", "end_date", "report_type", "ann_date"],
    "cashflow": ["ts_code", "end_date", "report_type", "ann_date"],
    "namechange": ["ts_code", "start_date"],
    "dividend": ["ts_code", "end_date", "ann_date", "div_proc"],
    "forecast": ["ts_code", "end_date", "ann_date"],
    "express": ["ts_code", "end_date", "ann_date"],
    "stk_holdernumber": ["ts_code", "end_date"],
    "share_float": ["ts_code", "float_date", "holder_name", "share_type"],
    "pledge_stat": ["ts_code", "end_date"],
}

# disclosure_date: Tushare caps a single call at 6000 rows, and the default
# projection omits modify_date (the disclosure-schedule correction log), so the
# field list has to be requested explicitly.  Period row counts reached 5,561
# for 2026-06 and grow ~90/year, and an over-cap response is truncated SILENTLY
# (rows merge on the (ts_code, end_date) primary key), which would drop stocks
# from the financial candidate set so their statements are never pulled.
DISCLOSURE_DATE_FIELDS = (
    "ts_code,ann_date,end_date,pre_date,actual_date,modify_date"
)
DISCLOSURE_DATE_ROW_LIMIT = 6000
DISCLOSURE_DATE_ROW_WARN = 5950


def disclosure_row_guard(quarter_end: str, n_rows: int) -> str | None:
    """Warning text when a disclosure_date response may have been truncated."""
    if n_rows < DISCLOSURE_DATE_ROW_WARN:
        return None
    return (
        f"disclosure_date({quarter_end}): {n_rows} rows >= warn threshold "
        f"{DISCLOSURE_DATE_ROW_WARN} of the API cap "
        f"{DISCLOSURE_DATE_ROW_LIMIT}. The response may be truncated, and "
        "truncation is silent, which drops stocks from the financial "
        "candidate set. Watermark NOT advanced; re-run or shard the pull."
    )


def record_interface_error(interface: str, key: str, message: str) -> None:
    """Append one diagnostic line to {interface}.errors.txt."""
    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    path = RAW_ROOT / f"{interface}.errors.txt"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(f"{key}\t{message}\n")


class RateLimiter:
    """Fixed-rate throttle: ~2.9 calls/sec."""

    def __init__(self, sleep: float = SLEEP) -> None:
        self.sleep = sleep

    def wait(self) -> None:
        time.sleep(self.sleep)


def call_with_retry(fn, *args, retries: int = 3, backoff: float = 8.0, **kwargs):
    """Call Tushare API with exponential backoff; no sleep after last attempt."""
    last_exc = None
    for attempt in range(retries):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - Tushare raises generic Exception
            last_exc = exc
            if attempt == retries - 1:
                break
            wait = backoff * (2 ** attempt)
            print(f"    retry in {wait:.0f}s ({exc})", flush=True)
            time.sleep(wait)
    raise last_exc


class Progress:
    """Print progress + ETA every n ticks."""

    def __init__(self, label: str, total: int, every: int = 100) -> None:
        self.label = label
        self.total = total
        self.every = every
        self.i = 0
        self.t0 = time.time()

    def tick(self) -> None:
        self.i += 1
        if self.i % self.every == 0 or self.i == self.total:
            elapsed = time.time() - self.t0
            rate = self.i / elapsed if elapsed > 0 else 0.0
            eta_min = (self.total - self.i) / rate / 60 if rate > 0 else float("inf")
            print(f"[{self.label}] {self.i}/{self.total} "
                  f"({rate:.1f}/s) ETA {eta_min:.1f}min", flush=True)


def load_progress(path: Path, key: str):
    """Load progress value: dict (watermarks) or list (done keys)."""
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get(key, {})
    return {}


def save_progress(path: Path, key: str, values,
                  retries: int = 5, backoff: float = 0.5) -> None:
    """Atomic progress write (tmp file + replace), retry on transient locks.

    Windows can transiently lock the target (AV scan, file watcher, an editor
    tab); a small retry loop keeps a long pull from dying on one bad replace.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(values, set):
        values = sorted(values)
    data[key] = values
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    for attempt in range(retries):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(backoff * (attempt + 1))


def _merge_into(path: Path, new_rows: pd.DataFrame,
                primary_key: list[str] | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_parquet(path)
        merged = pd.concat([old, new_rows], ignore_index=True)
    else:
        merged = new_rows.copy()
    if primary_key:
        keep = [c for c in primary_key if c in merged.columns]
        missing = [c for c in primary_key if c not in merged.columns]
        if missing:
            raise ValueError(
                f"{path.name}: primary key columns missing from data: {missing}")
        n_new = len(new_rows)
        n_new_dups = int(new_rows.duplicated(subset=keep).sum())
        # share_float returns revision rows for the same holder/float event with
        # different ann_date.  Sorting by ann_date before keep="last" ensures the
        # latest announcement is retained instead of an arbitrary earlier one.
        if path.parent.name == "share_float" and "ann_date" in merged.columns:
            merged = merged.sort_values("ann_date", kind="mergesort")
        merged = merged.drop_duplicates(subset=keep, keep="last")
        if n_new and n_new_dups / n_new > 0.5:
            print(
                f"  [warn] {path.name}: primary key {keep} has "
                f"{n_new_dups}/{n_new} duplicate NEW rows "
                f"({n_new_dups/n_new:.0%}); check whether the key identifies "
                "distinct business records",
                flush=True,
            )
    else:
        merged = merged.drop_duplicates(keep="last")
    tmp = path.with_suffix(".parquet.tmp")
    merged.to_parquet(tmp, index=False)
    tmp.replace(path)


def chunk_save(frame: pd.DataFrame, interface: str, chunk_key: str | None,
               primary_key: list[str] | None = None) -> bool:
    """Save rows partitioned by month; empty chunk dates go to _unknown.

    Returns True if any rows were saved, False if input was empty.
    """
    if frame is None or frame.empty:
        return False
    out_dir = RAW_ROOT / interface
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = frame.copy()
    if chunk_key and chunk_key in frame.columns:
        parsed = pd.to_datetime(frame[chunk_key], errors="coerce")
        frame["_month"] = parsed.dt.strftime("%Y-%m").fillna("_unknown")
        n_unknown = int((frame["_month"] == "_unknown").sum())
        if n_unknown:
            print(f"  [warn] {interface}: {n_unknown} rows with empty "
                  f"{chunk_key} -> _unknown.parquet", flush=True)
        for month, g in frame.groupby("_month"):
            g = g.drop(columns="_month")
            _merge_into(out_dir / f"{month}.parquet", g, primary_key)
    else:
        _merge_into(out_dir / "all.parquet", frame, primary_key)
    return True


def date_range_monthly(start: str, end: str) -> list[tuple[str, str]]:
    """Return (first_day, last_day) pairs month by month (YYYYMMDD).

    First/last months are clipped to the requested range.
    """
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    months = pd.period_range(start_ts.to_period("M"), end_ts.to_period("M"),
                             freq="M")
    out = []
    for m in months:
        first = max(pd.Timestamp(f"{m.year:04d}{m.month:02d}01"), start_ts)
        last = min(m.end_time.normalize(), end_ts)
        out.append((first.strftime("%Y%m%d"), last.strftime("%Y%m%d")))
    return out
