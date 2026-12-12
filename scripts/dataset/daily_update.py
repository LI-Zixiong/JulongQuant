"""V2 transactional daily update (promoted from temp/daily, 2026-08-10).

Consumes the v2 panels and raw tushare partitions (read-only), the frozen
checkpoints under the experiment dir, and commits into the LiveStore.

Flow:
    pull (by_date market data; --weekly additionally pulls event/financial
          interfaces)
      -> quality gate (abort before any merge on any failure)
      -> base increment (new dates + 60-trading-day PIT refresh window)
      -> financial quarterly rebuild (weekly, same caliber as full build)
      -> factor increment (live engine, frozen-1500 z-score cross-section)
      -> store commit
      -> (daily only) predictions -> C sm10 top-50 checkpoint
      -> (daily only) index update + downstream postprocess

CLI:
    python -m scripts.dataset.daily_update --bootstrap
    python -m scripts.dataset.daily_update --dry-run --end-date 20260807
    python -m scripts.dataset.daily_update                    # daily (fast)
    python -m scripts.dataset.daily_update --weekly           # data-only
"""
from __future__ import annotations


import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from src.config.strategy_config import load_live_strategy
from src.config.write_guard import guard_write
from src.config.paths import DEFAULT_LIVE_STORE, INPUT, PRODUCTION_EXP_DIR, V2
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))



from scripts.dataset.build_base_panel import (  # noqa: E402
    RAW,
    add_market_return,
    build_daily_master,
    build_financial_quarterly,
    merge_event_pit,
    merge_industry_pit,
    merge_is_st,
    merge_listing_info,
    merge_universe_pit,
)
from scripts.dataset.live_predict import (  # noqa: E402
    generate_live_predictions_v2,
)
from scripts.dataset.tushare_pull.common import (  # noqa: E402
    load_progress,
    save_progress,
)
from src.pipeline.base_panel import (  # noqa: E402
    BasePanelConfig,
    forward_fill_financial_to_daily,
)
from src.pipeline.factor_panel import (  # noqa: E402
    DEFAULT_FACTOR_NAMES,
    FactorPanelConfig,
    validate_no_duplicate_keys,
)
from src.pipeline.live_factor_engine import compute_live_factor_rows  # noqa: E402
from src.pipeline.live_factor_schema import (  # noqa: E402
    required_tail_rows,
    state_schema,
)
from src.pipeline.live_store import LiveStore  # noqa: E402


@dataclass
class StepTimer:
    label: str = ""
    started: float = field(default_factory=time.perf_counter)

    def step(self, label: str) -> float:
        elapsed = time.perf_counter() - self.started
        print(f"  [{elapsed:6.1f}s] {label}", flush=True)
        return elapsed

    def done(self) -> float:
        return self.step(self.label or "done")


V2_ROOT = V2
BASE_PATH = V2_ROOT / "unified_daily_panel.parquet"
FACTOR_PATH = V2_ROOT / "factor_panel_106f_cur1500_static.parquet"
FINANCIAL_PATH = V2_ROOT / "financial_quarterly_panel.parquet"
DEFAULT_STORE = DEFAULT_LIVE_STORE
DEFAULT_EXP_DIR = PRODUCTION_EXP_DIR

MIN_ROWS_PER_DATE = 1000
EVENT_REFRESH_TRADING_DAYS = 60
COVERAGE_FLOOR_RATIO = 0.90
COUNT_TOLERANCE_RATIO = 0.25

# Tushare daily_basic field updated on a lag (announced 15:00-17:00).
# A full-window empty pull (volume_ratio all-NaN, observed 2026-08-11/18/19)
# means the upstream feed had not refreshed yet; persisting it would silently
# zero F075VOLUME_RATIO across the cross-section and pollute factor history.
# Fail fast instead; the next run after the upstream refresh picks them up.
# free_share / turnover_rate_f are derived from the free-float share count and
# refresh on the same lag: on 2026-08-31 both came back all-NaN for the whole
# market, which zeroed F038/F082/F083/F084/F104 across the cross-section
# (found 2026-09-12; the only such date in 3,569 scanned).
LAGGED_DAILY_BASIC_FIELDS = {
    "volume_ratio": 0.50,   # min non-null share; below this = lagged/empty
    "free_share": 0.90,
    "turnover_rate_f": 0.90,
}

BY_DATE_INTERFACES = ("daily", "adj_factor", "daily_basic", "stk_limit")
EVENT_INTERFACES = ("forecast", "express", "stk_holdernumber", "share_float")
FINANCIAL_INTERFACES = ("income", "balancesheet", "cashflow")
WEEKLY_REFRESH_DAYS = 90   # base PIT refresh window (covers by_stock 60d lookback)
WEEKLY_FACTOR_DAYS = 14    # factor recompute window for weekly
SUSPENSION_BUFFER_DAYS = 250  # extra tail beyond max factor history (F007 757d)
# Legacy live-track inception is 2026-07-20; predictions must start 9 trading
# days earlier (2026-07-07) so the ledger's 10d smoothing has its warm-up.

# Columns produced by the PIT merge chain in build_base_panel.  A refresh
# window must drop these before re-running the chain, otherwise the pandas
# merges create _x/_y duplicates and stale values survive.
PIT_DERIVED_COLS = (
    "list_date", "delist_date", "market", "is_st", "universe_member",
    "industry_sw",
    "forecast_ann_ts", "forecast_np_mid", "forecast_np_last",
    "express_ann_ts", "express_np", "express_yoy", "express_fc_mid",
    "holder_ann_ts", "holder_num", "holder_num_prev", "unlock_share_60d",
)


# ---------------------------------------------------------------------------
# Universe snapshot
# ---------------------------------------------------------------------------


def current_1500(raw_root: Path) -> tuple[set[str], str]:
    """Static current ZZ500+ZZ1000 constituents (same logic as calc_factor_panel)."""
    d = raw_root / "index_weight"
    iw = pd.concat(
        [pd.read_parquet(f) for f in sorted(d.glob("*.parquet"))],
        ignore_index=True,
    )
    iw = iw[iw["index_code"].isin(("000905.SH", "000852.SH"))]
    iw["dt"] = pd.to_datetime(iw["trade_date"])
    latest = iw["dt"].max()
    return (
        set(iw.loc[iw["dt"] == latest, "con_code"].str[:6].str.zfill(6)),
        latest.strftime("%Y-%m-%d"),
    )


def write_universe_manifest(store_root: Path, raw_root: Path) -> dict[str, object]:
    stocks, snapshot_date = current_1500(raw_root)
    stocks = sorted(stocks)
    snapshot = {
        "snapshot_date": snapshot_date,
        "source": "index_weight latest monthly snapshot",
        "n_stocks": len(stocks),
        "stocks": stocks,
    }
    path = store_root / "universe_snapshot.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    tmp.replace(path)
    print(f"Universe snapshot: {len(stocks)} stocks -> {path}")
    return snapshot


def load_universe_manifest(store_root: Path) -> set[str]:
    path = store_root / "universe_snapshot.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Universe manifest missing: {path}. Run --bootstrap first."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    return set(payload["stocks"])


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------


def bootstrap_store(
    store_root: Path,
    base_path: Path,
    factor_path: Path,
    raw_root: Path,
) -> dict[str, object]:
    store = LiveStore(store_root)
    if store.exists():
        raise FileExistsError(f"Live store already exists: {store_root}")
    store_root.mkdir(parents=True, exist_ok=True)

    print(f"Bootstrap: base {base_path} -> {store_root} ...", flush=True)
    base = pd.read_parquet(base_path)
    factor = pd.read_parquet(factor_path)
    manifest = store.bootstrap(
        datasets={"base_panel": base, "factor_panel": factor},
        metadata={
            "operation": "v2_bootstrap",
            "base_path": str(base_path),
            "factor_path": str(factor_path),
            "factor_state_schema": state_schema(),
        },
    )
    print(f"Bootstrap committed generation {manifest.generation} "
          f"({len(base):,} base rows, {len(factor):,} factor rows)")
    universe = write_universe_manifest(store_root, raw_root)
    state = {"last_financial_pull": datetime.now().strftime("%Y-%m-%d")}
    (store_root / "pull_state.json").write_text(
        json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"generation": manifest.generation, **universe}


# ---------------------------------------------------------------------------
# Pull
# ---------------------------------------------------------------------------


def _subprocess(label: str, args: Sequence[str]) -> None:
    print(f"\n=== {label} ===", flush=True)
    completed = subprocess.run(list(args), check=False)
    if completed.returncode != 0:
        raise SystemExit(f"{label} failed with exit code {completed.returncode}")


def run_pull(
    base_last: pd.Timestamp,
    end_date: str,
    weekly: bool,
) -> tuple[float, dict[str, int]]:
    """Pull by-date market data (seconds); optionally per-stock interfaces.

    Returns ``(pull_start, error_log_snapshot)``; the snapshot is what lets
    ``_check_pull_errors`` distinguish this pull's failures from old ones.
    """
    pull_start = time.time()
    snapshot = _error_log_snapshot(
        RAW, _interfaces_for(weekly))
    start_str = (base_last + pd.Timedelta(days=1)).strftime("%Y%m%d")
    py = sys.executable

    _subprocess(
        "by_date (daily/adj_factor/daily_basic/stk_limit)",
        [py, "-m", "scripts.dataset.tushare_pull.by_date",
         "--start", start_str, "--end", end_date],
    )
    if not weekly:
        return pull_start, snapshot
    for iface in EVENT_INTERFACES:
        _subprocess(
            f"by_stock {iface}",
            [py, "-m", "scripts.dataset.tushare_pull.by_stock",
             "--only", iface, "--start", "20120101", "--end", end_date],
        )
    _subprocess(
        "by_disclosure_financial (income/balancesheet/cashflow)",
        [py, "-m", "scripts.dataset.tushare_pull.by_disclosure_financial",
         "--end", end_date],
    )
    _subprocess("merge_staging", [py, "-m",
                                  "scripts.dataset.tushare_pull.merge_staging"])
    return pull_start, snapshot


# ---------------------------------------------------------------------------
# Quality gate
# ---------------------------------------------------------------------------


def _month_files(raw_root: Path, interface: str, months: set[str]) -> list[Path]:
    d = raw_root / interface
    files = []
    for f in sorted(d.glob("*.parquet")):
        if f.name == "_unknown.parquet":
            continue
        if f.stem in months:
            files.append(f)
    return files


def _interfaces_for(weekly: bool) -> list[str]:
    names = list(BY_DATE_INTERFACES)
    if weekly:
        names += list(EVENT_INTERFACES)
        names += list(FINANCIAL_INTERFACES)
    return names


def _error_log_snapshot(
    raw_root: Path,
    interfaces: Sequence[str],
) -> dict[str, int]:
    """Line counts of the per-interface error logs, taken BEFORE a pull.

    Used so the guard can tell lines appended by this pull from historical ones
    that were since recovered.
    """
    snap: dict[str, int] = {}
    for iface in interfaces:
        path = raw_root / f"{iface}.errors.txt"
        snap[iface] = (
            len(path.read_text(encoding="utf-8").splitlines())
            if path.exists() else 0
        )
    return snap


def _check_pull_errors(
    raw_root: Path,
    interfaces: Sequence[str],
    since: float,
    snapshot: dict[str, int] | None = None,
) -> None:
    for iface in interfaces:
        path = raw_root / f"{iface}.errors.txt"
        if not path.exists():
            continue
        if path.stat().st_mtime > since:
            lines = path.read_text(encoding="utf-8").splitlines()
            before = int((snapshot or {}).get(iface, 0))
            new_errors = lines[before:] if len(lines) > before else lines[-5:]
            older = max(0, len(lines) - len(new_errors))
            note = (
                f" ({older} older line(s) also sit in this append-only file; "
                f"those dates were already re-pulled successfully -- they are "
                f"NOT part of this failure)"
                if older else ""
            )
            raise RuntimeError(
                f"{iface}: {len(new_errors)} error line(s) appended during this "
                f"pull{note}:\n" + "\n".join(new_errors[-5:]))


def _check_date_quality(
    raw_root: Path,
    dates: list[pd.Timestamp],
    universe: set[str],
    base_last: pd.Timestamp,
) -> None:
    if not dates:
        return
    months = {d.strftime("%Y-%m") for d in dates}

    daily_files = _month_files(raw_root, "daily", months)
    if not daily_files:
        raise RuntimeError(f"daily: no monthly parquet for {sorted(months)}")
    daily = pd.concat([pd.read_parquet(f) for f in daily_files],
                      ignore_index=True)
    daily["dt"] = pd.to_datetime(daily["trade_date"], errors="coerce")
    daily = daily[daily["dt"].isin(dates)].copy()
    daily["stock_id"] = daily["ts_code"].str[:6].str.zfill(6)

    basic_files = _month_files(raw_root, "daily_basic", months)
    basic = None
    if basic_files:
        basic = pd.concat([pd.read_parquet(f) for f in basic_files],
                          ignore_index=True)
        basic["dt"] = pd.to_datetime(basic["trade_date"], errors="coerce")
        basic["stock_id"] = basic["ts_code"].str[:6].str.zfill(6)

    prev_dates = None
    if base_last is not None:
        # Reference coverage: base store holds all-market rows; use raw daily
        # for the immediately preceding date to stay self-contained.
        prev_month = base_last.strftime("%Y-%m")
        prev_files = _month_files(raw_root, "daily", {prev_month})
        if prev_files:
            prev = pd.concat([pd.read_parquet(f) for f in prev_files],
                             ignore_index=True)
            prev["dt"] = pd.to_datetime(prev["trade_date"], errors="coerce")
            prev = prev[prev["dt"] == base_last]
            prev_dates = set(prev["ts_code"].str[:6].str.zfill(6))

    for d in dates:
        sub = daily[daily["dt"] == d]
        if len(sub) < MIN_ROWS_PER_DATE:
            raise RuntimeError(
                f"daily {d.date()}: {len(sub)} rows < MIN_ROWS_PER_DATE")
        coverage = len(universe & set(sub["stock_id"]))
        if prev_dates:
            prev_coverage = len(universe & prev_dates)
            if prev_coverage > 0 and coverage < prev_coverage * COVERAGE_FLOOR_RATIO:
                raise RuntimeError(
                    f"daily {d.date()}: frozen-1500 coverage {coverage} "
                    f"< {COVERAGE_FLOOR_RATIO:.0%} of previous "
                    f"({prev_coverage})")
        if sub.duplicated(["stock_id"]).any():
            raise RuntimeError(f"daily {d.date()}: duplicate stock_id rows")
        for col in ("close", "pre_close"):
            if sub[col].isna().mean() > 0.01:
                raise RuntimeError(
                    f"daily {d.date()}: {col} missing "
                    f"{sub[col].isna().mean():.2%}")

    if basic is not None:
        for d in dates:
            sub = basic[basic["dt"] == d]
            if len(sub) < MIN_ROWS_PER_DATE:
                raise RuntimeError(
                    f"daily_basic {d.date()}: {len(sub)} rows < "
                    f"MIN_ROWS_PER_DATE")
            if sub["limit_status"].isna().mean() > 0.05:
                raise RuntimeError(
                    f"daily_basic {d.date()}: limit_status missing "
                    f"{sub['limit_status'].isna().mean():.2%}")
            for col, min_non_null in LAGGED_DAILY_BASIC_FIELDS.items():
                if col not in sub.columns:
                    raise RuntimeError(
                        f"daily_basic {d.date()}: required lagged field {col!r} "
                        "is absent from the pulled frame. Silently skipping it "
                        "would persist a column-less day; re-pull the date "
                        "(the Tushare field list changed) or remove the field "
                        "from LAGGED_DAILY_BASIC_FIELDS deliberately."
                    )
                non_null = sub[col].notna().mean()
                if non_null < min_non_null:
                    raise RuntimeError(
                        f"daily_basic {d.date()}: {col} only "
                        f"{non_null:.2%} non-null (need >= "
                        f"{min_non_null:.0%}). Tushare updates this field "
                        f"with a lag (15:00-17:00); re-run after the refresh "
                        f"instead of persisting an empty column."
                    )
    print(f"Quality gate OK: {len(dates)} new date(s), "
          f"daily rows {len(daily):,}", flush=True)


def rollback_pulled_dates(
    raw_root: Path,
    dates: Sequence[pd.Timestamp],
    interfaces: Sequence[str],
) -> None:
    """Remove by-date raw rows/progress for dates that failed the quality gate.

    Called only after a pull performed by this run and before any store commit.
    Without this, by_date marks failed dates as done, so the next daily_update
    would skip re-pulling them and keep failing on the same bad raw data.
    """
    bad = {pd.Timestamp(d).strftime("%Y%m%d") for d in dates}
    if not bad:
        return
    months = {pd.Timestamp(d).strftime("%Y-%m") for d in dates}

    for iface in interfaces:
        interface_dir = raw_root / iface
        if not interface_dir.exists():
            continue
        for f in sorted(interface_dir.glob("*.parquet")):
            if f.stem not in months:
                continue
            df = pd.read_parquet(f)
            if "trade_date" not in df.columns:
                continue
            dt_str = pd.to_datetime(
                df["trade_date"], errors="coerce"
            ).dt.strftime("%Y%m%d")
            mask = ~dt_str.isin(bad)
            removed = int((~mask).sum())
            if removed == 0:
                continue
            keep = df[mask]
            tmp = f.with_suffix(".parquet.tmp")
            keep.to_parquet(tmp, index=False)
            tmp.replace(f)
            print(
                f"  [rollback] {iface}: removed {removed} row(s) for "
                f"{sorted(bad)} from {f.name}",
                flush=True,
            )

        progress_path = raw_root / f"{iface}.progress.json"
        done = set(load_progress(progress_path, "dates"))
        remaining = {d for d in done if d not in bad}
        removed_dates = len(done) - len(remaining)
        if removed_dates:
            save_progress(progress_path, "dates", remaining)
            print(
                f"  [rollback] {iface}: removed {removed_dates} date(s) "
                f"from progress",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Base increment
# ---------------------------------------------------------------------------


def _last_n_trading_dates(frame: pd.DataFrame, count: int) -> list[pd.Timestamp]:
    dates = sorted(pd.Timestamp(v) for v in
                   pd.to_datetime(frame["time"]).dropna().unique())
    return dates[-count:]


def _apply_pit_chain(frame: pd.DataFrame) -> pd.DataFrame:
    out = merge_listing_info(frame)
    out = merge_is_st(out)
    out = merge_universe_pit(out)
    out = merge_industry_pit(out)
    return merge_event_pit(out)


def build_base_increment(
    store: LiveStore,
    new_dates: list[pd.Timestamp],
    financial: pd.DataFrame,
    refresh_days: int = EVENT_REFRESH_TRADING_DAYS,
    date_max: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build new base rows (all-market) + 60-trading-day PIT refresh window."""
    if new_dates:
        years = {d.year for d in new_dates}
        cutoff = pd.Timestamp(min(d.date() for d in new_dates))
        # I/O safety buffer: start reading from the previous natural month.
        # This is NOT a computation requirement (factor history / PIT refresh
        # come from the store); it only guards late-arriving partitions and
        # month edges.
        date_min = (cutoff.to_period("M") - 1).start_time
        master = build_daily_master(
            years=set(str(y) for y in years),
            date_min=date_min.strftime("%Y-%m-%d"),
            date_max=(date_max.strftime("%Y-%m-%d")
                      if date_max is not None else None),
        )
        master["time"] = pd.to_datetime(master["time"]).dt.normalize()
        master = master[master["time"] >= cutoff].copy()

        # Market VW return must use the full-market cross-section of the new
        # dates.
        master = add_market_return(master)

        # PIT metadata/event columns for the new rows (same calibers as the
        # full build: listing / is_st / universe / industry / 4 event groups).
        new_rows = _apply_pit_chain(master)

        listed = new_rows["time"] >= new_rows["list_date"].fillna(
            pd.Timestamp.min)
        new_rows = new_rows[listed].copy()
    else:
        # Weekly refresh with no new market dates: re-derive the PIT
        # window only, no new master rows.
        cutoff = (
            pd.Timestamp(date_max)
            if date_max is not None
            else pd.Timestamp(store.latest_date("base_panel"))
        )
        new_rows = pd.DataFrame(columns=["time", "stock_id"])

    # Refresh window: re-derive PIT columns for the last N committed trading
    # days so event/industry revisions inside the pull lookback are absorbed.
    window_dates = None
    if refresh_days > 0:
        tail = store.read("base_panel", tail_dates=refresh_days + len(new_dates))
        tail = tail[~pd.to_datetime(tail["time"]).isin(
            pd.DatetimeIndex(new_rows["time"]))]
        if not tail.empty:
            window_dates = _last_n_trading_dates(tail, refresh_days)
            refresh = tail[
                pd.to_datetime(tail["time"]).isin(window_dates)
            ].copy()
            drop_cols = [c for c in PIT_DERIVED_COLS if c in refresh.columns]
            refresh = refresh.drop(columns=drop_cols)
            refresh = _apply_pit_chain(refresh)
            refresh["time"] = pd.to_datetime(refresh["time"]).dt.normalize()
            new_rows = pd.concat([refresh, new_rows], ignore_index=True)

    # Financial PIT forward-fill for the new rows only.
    new_rows = forward_fill_financial_to_daily(
        daily=new_rows, financial=financial, config=BasePanelConfig(),
    )
    new_rows["time"] = pd.to_datetime(new_rows["time"]).dt.normalize()
    new_rows = new_rows.sort_values(["time", "stock_id"]).reset_index(drop=True)
    new_rows = new_rows.drop_duplicates(["time", "stock_id"], keep="last")
    validate_no_duplicate_keys(
        new_rows, FactorPanelConfig(), "increment_base_rows")
    print(f"Base increment: {new_rows['time'].nunique()} date(s), "
          f"{len(new_rows):,} rows "
          f"(window {window_dates[0].date() if window_dates else '-'} + new)",
          flush=True)
    return new_rows


# ---------------------------------------------------------------------------
# Factor increment
# ---------------------------------------------------------------------------


def build_factor_increment(
    store: LiveStore,
    base_increment: pd.DataFrame,
    financial: pd.DataFrame,
    output_dates: list[pd.Timestamp],
    universe: set[str],
) -> pd.DataFrame:
    cfg = FactorPanelConfig(
        base_panel_path="",
        financial_panel_path="",
        output_path="",
        metadata_path="",
        mode="live",
        factor_names=DEFAULT_FACTOR_NAMES,
        adj_factor_path="",
    )
    from src.pipeline.factor_panel import needed_columns_for_factors
    needed = sorted(needed_columns_for_factors(DEFAULT_FACTOR_NAMES, cfg))
    base_schema = set(store.read("base_panel", tail_dates=1).columns)
    needed = [c for c in needed if c in base_schema]
    # Exact parity only needs each stock to have >= its rolling-window length
    # of *observed* rows (max = F007's 757d).  Read the required-history tail
    # plus a suspension buffer (757 + 250 = 1009 trading days); verified to
    # match the full-base values exactly on 2026-08-10 (F007 zdiff = 0 for all
    # 1500 stocks).  No need to read the full 2012+ market history.
    tail_count = (
        required_tail_rows(DEFAULT_FACTOR_NAMES, len(output_dates))
        + SUSPENSION_BUFFER_DAYS
    )
    base_full = store.read(
        "base_panel", columns=needed, tail_dates=tail_count)
    base_full = base_full[base_full["stock_id"].isin(universe)]
    counts = base_full.groupby("stock_id").size()
    need = required_tail_rows(DEFAULT_FACTOR_NAMES, len(output_dates))
    min_observed = need - 2  # cushion rows are not factor history
    short = counts[counts < min_observed]
    if len(short):
        # Recently-listed stocks legitimately have fewer rows.  Only flag
        # stocks listed >3 years ago that still cannot fill the window.
        latest = pd.Timestamp(base_full["time"].max())
        cutoff = latest - pd.DateOffset(years=3)
        ld = (base_full.drop_duplicates("stock_id")
              .set_index("stock_id")["list_date"])
        genuine = short.index[
            short.index.map(lambda s: pd.Timestamp(
                ld.get(s, pd.NaT)) <= cutoff)
        ]
        if len(genuine):
            print(f"  [warn] {len(genuine)} long-listed stocks have "
                  f"<{min_observed} observed rows in the {tail_count}-date "
                  f"window (suspension truncation)", flush=True)
    base_tail = pd.concat([base_full, base_increment], ignore_index=True)
    base_tail = base_tail.sort_values(["time", "stock_id"]).drop_duplicates(
        ["time", "stock_id"], keep="last")

    rows = compute_live_factor_rows(
        base_tail=base_tail,
        financial_quarterly=financial,
        output_dates=output_dates,
        config=cfg,
        universe_stocks=universe,
    )
    expected = {
        d: int(
            base_tail[
                (pd.to_datetime(base_tail["time"]) == d)
                & (base_tail["stock_id"].isin(universe))
            ]["stock_id"].nunique()
        )
        for d in output_dates
    }
    for d in output_dates:
        got = int(rows[pd.to_datetime(rows["time"]) == d]["stock_id"].nunique())
        exp = expected[d]
        if got < exp * 0.95:
            raise RuntimeError(
                f"factor {d.date()}: {got} rows vs expected {exp} "
                f"(<95% universe coverage)")
    return rows


def _refresh_predictions(
    exp_dir: Path, factor_df: pd.DataFrame, tail_dates: Sequence[pd.Timestamp],
    latest_start: pd.Timestamp,
) -> Path:
    from scripts.dataset.live_predict import MODEL_SPECS, _existing_dates

    cfg = load_live_strategy()
    desired_start = max(pd.Timestamp(cfg.prediction.track_start), tail_dates[0])
    predict_from = min(desired_start, latest_start)
    existing_min = min(
        min(_existing_dates(exp_dir, tag), default=pd.Timestamp.max)
        for tag in MODEL_SPECS
    )
    if existing_min > predict_from:
        print(f"Prediction backfill: starting {predict_from.date()} "
              f"(live-track start {cfg.prediction.track_start})", flush=True)
    checkpoint = generate_live_predictions_v2(
        exp_dir=exp_dir, factor_df=factor_df, smooth_window=cfg.smooth_window,
        top_n=cfg.top_n, tags=cfg.prediction.checkpoint_models, predict_from=predict_from,
    )
    if cfg.prediction.extra_models:
        generate_live_predictions_v2(
            exp_dir=exp_dir, factor_df=factor_df, smooth_window=cfg.smooth_window,
            top_n=cfg.top_n, tags=cfg.prediction.extra_models,
            predict_from=predict_from, skip_checkpoint=True,
        )
    return checkpoint


def run_downstream_refresh(
    store: LiveStore,
    exp_dir: Path,
    dry_run: bool,
    today: str,
    skip_predict: bool,
) -> None:
    """Regenerate predictions/postprocess from the current store.

    Used by plain daily_update with --force-downstream after a data-only
    --weekly run when there are no new market dates.
    """
    if dry_run:
        print("DRY RUN: would refresh predictions + downstream; "
              "nothing executed.", flush=True)
        return

    if not skip_predict:
        factor_tail = store.read("factor_panel", tail_dates=60)
        factor_df = factor_tail
        tail_dates = sorted(pd.Timestamp(v)
                            for v in factor_tail["time"].unique())
        if not tail_dates:
            print("  [downstream] no factor dates in store; skip", flush=True)
            return
        checkpoint = _refresh_predictions(exp_dir, factor_df, tail_dates, tail_dates[-1])
        print(f"  [downstream] predictions refreshed ({checkpoint.name})",
              flush=True)
    else:
        print("--skip-predict: predictions not run", flush=True)

    try:
        update_indices(end_date=today)
        print("  [downstream] index daily update", flush=True)
    except Exception as exc:  # noqa: BLE001 - index bars are non-critical
        print(f"  [warn] index update failed (non-critical): {exc}", flush=True)
    try:
        run_postprocess()
        print("  [downstream] postprocess complete", flush=True)
    except Exception as exc:  # noqa: BLE001 - consumers are non-critical
        print(f"  [warn] postprocess failed (non-critical): {exc}", flush=True)


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------


def _ensure_prediction_coverage(
    exp_dir: Path,
    models: tuple[str, ...],
    end_date: pd.Timestamp,
    store_root: Path,
    backfill: Callable[[], object] | None = None,
) -> dict[str, object]:
    """Every model used by an account must have scores on the new trading day.

    ``live_scores`` joins models with ``how="inner"`` and only warns about
    dropped dates, so a model that failed to score one day silently liquidates
    that leg at the next open.  Retroactively score the missing days once;
    still-incomplete coverage fails the update instead of publishing it.
    """
    from src.pipeline.prediction_coverage import (  # local: keep import cost out
        PredictionCoverageError,
        ensure_coverage,
    )

    try:
        info = ensure_coverage(
            exp_dir, models, end_date, end_date, store_root=store_root,
        )
    except PredictionCoverageError as exc:
        print(f"  [warn] {exc}", flush=True)
        if backfill is None:
            raise
        print("  retrying prediction generation for the missing day", flush=True)
        backfill()
        info = ensure_coverage(
            exp_dir, models, end_date, end_date, store_root=store_root,
        )
    print(
        f"  [ok] prediction coverage {info['first_date']}..{info['last_date']} "
        f"for {len(models)} model(s)",
        flush=True,
    )
    return info


def update_live_store_v2(
    *,
    store_root: Path,
    financial_out: Path,
    exp_dir: Path,
    dry_run: bool,
    end_date: str | None,
    skip_pull: bool,
    skip_predict: bool,
    weekly: bool,
    force_downstream: bool = False,
    coverage_models: tuple[str, ...] = (),
) -> dict[str, object]:
    t = StepTimer(label="update total")
    started_at = datetime.now(timezone.utc)
    store = LiveStore(store_root)
    coverage_info: dict[str, object] | None = None
    if not store.exists():
        raise FileNotFoundError(
            f"Live store not initialized: {store_root}. Run --bootstrap first.")
    store.clean_orphans()
    base_last = store.latest_date("base_panel")
    factor_last = store.latest_date("factor_panel")
    if base_last is None or factor_last is None:
        raise ValueError("Committed base/factor watermarks are required")

    today = end_date or datetime.now().strftime("%Y%m%d")
    end_ts = pd.Timestamp(today)
    print(f"Committed base through {base_last.date()}; target {today}",
          flush=True)
    if end_ts <= base_last and not weekly:
        if not force_downstream:
            print("No new dates required; pipeline is current.", flush=True)
            return {
                "updated": False,
                "generation": store.pointer().generation,
                "latest_date": factor_last,
            }
        print("No new dates; --force-downstream: refreshing predictions and "
              "downstream only.", flush=True)
        run_downstream_refresh(
            store, exp_dir, dry_run, today, skip_predict,
        )
        t.done()
        _finalize_publish(
            store, exp_dir, started_at=started_at, coverage_info=None,
            coverage_models=(), postprocess_ok=True,
        )
        return {
            "updated": False,
            "downstream": True,
            "generation": store.pointer().generation,
            "latest_date": factor_last,
        }

    from src.pipeline.tushare_client import pull_trade_dates
    all_dates = pull_trade_dates(base_last.strftime("%Y%m%d"), today)
    new_dates = [pd.Timestamp(d) for d in all_dates if pd.Timestamp(d) > base_last]
    if new_dates:
        print(f"Missing trade dates: {len(new_dates)} "
              f"({new_dates[0].date()} ~ {new_dates[-1].date()})", flush=True)
    else:
        print("Missing trade dates: 0 (store current; "
              "weekly refresh only)", flush=True)
    t.step("store init + trade calendar query")

    universe = load_universe_manifest(store_root)
    pull_start = time.time()
    error_snapshot: dict[str, int] = {}
    if not skip_pull:
        pull_start, error_snapshot = run_pull(base_last, today, weekly)
        label = "tushare pull"
        if weekly:
            label += " (+ events + financials)"
        t.step(label)
    else:
        print("--skip-pull: assuming raw data is already current", flush=True)

    pulled_interfaces = _interfaces_for(weekly)
    _check_pull_errors(
        RAW, pulled_interfaces, pull_start, error_snapshot,
    )
    try:
        _check_date_quality(RAW, new_dates, universe, base_last)
    except Exception:
        if not skip_pull:
            try:
                rollback_pulled_dates(RAW, new_dates, BY_DATE_INTERFACES)
                print(
                    "Quality gate failed; rolled back affected by-date raw "
                    "rows and progress so the next run will re-pull them.",
                    flush=True,
                )
            except Exception as rb_exc:  # noqa: BLE001 - never mask original
                print(
                    f"  [rollback warning] failed to rollback raw data: "
                    f"{rb_exc}",
                    flush=True,
                )
        raise
    t.step("quality gate")

    financial = pd.read_parquet(financial_out)
    if weekly:
        financial = build_financial_quarterly()
        t.step("financial quarterly rebuild")
        if not dry_run:
            financial_out.parent.mkdir(parents=True, exist_ok=True)
            if financial_out.exists():
                backup = financial_out.with_name(
                    f"{financial_out.name}.pre_weekly.bak")
                if not backup.exists():
                    shutil.copy2(financial_out, backup)
                    print(f"Financial backup: {backup}", flush=True)
            tmp = financial_out.with_name(f"{financial_out.name}.tmp")
            financial.to_parquet(tmp, index=False)
            tmp.replace(financial_out)
            print(f"Financial quarterly written: {financial_out}", flush=True)

    # Daily path pulls no per-stock events, so the PIT refresh window would be
    # a no-op recompute of unchanged columns -- skip it for speed.  The weekly
    # path re-derives the window because events actually changed.
    refresh_days = (
        WEEKLY_REFRESH_DAYS if weekly else 0
    )
    base_increment = build_base_increment(
        store, new_dates, financial, refresh_days,
        date_max=max(new_dates) if new_dates else base_last)
    t.step(f"base increment (refresh_days={refresh_days})")

    factor_dates = list(new_dates)
    if weekly:
        tail = store.read("factor_panel", tail_dates=WEEKLY_FACTOR_DAYS)
        prev = sorted(pd.Timestamp(v)
                      for v in pd.to_datetime(tail["time"]).unique())
        factor_dates = sorted(set(prev + list(new_dates)))
    factor_increment = build_factor_increment(
        store, base_increment, financial, factor_dates, universe)
    t.step("factor increment (live engine)")

    if dry_run:
        print(f"\nDRY RUN: base={len(base_increment):,} rows, "
              f"factor={len(factor_increment):,} rows; nothing committed.",
              flush=True)
        return {
            "updated": False,
            "dry_run": True,
            "latest_date": max(new_dates) if new_dates else base_last,
            "base_rows": len(base_increment),
            "factor_rows": len(factor_increment),
        }

    with store.begin() as txn:
        txn.replace_dates("base_panel", base_increment)
        txn.replace_dates("factor_panel", factor_increment)
        committed = txn.commit(
            metadata={
                "operation": "v2_daily_update",
                "output_dates": [d.date().isoformat() for d in new_dates],
                "factor_state_schema": state_schema(),
                "financial_policy": "point_in_time_no_history_rewrite",
            }
        )
    print(f"Committed generation {committed.generation}: "
          f"{len(base_increment):,} base rows, "
          f"{len(factor_increment):,} factor rows", flush=True)
    t.step("store commit")

    if weekly:
        print("--weekly is data-only: skipping predictions and "
              "downstream postprocess.", flush=True)
    elif not skip_predict:
        factor_tail = store.read("factor_panel", tail_dates=60)
        factor_df = pd.concat(
            [factor_tail, factor_increment], ignore_index=True
        ).drop_duplicates(["time", "stock_id"], keep="last")
        tail_dates = sorted(pd.Timestamp(v) for v in factor_tail["time"].unique())
        checkpoint = _refresh_predictions(exp_dir, factor_df, tail_dates, min(factor_dates))
        t.step(f"predictions + checkpoint ({checkpoint.name})")
        if not dry_run and coverage_models:
            coverage_info = _ensure_prediction_coverage(
                exp_dir, coverage_models, pd.Timestamp(today), store_root,
                lambda: _refresh_predictions(
                    exp_dir, factor_df, tail_dates, min(factor_dates)),
            )
    else:
        if not dry_run and coverage_models:
            factor_tail = store.read("factor_panel", tail_dates=60)
            retry_dates = sorted(
                pd.Timestamp(v) for v in factor_tail["time"].unique())
            coverage_info = _ensure_prediction_coverage(
                exp_dir, coverage_models, pd.Timestamp(today), store_root,
                lambda: _refresh_predictions(
                    exp_dir, factor_tail, retry_dates, retry_dates[-1]),
            )
        print("--skip-predict: predictions not run", flush=True)

    if not dry_run and not weekly:
        try:
            update_indices(end_date=today)
            t.step("index daily update")
        except Exception as exc:  # noqa: BLE001 - index bars are non-critical
            print(f"  [warn] index update failed (non-critical): {exc}",
                  flush=True)
        postprocess_ok = False
        postprocess_error: str | None = None
        try:
            run_postprocess()
            postprocess_ok = True
            t.step("downstream postprocess (regime + ledger + website)")
        except Exception as exc:  # noqa: BLE001 - data is already committed
            postprocess_error = str(exc)
            print(f"  [error] postprocess failed AFTER generation commit: {exc}", flush=True)
            print("  [error] store data is current but ledgers/website are stale; rerun postprocess",
                  flush=True)
    else:
        postprocess_ok = None
        postprocess_error = None
    t.done()
    if not dry_run and not weekly:
        _finalize_publish(
            store, exp_dir, started_at=started_at, coverage_info=coverage_info,
            coverage_models=coverage_models, postprocess_ok=postprocess_ok,
            error=postprocess_error,
        )
    return {
        "updated": True,
        "postprocess_ok": postprocess_ok,
        "generation": committed.generation,
        "latest_date": max(new_dates) if new_dates else base_last,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true")
    parser.add_argument("--store-root", type=Path, default=None)
    parser.add_argument("--v2-root", type=Path, default=V2_ROOT)
    parser.add_argument("--financial-out", type=Path, default=None)
    parser.add_argument("--exp-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--end-date", help="inclusive YYYYMMDD")
    parser.add_argument("--skip-pull", action="store_true")
    parser.add_argument("--skip-predict", action="store_true")
    parser.add_argument("--weekly", action="store_true",
                        help="also refresh per-stock event interfaces "
                             "(forecast/express/holder/unlock) + financials "
                             "+ wider base PIT window + 14-day factor recompute")
    parser.add_argument("--force-downstream", action="store_true",
                        help="run predictions/postprocess even when no new "
                             "trade dates are needed (after data-only weekly)")
    return parser


def update_indices(end_date: str | None = None) -> None:
    """Append latest ZZ500/ZZ1000 index daily bars (website benchmark)."""
    from src.pipeline.tushare_client import pull_index_daily

    indices = {
        str(INPUT / "zz500_daily.parquet"): "000905.SH",
        str(INPUT / "zz1000_daily.parquet"): "000852.SH",
    }
    today = datetime.now().strftime("%Y%m%d")
    end = end_date or today
    for fname, ts_code in indices.items():
        path = Path(fname)
        if not path.exists():
            print(f"  {fname}: not found, skipping", flush=True)
            continue
        existing = pd.read_parquet(path)
        last_date = pd.Timestamp(existing["time"].max())
        last_str = last_date.strftime("%Y%m%d")
        if last_str >= end:
            print(f"  {fname}: up to date ({last_str})", flush=True)
            continue
        start_str = (last_date + pd.Timedelta(days=1)).strftime("%Y%m%d")
        new = pull_index_daily(ts_code, start_str, end)
        if new is None or new.empty:
            print(f"  {fname}: no new data ({last_str} -> {end})", flush=True)
            continue
        combined = pd.concat([existing, new], ignore_index=True)
        combined = combined.drop_duplicates(["time"], keep="last")
        combined = combined.sort_values("time").reset_index(drop=True)
        combined.to_parquet(path, index=False)
        print(f"  {fname}: {last_str} -> "
              f"{pd.Timestamp(combined['time'].max()).strftime('%Y-%m-%d')} "
              f"(+{len(new)} rows)", flush=True)


def run_postprocess() -> None:
    """Regenerate downstream consumers: regime, two ledgers, checkpoints, website."""
    py = sys.executable
    cfg = load_live_strategy()
    # Timing gate stays opt-in: the schedule is generated from store prices and
    # only consulted when JULONG_TIMING=vol is set for the run.
    timing_args: list[str] = []
    if str(os.environ.get("JULONG_TIMING", "")).lower() in {"vol", "1", "on"}:
        timing_path = cfg.timing.generated_csv
        try:
            _subprocess("timing schedule",
                        [py, "-m", "scripts.evaluation.build_timing", "--out", str(timing_path)])
            timing_args = ["--timing-csv", str(timing_path)]
        except Exception as exc:  # noqa: BLE001 - never break the daily chain
            print(f"  [warn] timing schedule unavailable ({exc}); running without it", flush=True)
    if cfg.dividend_path is None:
        print("  [warn] no dividend path configured: ledgers exclude cash dividends", flush=True)
    _subprocess("market regime", [py, "-m", "src.backtest.market_regime"])
    _subprocess("live ledger (JLQ-4-Flash)",
                [py, "-m", "scripts.evaluation.live_portfolio",
                 "--strategy", "flash",
                 *timing_args])
    _subprocess("live ledger (JLQ-4-Pro)",
                [py, "-m", "scripts.evaluation.live_portfolio",
                 "--strategy", "pro",
                 *timing_args])
    _subprocess("selection checkpoints", [py, "-m", "scripts.dataset.live_predict",
                                         "--checkpoint-only"])
    _subprocess("website assets (dual)",
                [py, "-m", "website.convert_data", "--dual"])
    _subprocess("account monitor",
                [py, "-m", "scripts.evaluation.account_monitor"])
    _subprocess("risk snapshot",
                [py, "-m", "scripts.evaluation.risk_snapshot"])


def _finalize_publish(
    store: LiveStore,
    exp_dir: Path,
    *,
    started_at: datetime,
    coverage_info: dict[str, object] | None,
    coverage_models: tuple[str, ...],
    postprocess_ok: bool | None,
    error: str | None = None,
) -> Path:
    """Record provenance and fail the run when the website lags the store."""
    from src.pipeline.run_manifest import (
        WebsiteStaleError,
        assert_website_fresh,
        build_run_manifest,
        write_manifest,
    )

    cfg = load_live_strategy()
    website_dir = PROJECT_ROOT / cfg.outputs.website_dir
    failure = error
    ok = bool(postprocess_ok)
    latest = store.latest_date("base_panel")
    if ok and latest is not None:
        try:
            assert_website_fresh(website_dir, latest)
        except WebsiteStaleError as exc:
            ok = False
            failure = str(exc)
            print(f"  [error] {exc}", flush=True)
    coverage: dict[str, dict[str, object]] = {}
    if coverage_info:
        first = pd.Timestamp(coverage_info.get("first_date")).strftime("%Y-%m-%d")
        last = pd.Timestamp(coverage_info.get("last_date")).strftime("%Y-%m-%d")
        for model in coverage_models:
            coverage[model] = {"first_date": first, "last_date": last}
    payload = build_run_manifest(
        store_root=store.root,
        exp_dir=exp_dir,
        config_path=PROJECT_ROOT / "configs" / "strategy.json",
        website_dir=website_dir,
        expected_date=latest if latest is not None else pd.Timestamp.today(),
        started_at=started_at,
        finished_at=datetime.now(timezone.utc),
        coverage=coverage,
        generation=store.pointer().generation,
        watermarks={
            "base_panel": str(store.latest_date("base_panel")),
            "factor_panel": str(store.latest_date("factor_panel")),
        },
        postprocess_ok=ok,
        error=failure,
    )
    path = write_manifest(payload)
    print(f"  [ok] run manifest: {path}", flush=True)
    if not ok:
        raise RuntimeError(failure or "postprocess failed after store commit")
    return path


def main(argv: Sequence[str] | None = None) -> dict[str, object] | None:
    args = _parser().parse_args(argv)
    live_run = not (args.bootstrap or args.dry_run or args.weekly)
    strategy = load_live_strategy() if live_run else None
    configured_store = strategy.live_store_root if strategy else None
    store_root = args.store_root or configured_store or DEFAULT_STORE
    if not store_root.is_absolute():
        store_root = PROJECT_ROOT / store_root
    v2_root = args.v2_root
    if not v2_root.is_absolute():
        v2_root = PROJECT_ROOT / v2_root
    financial_out = args.financial_out or (v2_root / "financial_quarterly_panel.parquet")
    if not financial_out.is_absolute():
        financial_out = PROJECT_ROOT / financial_out
    exp_dir = args.exp_dir or (strategy.exp_dir if strategy else DEFAULT_EXP_DIR)
    if not exp_dir.is_absolute():
        exp_dir = PROJECT_ROOT / exp_dir

    if not args.dry_run:
        guard_write(financial_out, purpose="daily update financial panel", allow=True)
        if not args.skip_predict:
            guard_write(
                exp_dir / "predictions_live_dlin_new79.parquet",
                purpose="daily update predictions",
                allow=True,
            )

    if args.bootstrap:
        return bootstrap_store(
            store_root,
            v2_root / "unified_daily_panel.parquet",
            v2_root / "factor_panel_106f_cur1500_static.parquet",
            RAW,
        )
    coverage_models: tuple[str, ...] = ()
    if strategy is not None:
        coverage_models = tuple(sorted({
            model
            for account in strategy.accounts.values()
            for model in account.models
        }))
    return update_live_store_v2(
        store_root=store_root,
        financial_out=financial_out,
        exp_dir=exp_dir,
        dry_run=args.dry_run,
        end_date=args.end_date,
        skip_pull=args.skip_pull,
        skip_predict=args.skip_predict,
        weekly=args.weekly,
        force_downstream=args.force_downstream,
        coverage_models=coverage_models,
    )


if __name__ == "__main__":
    main()
