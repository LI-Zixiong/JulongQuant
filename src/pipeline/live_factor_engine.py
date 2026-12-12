"""Memory-bounded factor calculation for newly committed live dates."""
from __future__ import annotations

import gc
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from src.pipeline.factor_panel import (
    FactorPanelConfig,
    compute_factor_columns,
    filter_and_select_output_columns,
    iter_factor_batches,
    run_factor_panel_checks,
    standardize_financial_keys,
    standardize_panel_keys,
    validate_no_duplicate_keys,
)
from src.pipeline.live_factor_schema import LIVE_FACTOR_REGISTRY


_HISTORY_BANDS = (2, 7, 24, 63, 120, 260, 380, 760)
# Groups whose precompute cache is expensive and should survive band boundaries.
_SHARED_CACHE_BANDS = {"capm_252", "financial_pit", "return_moments"}


def _band_tail_legacy(
    frame: pd.DataFrame,
    date_col: str,
    stock_col: str,
    need_rows: int,
) -> pd.DataFrame:
    """Legacy oracle: per-stock start positions collapsed to a single global
    ``start_idx.min()`` slice, so later stocks keep near-full history.

    Kept as the parity reference for the per-stock fix (the slice bug made
    short-history bands run on ~the full panel without changing results).
    """
    # Caller guarantees frame is already sorted by (stock_col, date_col).
    counts = frame.groupby(stock_col, sort=False).size()
    if counts.empty:
        return frame
    pos = counts.cumsum() - counts  # first row index of each stock
    start_idx = pos + np.maximum(0, counts.to_numpy() - need_rows)
    return frame.iloc[int(start_idx.min()):].reset_index(drop=True)


def _band_tail(
    frame: pd.DataFrame,
    date_col: str,
    stock_col: str,
    need_rows: int,
    output_dates: Sequence[pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Suspension-safe per-stock tail (2026-08-12 fix).

    Every stock keeps rows from its earliest output date onward, plus up to
    ``need_rows - 1`` observed rows before that date, so rolling windows at
    the earliest output date are complete. Rows after the last output date are
    kept too (they preserve state factors such as F048 limit streaks).

    The legacy implementation only sliced from the minimum start position,
    leaving nearly the full panel for all later stocks.
    """
    if frame.empty:
        return frame
    if output_dates is not None and len(output_dates):
        earliest = pd.Timestamp(
            sorted(pd.DatetimeIndex(output_dates).normalize())[0]
        )
        before = frame[frame[date_col] < earliest]
        from_earliest = frame[frame[date_col] >= earliest]
        tail_before = before.groupby(
            stock_col, sort=False,
        ).tail(max(0, need_rows - 1))
        out = pd.concat([tail_before, from_earliest], ignore_index=True)
        return out.sort_values([stock_col, date_col]).reset_index(drop=True)
    return frame.groupby(stock_col, sort=False).tail(need_rows).reset_index(drop=True)


def _assert_band_size(
    band_base: pd.DataFrame,
    date_col: str,
    stock_col: str,
    history_rows: int,
    earliest: pd.Timestamp,
) -> None:
    """Fail fast if a band's per-stock rows exceed the designed upper bound."""
    per_stock = band_base.groupby(stock_col).size()
    from_early = band_base[
        band_base[date_col] >= earliest
    ].groupby(stock_col).size()
    # A stock suspended on the earliest output date has no rows >= earliest;
    # align on the full per-stock index with from_early=0 for those names
    # (they only carry the pre-earliest history tail, which is bounded by
    # history_rows - 1 in _band_tail).
    upper = (
        from_early.reindex(per_stock.index, fill_value=0)
        + history_rows - 1
    )
    if (per_stock > upper).any():
        worst = int((per_stock - upper).max())
        raise AssertionError(
            f"band tail failed: some stock has {worst} excess rows "
            f"vs upper bound (from-earliest + history_rows - 1)"
        )



_WORKER_ENV = "JULONG_FACTOR_WORKERS"
_MAX_WORKERS = 4
_WORKER_STATE: dict[str, object] = {}


def _worker_count() -> int:
    """Band-level parallelism. Capped: each worker holds one history slice."""
    raw = os.environ.get(_WORKER_ENV, "1").strip()
    try:
        value = int(raw)
    except ValueError:
        return 1
    return max(1, min(value, _MAX_WORKERS))


def _init_band_worker(
    base: pd.DataFrame,
    financial: pd.DataFrame,
    dates: pd.DatetimeIndex,
    config: FactorPanelConfig,
    keys: list[str],
    meta_cols: list[str],
    band_factors: dict[int, list[str]],
) -> None:
    """Stage read-only inputs once per process (spawn pickles them once each)."""
    _WORKER_STATE.update(
        base=base,
        financial=financial,
        dates=dates,
        config=config,
        keys=keys,
        meta_cols=meta_cols,
        band_factors=band_factors,
    )


def _band_job(band: int) -> pd.DataFrame | None:
    state = _WORKER_STATE
    return _compute_band_rows(
        band=band,
        band_factors=state["band_factors"][band],  # type: ignore[index]
        base=state["base"],  # type: ignore[arg-type]
        financial=state["financial"],  # type: ignore[arg-type]
        dates=state["dates"],  # type: ignore[arg-type]
        config=state["config"],  # type: ignore[arg-type]
        keys=state["keys"],  # type: ignore[arg-type]
        meta_cols=state["meta_cols"],  # type: ignore[arg-type]
        shared_cache=None,
    )


def _compute_band_rows(
    *,
    band: int,
    band_factors: Sequence[str],
    base: pd.DataFrame,
    financial: pd.DataFrame,
    dates: pd.DatetimeIndex,
    config: FactorPanelConfig,
    keys: list[str],
    meta_cols: list[str],
    shared_cache: dict[str, object] | None,
) -> pd.DataFrame | None:
    """Compute one history band. Independent across bands; safe to thread."""
    t0 = time.perf_counter()
    history_rows = max(
        LIVE_FACTOR_REGISTRY[f].daily_history for f in band_factors
    )
    band_base = _band_tail(
        base, config.date_col, config.stock_col,
        history_rows, output_dates=dates,
    )
    earliest = pd.Timestamp(sorted(pd.DatetimeIndex(dates).normalize())[0])
    _assert_band_size(
        band_base, config.date_col, config.stock_col,
        history_rows, earliest,
    )
    print(
        f"  [band {band:3d}d] history={history_rows} output_dates="
        f"{len(pd.Index(dates).unique())} rows={len(band_base):,} "
        f"stocks={band_base[config.stock_col].nunique()} "
        f"dates={band_base[config.date_col].min().date()}~"
        f"{band_base[config.date_col].max().date()}",
        flush=True,
    )
    cache = shared_cache if shared_cache is not None else {}
    frame: pd.DataFrame | None = None
    batches = list(iter_factor_batches(band_factors))
    for spec in batches:
        factors = tuple(spec.factors)
        if len(factors) > 10:
            raise RuntimeError(f"Live factor batch exceeds memory cap: {spec.name}")
        print(
            f"  live {band:3d}d/{spec.name}: {len(factors)} factors, "
            f"{band_base[config.date_col].nunique()} dates",
            flush=True,
        )
        part = compute_factor_columns(
            base_panel=band_base,
            financial_quarterly=financial,
            config=config,
            factor_names=factors,
            shared_cache=cache,
            target_dates=dates,
        )
        part = part[part[config.date_col].isin(dates)]
        factor_cols = [factor for factor in factors if factor in part.columns]
        if frame is None:
            keep_meta = [col for col in meta_cols if col in part.columns]
            frame = part[keys + keep_meta + factor_cols].copy()
        else:
            frame = frame.merge(
                part[keys + factor_cols],
                on=keys, how="inner", validate="one_to_one",
            )
        del part
        gc.collect()
    del band_base
    print(
        f"  [band {band:3d}d] {len(band_factors)} factors in {len(batches)} "
        f"batches, {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return frame


def compute_live_factor_rows(
    base_tail: pd.DataFrame,
    financial_quarterly: pd.DataFrame,
    output_dates: Sequence[pd.Timestamp],
    config: FactorPanelConfig | None = None,
    universe_stocks: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Compute new rows in dependency/history batches of at most ten factors.

    Each band receives only its required daily history. Cross-sectional
    winsorize/z-score is restricted to *output_dates*, not the full tail.
    """
    config = config or FactorPanelConfig(mode="live")
    if config.mode != "live":
        raise ValueError("compute_live_factor_rows requires mode='live'")
    config = replace(config, adj_factor_path="")

    dates = pd.DatetimeIndex(pd.to_datetime(list(output_dates))).normalize()
    if dates.empty:
        return pd.DataFrame()
    t_total = time.perf_counter()

    base = standardize_panel_keys(base_tail, config)
    financial = standardize_financial_keys(financial_quarterly, config)
    if universe_stocks is not None:
        universe = {str(value).strip().zfill(6) for value in universe_stocks}
        base = base[base[config.stock_col].isin(universe)]
    # Sort once; _band_tail slices rely on this order (no per-band re-sort).
    base = base.sort_values(
        [config.stock_col, config.date_col]).reset_index(drop=True)
    available = set(pd.DatetimeIndex(base[config.date_col].unique()).normalize())
    missing = [date for date in dates if date not in available]
    if missing:
        raise ValueError(f"Output dates missing from base tail: {missing}")

    by_band: dict[int, list[str]] = {band: [] for band in _HISTORY_BANDS}
    for factor in config.factor_names:
        history = LIVE_FACTOR_REGISTRY[factor].daily_history
        band = next(value for value in _HISTORY_BANDS if history <= value)
        by_band[band].append(factor)

    keys = [config.date_col, config.stock_col]
    meta_cols = [
        "industry_sw", "list_date", "open", "high", "low", "close",
        "pre_close", "close_adj", "adj_factor", "ret_daily",
        "mktcap_float", "mktcap_total", "volume", "amount", "trade_status",
        "limit_status", "turnover_rate", "pb", "pe_ttm",
    ]
    bands = [band for band in _HISTORY_BANDS if by_band[band]]
    workers = _worker_count()
    shared_cache: dict[str, object] = {}

    if workers > 1 and len(bands) > 1:
        try:
            with ProcessPoolExecutor(
                max_workers=min(workers, len(bands)),
                mp_context=get_context("spawn"),
                initializer=_init_band_worker,
                initargs=(
                    base, financial, dates, config, keys, meta_cols,
                    {band: list(by_band[band]) for band in bands},
                ),
            ) as pool:
                band_frames = dict(zip(
                    bands, pool.map(_band_job, bands, chunksize=1)))
        except Exception as exc:  # noqa: BLE001 - never block the daily update
            print(f"  [warn] parallel factor bands failed ({exc}); "
                  f"falling back to serial", flush=True)
            band_frames = {
                band: _compute_band_rows(
                    band=band,
                    band_factors=by_band[band],
                    base=base,
                    financial=financial,
                    dates=dates,
                    config=config,
                    keys=keys,
                    meta_cols=meta_cols,
                    shared_cache=shared_cache,
                )
                for band in bands
            }
    else:
        band_frames = {
            band: _compute_band_rows(
                band=band,
                band_factors=by_band[band],
                base=base,
                financial=financial,
                dates=dates,
                config=config,
                keys=keys,
                meta_cols=meta_cols,
                shared_cache=shared_cache,
            )
            for band in bands
        }

    result: pd.DataFrame | None = None
    for band in bands:
        frame = band_frames[band]
        if frame is None:
            continue
        if result is None:
            result = frame
        else:
            factor_cols = [
                col for col in frame.columns
                if col not in keys and col not in meta_cols
            ]
            result = result.merge(
                frame[keys + factor_cols],
                on=keys, how="inner", validate="one_to_one",
            )

    if result is None:
        return pd.DataFrame()
    for target in config.target_names:
        result[target] = np.nan
    result = filter_and_select_output_columns(
        panel=result, config=config, factor_names=config.factor_names,
        filter_model_start=False,
    )
    result = result[result[config.date_col].isin(dates)].copy()
    if universe_stocks is not None:
        universe = {str(value).strip().zfill(6) for value in universe_stocks}
        result = result[result[config.stock_col].isin(universe)]
    validate_no_duplicate_keys(result, config, "live_factor_rows")
    t_check = time.perf_counter()
    run_factor_panel_checks(
        result, config, config.factor_names, is_incremental=True,
    )
    print(f"  [checks] {time.perf_counter() - t_check:.1f}s", flush=True)

    total_elapsed = time.perf_counter() - t_total
    print(f"  [factor_engine_total] {total_elapsed:.1f}s", flush=True)
    return result.sort_values(keys).reset_index(drop=True)
