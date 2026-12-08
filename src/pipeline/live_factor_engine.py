"""Memory-bounded factor calculation for newly committed live dates."""
from __future__ import annotations

import gc
import time
from dataclasses import replace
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


def _tail(frame: pd.DataFrame, date_col: str, count: int) -> pd.DataFrame:
    dates = pd.DatetimeIndex(frame[date_col].dropna().unique()).sort_values()
    if len(dates) <= count:
        return frame
    return frame[frame[date_col] >= dates[-count]]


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
    result: pd.DataFrame | None = None
    shared_cache: dict[str, object] = {}
    total_factors_done = 0

    for band in _HISTORY_BANDS:
        band_factors = by_band[band]
        if not band_factors:
            continue
        t0 = time.perf_counter()
        history_rows = max(
            LIVE_FACTOR_REGISTRY[f].daily_history for f in band_factors
        )
        band_base = _band_tail(
            base, config.date_col, config.stock_col,
            history_rows, output_dates=dates,
        )
        earliest = pd.Timestamp(
            sorted(pd.DatetimeIndex(dates).normalize())[0]
        )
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
        batches = list(iter_factor_batches(band_factors))
        total_factors_done += len(band_factors)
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
                shared_cache=shared_cache,
                target_dates=dates,
            )
            part = part[part[config.date_col].isin(dates)]
            factor_cols = [factor for factor in factors if factor in part.columns]
            if result is None:
                keep_meta = [col for col in meta_cols if col in part.columns]
                result = part[keys + keep_meta + factor_cols].copy()
            else:
                result = result.merge(
                    part[keys + factor_cols],
                    on=keys, how="inner", validate="one_to_one",
                )
            del part
            gc.collect()
        elapsed = time.perf_counter() - t0
        print(
            f"  [band {band:3d}d] {len(band_factors)} factors in {len(batches)} "
            f"batches, {elapsed:.1f}s ({total_factors_done}/100 factors done)",
            flush=True,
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
