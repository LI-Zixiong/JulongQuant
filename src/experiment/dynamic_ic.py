"""Dynamic-IC factor gate (V3 stage 1).

Replaces a static factor set with time-varying per-factor scales:

    x'[t, i, j] = g[t, j] * x[t, i, j]

The gate is built from a causal rolling ICIR of each *candidate* factor, fitted
on realised (already-settled) labels only, and applied at *row level* so that
every row of a 20-day sequence carries the gate of its own date.

Pipeline (single time rule, design section 4.5):

    daily rank-IC  ->  oriented IC  ->  rolling mu/sigma/n_eff  ->  q  ->  g
      (source dates)                                        (source dates)
                                     -- single calendar mapping -->  (gate dates)

Only gate form A (shrink-only) is implemented in this stage.  Forms B
(symmetric) and C (self-normalised) are deliberately absent: the design pins
them to a later, separately approved stage, and an unimplemented shape must not
be selectable through configuration.

Documented deviations from the design sketch (`DYNAMIC_IC_V3_DESIGN_20260912.md`
section 4.2), all representational rather than semantic:

* ``rolling_oriented_icir`` returns a :class:`RollingICIR` holding the four wide
  frames ``mu`` / ``sigma`` / ``n_eff`` / ``q`` instead of one frame, so that the
  gate builder receives ``q`` and ``n_eff`` separately as the design's
  ``build_shrink_only_gate(q, n_eff, ...)`` signature expects.
* ``build_shrink_only_gate`` takes ``min_eff`` as a required keyword instead of
  a positional default, because the fallback threshold is derived from the
  window and a silent default would be wrong for any window but 252.
* Rolling statistics are computed with cumulative sums rather than
  ``sliding_window_view`` + ``np.sum``.  Both are O(m*k) and both differ from a
  naive sliding sum at ULP level; the parity test in
  ``tests/experiment/test_dynamic_ic.py`` therefore asserts an explicit
  numerical tolerance (and reports the pandas-rolling reference), rather than
  bit equality.
* ``compute_factor_rank_ic`` reindexes the result onto the *full* trading
  calendar.  The stage-0 script dropped dates whose cross-section had no valid
  pair at all (the label-tail dates), which made the window in "rows" differ
  from the window in "trading days".
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

GATE_FORMULA_VERSION = 1
# 2 (2026-09-13): pairwise-complete rank-IC (Q04), numerically stable rolling
# variance with an exact zero-variance test (Q01), name-based gate alignment
# (Q02), full train-date digest and pre-cache validation (Q03).
# 3 (2026-09-13): C-level IC kernels — per-date block argsort instead of a
# per-factor pandas groupby rank, one panel read instead of two, label rank
# reused across identical masks.  Proven bit-identical to version 2 on every
# output (ic / mu / sigma / q / n_eff / gate / reasons); the bump only forces
# the cache to be rebuilt by the new code.
# 4 (2026-09-13): recheck round.  (a) flat_dates counted (date, value) tie
# groups instead of flat dates — the v3 cache stored ~3.1M for a 2,740-date
# calendar, correct value is 0; (b) a non-constant window reporting sigma == 0
# or NaN is now recomputed from its own observations, so the R1/eps contract no
# longer depends on the rolling kernel's internal accumulation (reported on
# pandas 2.2.3, not reproducible on 3.0.3); (c) the row-level multiply now casts
# the gate to the column dtype instead of upcasting float32 factors to float64,
# which also removes a dtype difference between the paired N and G arms.  The IC,
# mu, sigma, q, n_eff, gate and reasons are bit-identical to version 3; only the
# gated frame changes (<= 1 float32 ULP) and flat_dates is corrected.
# Any change that can move a gate value must bump this.
IMPLEMENTATION_VERSION = 4

GATE_FORMS = ("shrink_only", "symmetric", "selfnormalized")
IMPLEMENTED_GATE_FORMS = ("shrink_only",)
SIGNAL_ASOF_VALUES = ("after_close", "before_close")


# ----------------------------------------------------------------------------
# Container types
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class FoldSpec:
    """One walk-forward fold.  All bounds are half-open ``[start, end)``."""

    name: str
    train: tuple[str, str]
    valid: tuple[str, str]
    test: tuple[str, str]
    purge_days: int = 6

    def __post_init__(self) -> None:
        order = (self.train[0], self.train[1], self.valid[0],
                 self.valid[1], self.test[0], self.test[1])
        parsed = [pd.Timestamp(x) for x in order]
        if not (parsed[0] < parsed[1] <= parsed[2] < parsed[3] <= parsed[4] <= parsed[5]):
            raise ValueError(
                "Fold boundaries must satisfy train_start < train_end <= "
                "valid_start < valid_end <= test_start <= test_end. "
                f"Got train={self.train} valid={self.valid} test={self.test}"
            )
        if self.purge_days < 0:
            raise ValueError(f"purge_days must be >= 0, got {self.purge_days}")


@dataclass(frozen=True)
class RollingICIR:
    """Rolling oriented-ICIR statistics, all indexed by *gate date*.

    ``mu`` / ``sigma`` / ``q`` / ``n_eff`` are wide frames: index = gate date,
    columns = factor.  The frames are already mapped through the single calendar
    rule, so no caller may shift them again.
    """

    mu: pd.DataFrame
    sigma: pd.DataFrame
    n_eff: pd.DataFrame
    q: pd.DataFrame
    min_eff: int
    window: int
    label: str
    label_horizon: int
    signal_asof: str
    periods_per_year: int

    def gate_index(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.q.index)

    def factors(self) -> tuple[str, ...]:
        return tuple(self.q.columns)


# ----------------------------------------------------------------------------
# Trading calendar and rank IC
# ----------------------------------------------------------------------------


def trading_calendar(dates: Iterable[Any]) -> pd.DatetimeIndex:
    """Sorted unique normalised dates, validated as a usable calendar."""
    idx = pd.DatetimeIndex(pd.to_datetime(list(dates))).normalize()
    cal = pd.DatetimeIndex(idx.unique()).sort_values()
    if len(cal) < 3:
        raise ValueError(f"Trading calendar needs >= 3 dates, got {len(cal)}")
    if not cal.is_unique or not cal.is_monotonic_increasing:
        raise ValueError("Trading calendar must be unique and sorted")
    return cal


def _date_codes(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sorted unique dates plus a compact integer code per row.

    ``np.unique(..., return_inverse=True)`` is a single C-level sort; int32 codes
    keep the ranking buffers small and let ``bincount`` be used directly.
    """
    uniques, codes = np.unique(values, return_inverse=True)
    return uniques, codes.reshape(-1).astype(np.int32, copy=False)


def _order_by_date_then_value(
    code_k: np.ndarray,
    value_k: np.ndarray,
) -> np.ndarray:
    """Sort ``(date, value)`` ascending, i.e. per-date orderings concatenated.

    Two bit-identical paths:

    * The panel is normally laid out date by date, so ``code_k`` is already
      non-decreasing.  Then each date is a contiguous block and one stable
      ``argsort`` per block produces exactly the same permutation as a full
      two-key sort, at ~4x the speed (measured 0.375 s vs 1.634 s on 3.2M rows).
    * Otherwise fall back to ``np.lexsort``, which is correct for any layout.
    """
    size = code_k.size
    order = np.empty(size, dtype=np.int64)
    if size == 0:
        return order
    if size == 1 or np.all(code_k[1:] >= code_k[:-1]):
        bounds = np.flatnonzero(np.r_[True, code_k[1:] != code_k[:-1]])
        edges = np.r_[bounds, size]
        for lo, hi in zip(edges[:-1], edges[1:]):
            block = order[lo:hi]
            block[:] = np.argsort(value_k[lo:hi], kind="stable")
            block += lo
        return order
    return np.lexsort((value_k, code_k))


def _sort_within_dates(
    codes: np.ndarray,
    values: np.ndarray,
    keep: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sort the ``keep`` rows by ``(date code, value)`` and group exact ties.

    Returns ``(row_index, order, sorted_code, sorted_value, tie_group_id)`` where
    ``row_index`` are the original row positions of the kept rows, ``order``
    sorts them, and ``tie_group_id`` labels maximal runs of equal
    ``(code, value)`` in the sorted order.

    Everything here is a numpy kernel: one per-date ``argsort`` (or one
    ``lexsort``) plus comparisons.  That replaces a per-factor pandas
    ``groupby(...).rank()``, which was 75% of the whole stage-1 runtime.
    """
    index = np.flatnonzero(keep)
    if index.size == 0:
        empty_i = np.empty(0, dtype=np.int64)
        return (index, empty_i, empty_i, np.empty(0, dtype=np.float64), empty_i)
    code_k = codes[index]
    value_k = values[index]
    order = _order_by_date_then_value(code_k, value_k)
    sorted_code = code_k[order]
    sorted_value = value_k[order]

    new_group = np.empty(sorted_code.size, dtype=bool)
    new_group[0] = True
    if sorted_code.size > 1:
        np.not_equal(sorted_code[1:], sorted_code[:-1], out=new_group[1:])
        np.logical_or(new_group[1:], sorted_value[1:] != sorted_value[:-1],
                      out=new_group[1:])
    # cumsum gives 1-based group numbers directly, so no separate offset.
    group_id = np.cumsum(new_group)
    return index, order, sorted_code, sorted_value, group_id


def _ranks_and_flatness_within_dates(
    codes: np.ndarray,
    values: np.ndarray,
    rank_over: np.ndarray,
    finite: np.ndarray,
    scratch: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Average ranks inside each date, plus how many dates are constant.

    Ties get the mean of the positions they span, matching
    ``pandas.Series.rank(method="average")``.  Ranks are pooled over
    ``rank_over`` (the pairwise-complete sample) and **reset at every date**,
    which is what makes the caller's correlation a genuine Spearman (review
    Q04).  The constant-date count falls out of the same sort — a date is
    constant iff its lowest and highest finite values coincide — so the caller
    never needs a second pass.

    ``scratch`` is a caller-owned ``float64`` buffer of the full row count,
    reused across factors and restored to NaN on the rows it touched.
    """
    index, order, sorted_code, sorted_value, group_id = _sort_within_dates(
        codes, values, finite
    )
    if index.size == 0:
        return np.empty(0, dtype=np.float64), 0

    # Flatness is a property of a *date*, not of a (date, value) tie group: a
    # date is constant iff its own lowest and highest finite values coincide.
    # Comparing tie-group endpoints instead would count value groups and return
    # e.g. 12 for three dates of [1, 2, 3, 4] (review RECHECK section 3.1).
    code_starts = np.flatnonzero(
        np.r_[True, sorted_code[1:] != sorted_code[:-1]]
    )
    code_ends = np.r_[code_starts[1:], sorted_code.size] - 1
    flat_dates = int(
        np.count_nonzero(sorted_value[code_starts] == sorted_value[code_ends])
    )
    gid0 = group_id - 1

    in_rank = rank_over[index][order]
    # Running count of ranked rows, then re-based at every date block so the
    # value on a ranked row is its 1-based position *within that date*.
    positions = np.cumsum(in_rank)
    base = np.zeros(positions.size, dtype=np.int64)
    if code_starts.size > 1:
        before = positions[code_starts[1:] - 1]
        base = np.repeat(
            np.r_[0, before],
            np.diff(np.r_[code_starts, positions.size]),
        )
    positions -= base

    counts = np.bincount(gid0, weights=in_rank.astype(np.float64))
    totals = np.bincount(gid0, weights=positions * in_rank)
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)

    scratch[index[order]] = means[gid0]
    ranks = scratch[rank_over]
    scratch[index] = np.nan
    return ranks, flat_dates


def _ic_batch(
    panel: pd.DataFrame,
    cols: Sequence[str],
    label_values: np.ndarray,
    min_n: int,
    date_col: str,
    diagnostics: list[dict] | None = None,
) -> pd.DataFrame:
    """Daily rank-IC per factor, on each factor's pairwise-complete sample.

    For a factor ``j`` and date ``t`` the correlation is Spearman over the rows
    where *both* ``x[t, ., j]`` and the label are finite:

        rho = Pearson( rank(x | S), rank(y | S) ),  S = finite(x) AND finite(y)

    Ranking inside ``S`` — rather than ranking each side over its own finite rows
    and then intersecting — is required for this to equal a Spearman
    correlation.  The two differ whenever the missing masks differ; on the
    review's counterexample they give 0.6547 vs 0.5.

    ``min_cross_section_n`` applies to ``|S|``.  A date whose ``S`` is constant
    (zero denominator) or too small yields NaN, which is what makes the
    ``n_eff`` fallback meaningful.

    The label rank is identical for every factor that shares a pairwise mask, so
    it is computed once per distinct mask and reused.

    ``diagnostics``, when given, collects per-factor flat / all-NaN / thin date
    counts from the same sort — this is why the caller never needs a second pass
    over the panel.
    """
    uniques, codes_all = _date_codes(panel[date_col].to_numpy())
    n_dates = uniques.size

    y = np.asarray(label_values, dtype=np.float64)
    m_y = np.isfinite(y)
    scratch = np.empty(y.size, dtype=np.float64)

    label_cache: list[tuple[np.ndarray, np.ndarray]] = []
    out: dict[str, pd.Series] = {}
    for c in cols:
        f_raw = panel[c].to_numpy(dtype=np.float64)
        m_f = np.isfinite(f_raw)
        valid = m_f & m_y
        f_rank, flat_dates = _ranks_and_flatness_within_dates(
            codes_all, f_raw, valid, m_f, scratch
        )

        y_rank = None
        for cached_mask, cached_rank in label_cache:
            if np.array_equal(cached_mask, valid):
                y_rank = cached_rank
                break
        if y_rank is None:
            y_rank, _ = _ranks_and_flatness_within_dates(
                codes_all, y, valid, m_y, scratch
            )
            label_cache.append((valid, y_rank))

        codes = codes_all[valid]
        n = np.bincount(codes, minlength=n_dates).astype(np.float64)
        sf = np.bincount(codes, weights=f_rank, minlength=n_dates)
        sy = np.bincount(codes, weights=y_rank, minlength=n_dates)
        sff = np.bincount(codes, weights=f_rank * f_rank, minlength=n_dates)
        syy = np.bincount(codes, weights=y_rank * y_rank, minlength=n_dates)
        sfy = np.bincount(codes, weights=f_rank * y_rank, minlength=n_dates)
        denom = np.sqrt((n * sff - sf ** 2) * (n * syy - sy ** 2))
        corr = np.full(n_dates, np.nan, dtype=np.float64)
        np.divide(n * sfy - sf * sy, denom, out=corr, where=denom > 0.0)
        corr[n < min_n] = np.nan
        out[c] = pd.Series(corr, index=pd.DatetimeIndex(uniques), name=c)

        if diagnostics is not None:
            per_date_finite = np.bincount(
                codes_all, weights=m_f.astype(np.float64), minlength=n_dates
            )
            diagnostics.append({
                "factor": c,
                "flat_dates": flat_dates,
                "all_nan_dates": int(np.count_nonzero(per_date_finite == 0.0)),
                "thin_dates": int(np.count_nonzero(per_date_finite < min_n)),
            })
    return pd.DataFrame(out)


def compute_factor_rank_ic(
    panel: pd.DataFrame,
    factor_cols: Sequence[str],
    label: str,
    *,
    min_cross_section_n: int = 200,
    date_col: str = "time",
    calendar: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Cross-sectional daily rank-IC per factor, indexed by the full calendar.

    Each cell is a Spearman correlation on that factor's pairwise-complete
    sample (see :func:`_ic_batch`).  A date where the pairwise sample is
    constant (zero denominator) or has fewer than ``min_cross_section_n`` valid
    pairs yields NaN, which is what makes the ``n_eff`` fallback meaningful.

    No row sorting is needed: every group in ``_ic_batch`` is keyed by an integer
    date code, so the row order is irrelevant to the result.
    """
    if min_cross_section_n < 2:
        raise ValueError(
            f"min_cross_section_n must be >= 2, got {min_cross_section_n}"
        )
    missing = [c for c in (date_col, label) if c not in panel.columns]
    missing += [c for c in factor_cols if c not in panel.columns]
    if missing:
        raise ValueError(f"panel missing required columns: {sorted(set(missing))}")

    work = panel[[date_col, *factor_cols, label]]
    dates = pd.to_datetime(work[date_col]).dt.normalize().to_numpy()
    cal = trading_calendar(dates) if calendar is None else calendar
    ic = _ic_batch(
        work.assign(**{date_col: dates}),
        list(factor_cols),
        work[label].to_numpy(dtype=np.float64),
        min_cross_section_n,
        date_col,
    )
    return ic.reindex(cal).rename_axis(date_col)


def _rank_ic_from_parquet(
    panel_path: str | Path,
    factor_cols: Sequence[str],
    label: str,
    *,
    min_cross_section_n: int,
    date_col: str,
    batch_size: int,
    calendar: pd.DatetimeIndex | None,
    want_diagnostics: bool,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Shared implementation of the parquet readers (one pass over the file)."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    path = Path(panel_path)
    if not path.exists():
        raise FileNotFoundError(f"panel not found: {path}")

    parts: list[pd.DataFrame] = []
    diagnostics: list[dict] | None = [] if want_diagnostics else None
    cols = list(factor_cols)
    for i in range(0, len(cols), batch_size):
        batch = cols[i:i + batch_size]
        sub = pd.read_parquet(path, columns=[date_col, *batch, label])
        sub[date_col] = pd.to_datetime(sub[date_col]).dt.normalize()
        parts.append(
            _ic_batch(
                sub, batch, sub[label].to_numpy(dtype=np.float64),
                min_cross_section_n, date_col, diagnostics,
            )
        )

    ic = pd.concat(parts, axis=1)
    if calendar is not None:
        ic = ic.reindex(calendar)
    ic.index.name = date_col

    diag = None
    if diagnostics is not None:
        diag = pd.DataFrame([
            {"factor": c, **d} for c, d in zip(cols, diagnostics)
        ])
        diag["calendar_dates"] = int(len(ic))
        # Every batch reads every row, so the panel's own calendar is complete;
        # a date missing here can only be one that is absent from the panel.
        present = parts[0].index
        diag["missing_dates"] = int(len(ic) - len(present))
        diag["panel_dates"] = int(len(present))
    return ic, diag


def compute_factor_rank_ic_from_parquet(
    panel_path: str | Path,
    factor_cols: Sequence[str],
    label: str,
    *,
    min_cross_section_n: int = 200,
    date_col: str = "time",
    batch_size: int = 20,
    calendar: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Batched rank-IC over a parquet panel (bounded peak memory).

    Reads only ``date_col + batch + label`` per batch, so a 101-factor panel
    never has to be resident, and never reads the panel twice: the calendar
    comes from the batch data instead of a separate column read, and no
    ``stock_id`` column is needed because nothing is sorted by stock.
    """
    ic, _ = _rank_ic_from_parquet(
        panel_path, factor_cols, label,
        min_cross_section_n=min_cross_section_n, date_col=date_col,
        batch_size=batch_size, calendar=calendar, want_diagnostics=False,
    )
    return ic


def compute_factor_rank_ic_with_diagnostics_from_parquet(
    panel_path: str | Path,
    factor_cols: Sequence[str],
    label: str,
    *,
    min_cross_section_n: int = 200,
    date_col: str = "time",
    batch_size: int = 20,
    calendar: pd.DatetimeIndex | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Same as :func:`compute_factor_rank_ic_from_parquet`, plus flat/thin counts.

    The diagnostics cost nothing extra in I/O: they are derived from the batch
    already in memory (the flat / all-NaN / thin split is documented in
    :func:`flat_date_counts`, which remains available for a frame you already
    hold).
    """
    ic, diag = _rank_ic_from_parquet(
        panel_path, factor_cols, label,
        min_cross_section_n=min_cross_section_n, date_col=date_col,
        batch_size=batch_size, calendar=calendar, want_diagnostics=True,
    )
    assert diag is not None
    return ic, diag


def flat_date_counts(
    panel: pd.DataFrame,
    factor_cols: Sequence[str],
    *,
    date_col: str = "time",
    min_cross_section_n: int = 200,
    calendar: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Per-factor count of dates whose cross-section carries no rank-IC signal.

    Three independent causes are separated, because only the first is a factor
    property:

    * ``flat_dates``      — the cross-section is constant (single finite value);
    * ``all_nan_dates``   — the cross-section is entirely missing;
    * ``thin_dates``      — fewer than ``min_cross_section_n`` finite values;
    * ``missing_dates``   — calendar dates with no rows at all in the panel.

    ``missing_dates`` is relative to ``calendar``; without one the panel's own
    dates are the calendar and the count is 0 by construction.
    """
    work = panel[[date_col, *factor_cols]].copy()
    work[date_col] = pd.to_datetime(work[date_col]).dt.normalize()
    panel_dates = int(work[date_col].nunique())
    n_dates = panel_dates if calendar is None else len(pd.DatetimeIndex(calendar))
    if n_dates < panel_dates:
        raise ValueError(
            f"calendar has {n_dates} dates but the panel has {panel_dates}; the "
            "calendar must cover every panel date"
        )

    rows = []
    for c in factor_cols:
        agg = work.groupby(date_col, sort=True)[c].agg(["count", "nunique"])
        finite = agg["count"].to_numpy(dtype=np.int64)
        distinct = agg["nunique"].to_numpy(dtype=np.int64)
        rows.append({
            "factor": c,
            "panel_dates": panel_dates,
            "calendar_dates": n_dates,
            "missing_dates": n_dates - panel_dates,
            "flat_dates": int(((distinct == 1) & (finite >= 1)).sum()),
            "all_nan_dates": int((finite == 0).sum()),
            "thin_dates": int((finite < min_cross_section_n).sum()),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# The single time rule
# ----------------------------------------------------------------------------


def latest_settled_source_date(
    dates: Iterable[Any],
    label_horizon: int,
    signal_asof: str,
    calendar: pd.DatetimeIndex,
) -> pd.Series:
    """Map each gate date to the latest IC source date whose label has settled.

    This is the *only* positional shift in the module.  With
    ``label_end(s) = calendar[pos(s) + label_horizon]``:

        after_close  -> settled(t) = calendar[pos(t) - H]
        before_close -> settled(t) = calendar[pos(t) - H - 1]

    ``before_close`` retires one extra trading day because the signal is formed
    before that day's close.  Dates whose source position falls off the start of
    the calendar map to ``NaT`` (no settled information yet).
    """
    if label_horizon < 0:
        raise ValueError(f"label_horizon must be >= 0, got {label_horizon}")
    if signal_asof not in SIGNAL_ASOF_VALUES:
        raise ValueError(
            f"signal_asof must be one of {SIGNAL_ASOF_VALUES}, got {signal_asof!r}"
        )
    cal = pd.DatetimeIndex(calendar)
    if not cal.is_unique or not cal.is_monotonic_increasing:
        raise ValueError("calendar must be sorted and unique")

    gate_dates = pd.DatetimeIndex(pd.to_datetime(list(dates))).normalize()
    pos = cal.get_indexer(gate_dates)
    off_calendar = gate_dates[pos < 0]
    if len(off_calendar):
        raise ValueError(
            f"{len(off_calendar)} gate date(s) are not on the trading calendar, "
            f"first={off_calendar[0].date().isoformat()}. "
            "Map dates on the full calendar before building a gate."
        )

    offset = int(label_horizon) + (1 if signal_asof == "before_close" else 0)
    src_pos = pos - offset
    cal_values = cal.to_numpy()
    out = np.full(len(gate_dates), np.datetime64("NaT"), dtype="datetime64[ns]")
    ok = src_pos >= 0
    out[ok] = cal_values[src_pos[ok]]
    return pd.Series(out, index=gate_dates, name="settled_source_date")


# ----------------------------------------------------------------------------
# Orientation
# ----------------------------------------------------------------------------


def orientation_train_dates(
    fold: FoldSpec,
    calendar: pd.DatetimeIndex,
    *,
    label_horizon: int = 1,
) -> pd.DatetimeIndex:
    """Source dates usable for fitting a fold's orientation.

    Mirrors ``src.experiment.split.split_panel_by_dates``: take the half-open
    train window on the calendar, then drop the last ``purge_days`` signal
    dates.  ``purge_days >= label_horizon`` is required, otherwise the last
    orientation date's label could settle inside the valid window.
    """
    if fold.purge_days < label_horizon:
        raise ValueError(
            f"fold {fold.name!r}: purge_days={fold.purge_days} < "
            f"label_horizon={label_horizon}; the last train label would settle "
            "inside the valid window. Increase purge_days."
        )
    cal = pd.DatetimeIndex(calendar)
    start, end = pd.Timestamp(fold.train[0]), pd.Timestamp(fold.train[1])
    dates = cal[(cal >= start) & (cal < end)]
    if fold.purge_days > 0:
        if len(dates) <= fold.purge_days:
            raise ValueError(
                f"fold {fold.name!r}: purge would empty the orientation window "
                f"(train dates={len(dates)}, purge_days={fold.purge_days})"
            )
        dates = dates[:-fold.purge_days]
    if len(dates) == 0:
        raise ValueError(
            f"fold {fold.name!r}: no train source dates in "
            f"[{fold.train[0]}, {fold.train[1]}) on the calendar"
        )
    return dates


def fit_orientation_on_source_dates(
    ic: pd.DataFrame,
    train_dates: pd.DatetimeIndex,
    *,
    eps: float = 0.002,
    forbid_from: Any | None = None,
) -> dict[str, int]:
    """Orientation from an explicit list of already-purged train source dates.

    This is the entry point for the experiment runner, which owns the split and
    therefore already knows the exact train dates after purging.  ``forbid_from``
    (normally the first valid date) keeps the "train only" guard explicit: any
    date at or after it is a programming error, not a silent inclusion.
    """
    if eps < 0:
        raise ValueError(f"eps must be >= 0, got {eps}")
    dates = _validate_train_dates(train_dates, forbid_from)

    segment = ic.reindex(dates)
    if segment.isna().all(axis=None):
        raise ValueError(
            f"every IC value over the {len(dates)} train source dates "
            f"[{dates[0].date()} .. {dates[-1].date()}] is NaN; orientation "
            "cannot be estimated"
        )
    out: dict[str, int] = {}
    for c in ic.columns:
        mean_ic = float(segment[c].mean())
        if not np.isfinite(mean_ic) or abs(mean_ic) < eps:
            out[str(c)] = 0
        else:
            out[str(c)] = 1 if mean_ic > 0 else -1
    return out


def _validate_train_dates(
    train_source_dates: Iterable[Any],
    forbid_from: Any | None = None,
) -> pd.DatetimeIndex:
    """Normalise and validate a train source-date set.

    Called *before* any cache lookup so that every precondition is enforced on
    both the cached and the computed path (review Q03).  Duplicate dates are
    rejected: ``ic.reindex`` would repeat rows and silently change the mean.
    """
    dates = pd.DatetimeIndex(pd.to_datetime(list(train_source_dates))).normalize()
    if len(dates) == 0:
        raise ValueError("train_source_dates is empty; orientation is undefined")
    if not dates.is_unique:
        duplicated = dates[dates.duplicated()].unique()
        raise ValueError(
            f"train_source_dates contains {len(duplicated)} duplicated date(s), "
            f"first={duplicated[0].date()}. Passing the same date twice would "
            "weight it twice in the orientation mean."
        )
    dates = dates.sort_values()
    if forbid_from is not None:
        cutoff = pd.Timestamp(forbid_from)
        leaked = dates[dates >= cutoff]
        if len(leaked):
            raise ValueError(
                f"orientation source dates must all be < {cutoff.date()}; got "
                f"{len(leaked)} date(s) at or after it (first="
                f"{leaked[0].date()}), so valid/test IC would leak into the "
                "fold's orientation"
            )
    return dates


def _dates_digest(dates: pd.DatetimeIndex) -> str:
    """sha256 over the full normalised date sequence (not first/last/count)."""
    return hashlib.sha256(
        np.asarray(dates.to_numpy(), dtype="datetime64[ns]").view("int64").tobytes()
    ).hexdigest()


def fit_factor_orientation(
    ic: pd.DataFrame,
    folds: Mapping[str, FoldSpec],
    *,
    calendar: pd.DatetimeIndex,
    eps: float = 0.002,
    label_horizon: int = 1,
) -> dict[str, dict[str, int]]:
    """Per-fold factor orientation from that fold's train IC only.

    The train source dates are *derived* from the fold boundary, never supplied
    by the caller, so valid/test IC is structurally unreachable.  ``|mean IC| <
    eps`` maps to ``0``, which means "never gated" for that factor.
    """
    if ic.columns.empty:
        raise ValueError("IC frame has no factor columns")
    out: dict[str, dict[str, int]] = {}
    for name, fold in folds.items():
        dates = orientation_train_dates(fold, calendar, label_horizon=label_horizon)
        out[str(name)] = fit_orientation_on_source_dates(
            ic, dates, eps=eps, forbid_from=pd.Timestamp(fold.valid[0])
        )
    return out


# ----------------------------------------------------------------------------
# Rolling oriented ICIR
# ----------------------------------------------------------------------------


def rolling_oriented_icir(
    ic: pd.DataFrame,
    orientation: Mapping[str, int],
    *,
    calendar: pd.DatetimeIndex,
    gate_dates: pd.DatetimeIndex,
    window: int = 252,
    min_eff_frac: float = 0.8,
    ic_std_eps: float = 1e-8,
    label_horizon: int = 1,
    signal_asof: str = "after_close",
    periods_per_year: int = 252,
    label: str = "",
) -> RollingICIR:
    """Causal rolling oriented-ICIR, output indexed by gate date.

    The window counts *trading days* on the full calendar.  IC dates missing
    from the frame are NaN and are excluded from ``n_eff`` but still occupy
    their calendar slot, which is what "do not drop missing IC days and then
    shift the surviving rows" requires.

    Zero-variance rule (user-approved 2026-09-12, form R1): ``sigma`` of exactly
    ``0`` or NaN short-circuits to ``q = NaN``; ``ic_std_eps`` is applied only to
    strictly positive ``sigma``.
    """
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    if not 0.0 <= min_eff_frac <= 1.0:
        raise ValueError(
            f"min_eff_frac must be in [0, 1] (0 disables the n_eff fallback), "
            f"got {min_eff_frac}"
        )
    if ic_std_eps <= 0:
        raise ValueError(f"ic_std_eps must be > 0, got {ic_std_eps}")
    if periods_per_year <= 0:
        raise ValueError(f"periods_per_year must be > 0, got {periods_per_year}")

    cal = pd.DatetimeIndex(calendar)
    ic_cal = ic.reindex(cal)
    factors = list(ic_cal.columns)
    unknown = [c for c in factors if c not in orientation]
    if unknown:
        raise ValueError(
            f"orientation missing for factor(s) {unknown}. "
            "Fit orientation on a fold train segment before rolling."
        )

    orient = np.array([int(orientation[c]) for c in factors], dtype=np.float64)
    if not np.isin(orient, (-1.0, 0.0, 1.0)).all():
        raise ValueError(
            f"orientation values must be in {{-1, 0, 1}}, got {sorted(set(orient))}"
        )
    oriented = pd.DataFrame(
        ic_cal.to_numpy(dtype=np.float64) * orient, index=cal, columns=factors
    )

    mu_cal, sigma_cal, n_eff_cal = _rolling_stats(oriented, window)
    q_cal = _icir_from_stats(mu_cal, sigma_cal, ic_std_eps, periods_per_year)

    settled = latest_settled_source_date(
        gate_dates, label_horizon, signal_asof, cal
    )
    src_pos = cal.get_indexer(settled.to_numpy())
    on_cal = src_pos >= 0

    def _to_gate_dates(arr: np.ndarray) -> pd.DataFrame:
        out = np.full((len(settled), arr.shape[1]), np.nan, dtype=np.float64)
        out[on_cal] = arr[src_pos[on_cal]]
        return pd.DataFrame(out, index=pd.DatetimeIndex(settled.index), columns=factors)

    n_eff_gate = _to_gate_dates(n_eff_cal.astype(np.float64))
    n_eff_gate = n_eff_gate.fillna(0.0).astype(np.int64)

    min_eff = int(np.ceil(min_eff_frac * window))
    return RollingICIR(
        mu=_to_gate_dates(mu_cal),
        sigma=_to_gate_dates(sigma_cal),
        n_eff=n_eff_gate,
        q=_to_gate_dates(q_cal),
        min_eff=min_eff,
        window=window,
        label=label,
        label_horizon=label_horizon,
        signal_asof=signal_asof,
        periods_per_year=periods_per_year,
    )


def _repair_nonconstant_zero_sigma(
    values: np.ndarray,
    sigma_values: np.ndarray,
    n_values: np.ndarray,
    low_values: np.ndarray,
    high_values: np.ndarray,
    window: int,
) -> int:
    """Recompute sigma on windows that contradict the declared contract.

    The contract is: a window with at least two finite observations that are not
    all identical has ``sigma > 0``, so it takes the eps branch; ``sigma == 0``
    belongs exclusively to constant windows and is what R1 keys on.  A rolling
    kernel that maintains its moments incrementally can carry error from
    observations that have already left the window and report exactly 0 for a
    window that is not constant (review RECHECK section 2, reproduced there on
    pandas 2.2.3).  Whether that happens is an implementation detail of the
    kernel, so rather than trusting it, every cell that violates the contract is
    recomputed from the observations actually inside its window with a two-pass
    calculation, which is stable by construction.

    ``sigma_values`` is modified in place and must be writable; the number of
    repaired cells is returned so callers can surface it.
    """
    if not sigma_values.flags.writeable:
        raise ValueError(
            "sigma_values must be a writable array: the repair modifies it in "
            "place, and pandas' to_numpy() can return a read-only view. "
            "Pass a copy (see _rolling_stats)."
        )
    bad = (n_values >= 2) & (low_values != high_values) & ~(sigma_values > 0.0)
    rows, cols = np.nonzero(bad)
    for i, j in zip(rows.tolist(), cols.tolist()):
        lo = i - window + 1
        if lo < 0:
            lo = 0
        w = values[lo:i + 1, j]
        w = w[np.isfinite(w)]
        if w.size >= 2:
            sigma_values[i, j] = float(np.std(w, ddof=1))
    return int(rows.size)


def _rolling_stats(
    oriented: pd.DataFrame,
    window: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trailing count / mean / sample std (ddof=1) of an oriented-IC frame.

    Returns ``(mu, sigma, n_eff)`` as ``(m, k)`` arrays; ``mu`` is NaN where the
    window holds no finite observation, ``sigma`` is NaN where it holds fewer
    than two (pandas semantics for ``std(ddof=1)``).

    Numerical contract (review Q01 + RECHECK section 2).  The approved R1 branch
    keys on ``sigma == 0`` *exactly*, so:

    * sigma must be exactly 0 when the window's finite observations are all
      identical — an exact test (rolling max == rolling min, a comparison with
      no arithmetic) pins it, which a cumulative-sum variance cannot do (it
      leaves a ~1e-8 residual and silently turned R1 into R0 for 1952 of 2488
      full windows);
    * sigma must be strictly positive when the window is *not* constant — any
      cell where the kernel reports 0 or NaN there is recomputed from the
      window itself (see :func:`_repair_nonconstant_zero_sigma`), so the
      contract does not depend on the rolling kernel's internal accumulation.

    Neither mechanism is a tolerance: both are exact, and "strictly positive
    sigma still goes to the eps branch" therefore holds by construction.
    """
    roll = oriented.rolling(window, min_periods=1)
    mu = roll.mean()
    sigma = roll.std(ddof=1)
    n_eff = roll.count()
    low = roll.min()
    high = roll.max()

    constant = low.eq(high) & n_eff.ge(2)
    sigma = sigma.mask(constant, 0.0)

    values = oriented.to_numpy(dtype=np.float64)
    # `.copy()` is required: pandas may hand back a read-only view, and the
    # repair writes into this array in place.
    sigma_values = sigma.to_numpy(dtype=np.float64).copy()
    n_values = n_eff.to_numpy(dtype=np.int64)
    repaired = _repair_nonconstant_zero_sigma(
        values, sigma_values, n_values,
        low.to_numpy(dtype=np.float64), high.to_numpy(dtype=np.float64),
        window,
    )
    if repaired:
        print(f"[dynamic_ic] repaired {repaired} non-constant zero-variance "
              "window(s) with a two-pass recomputation")
    return (
        mu.to_numpy(dtype=np.float64),
        sigma_values,
        n_values,
    )


def _icir_from_stats(
    mu: np.ndarray,
    sigma: np.ndarray,
    ic_std_eps: float,
    periods_per_year: int,
) -> np.ndarray:
    """Annualised ICIR with the approved R1 zero-variance branch.

    ``sigma`` of exactly 0 or NaN cannot carry an extreme signal, so it
    short-circuits to NaN; ``ic_std_eps`` floors only strictly positive sigma.
    """
    ann = np.sqrt(float(periods_per_year))
    positive = np.isfinite(sigma) & (sigma > 0.0)
    denom = np.where(positive, np.maximum(sigma, ic_std_eps), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        return ann * mu / denom


# ----------------------------------------------------------------------------
# Gate shapes
# ----------------------------------------------------------------------------


def build_shrink_only_gate(
    q: pd.DataFrame,
    n_eff: pd.DataFrame,
    *,
    min_eff: int,
    g_min: float = 0.25,
    q_off: float = -0.50,
    orientation: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Gate form A: shrink-only smoothstep over ``q``, bounded in ``[g_min, 1]``.

        z = clip((q - q_off) / (0 - q_off), 0, 1)
        g = g_min + (1 - g_min) * (3 z^2 - 2 z^3)

    Fallbacks that all return ``g = 1``:

    * ``n_eff < min_eff``      — not enough settled observations;
    * ``orientation == 0``     — factor is not gated at all;
    * ``q`` is NaN             — zero/NaN variance, no settled label, or a gate
                                 date with no source date yet.

    A factor may only be *shrunk*; ``g > 1`` is impossible by construction.
    """
    if not 0.0 < g_min <= 1.0:
        raise ValueError(f"g_min must be in (0, 1], got {g_min}")
    if q_off >= 0.0:
        raise ValueError(f"q_off must be < 0, got {q_off}")
    if min_eff < 0:
        raise ValueError(f"min_eff must be >= 0, got {min_eff}")
    if not q.index.equals(n_eff.index) or list(q.columns) != list(n_eff.columns):
        raise ValueError(
            "q and n_eff must share the same index and columns. "
            f"q={q.shape}, n_eff={n_eff.shape}"
        )
    if orientation is not None:
        if not orientation.index.equals(q.index) or list(orientation.columns) != list(q.columns):
            raise ValueError(
                "orientation must share q's index and columns. "
                f"orientation={orientation.shape}, q={q.shape}"
            )

    qv = q.to_numpy(dtype=np.float64)
    with np.errstate(invalid="ignore"):
        z = np.clip((qv - q_off) / (0.0 - q_off), 0.0, 1.0)
        g = g_min + (1.0 - g_min) * (3.0 * z ** 2 - 2.0 * z ** 3)

    g = np.where(np.isnan(qv), 1.0, g)
    g = np.where(n_eff.to_numpy(dtype=np.float64) >= float(min_eff), g, 1.0)
    if orientation is not None:
        g = np.where(orientation.to_numpy(dtype=np.float64) != 0.0, g, 1.0)

    if not np.isfinite(g).all():
        raise ValueError("shrink-only gate produced non-finite values")
    if g.min() < g_min - 1e-12 or g.max() > 1.0 + 1e-12:
        raise ValueError(
            f"shrink-only gate left [{g.min()}, {g.max()}] — expected a subset "
            f"of [{g_min}, 1.0]"
        )
    return pd.DataFrame(g, index=q.index, columns=q.columns)


def gate_fallback_reasons(
    q: pd.DataFrame,
    n_eff: pd.DataFrame,
    orientation: pd.DataFrame | None,
    *,
    min_eff: int,
) -> pd.DataFrame:
    """Why each (gate date, factor) cell ends up at ``g = 1``.

    Values: ``none`` (the gate is active), ``n_eff``, ``orientation_zero``,
    ``q_nan``.  ``orientation_zero`` wins over ``q_nan`` because it is the
    earlier short-circuit, and the report needs the reasons to be countable
    independently.
    """
    reasons = np.full(q.shape, "none", dtype=object)
    reasons[np.isnan(q.to_numpy(dtype=np.float64))] = "q_nan"
    reasons[n_eff.to_numpy(dtype=np.float64) < float(min_eff)] = "n_eff"
    if orientation is not None:
        reasons[orientation.to_numpy(dtype=np.float64) == 0.0] = "orientation_zero"
    return pd.DataFrame(reasons, index=q.index, columns=q.columns)


# ----------------------------------------------------------------------------
# Row-level application
# ----------------------------------------------------------------------------


def _midnight_aligned(dates: np.ndarray) -> bool:
    """True when every value is midnight in its own datetime64 resolution."""
    unit, _ = np.datetime_data(dates.dtype)
    ticks_per_day = np.timedelta64(1, "D").astype(f"timedelta64[{unit}]").astype(np.int64)
    if ticks_per_day <= 0:
        return False
    return bool(np.all(dates.view(np.int64) % ticks_per_day == 0))


def _row_dates(df: pd.DataFrame, date_col: str) -> np.ndarray:
    """Row dates as a normalised ``datetime64`` array, without a needless copy.

    The experiment frames already carry normalised ``datetime64`` dates, so
    rebuilding them through ``to_datetime(...).normalize()`` on every one of the
    8 injection points is pure waste.  The alignment check is a modulo over the
    underlying integer ticks; anything that is *not* midnight-aligned (or not
    datetime at all) still takes the converting path.
    """
    column = df[date_col]
    values = column.to_numpy()
    if values.dtype.kind != "M":
        return pd.to_datetime(column).dt.normalize().to_numpy()
    if _midnight_aligned(values):
        return values
    return column.dt.normalize().to_numpy()


def align_gate_to_rows(
    df: pd.DataFrame,
    gate: pd.DataFrame,
    *,
    date_col: str,
    factor_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Multiply each row's factor columns by the gate of *that row's own date*.

    ``factor_cols`` selects a subset of the gate's columns, **by name**.  The
    subset may be any order and need not start at the gate's first column; the
    gate values follow their factor.  Selecting by position instead would apply
    a neighbouring factor's gate, which is what review Q02 reproduced.

    ``df`` is modified in place and returned.  That is deliberate: a
    3.2M-row x 101-column frame cannot afford a defensive copy, so the caller
    owns the isolation (``runner.py`` passes ``data.*.copy()`` frames).

    The column dtype is preserved: the gate is cast to the column's floating
    dtype before multiplying, so a float32 factor stays float32.  Multiplying by
    exactly ``1.0`` is then exact in IEEE-754 for every finite input, so an
    all-ones gate reproduces the input bit for bit.  Preserving the dtype also
    keeps the gated arm's feature matrix the same dtype as the ungated arm's,
    which matters because the stage-2 matrix is a paired N/G comparison: an
    upcast would otherwise be a second difference between the two arms.

    Every gated column must be floating point: an integer column would silently
    truncate (``10 * 0.5`` becomes ``0``), so it is rejected.
    """
    if date_col not in df.columns:
        raise KeyError(
            f"align_gate_to_rows: date column {date_col!r} absent from the frame"
        )
    chosen = list(gate.columns) if factor_cols is None else list(factor_cols)
    absent = [c for c in chosen if c not in df.columns]
    if absent:
        raise KeyError(
            f"align_gate_to_rows: gate covers factor(s) {absent} that are absent "
            "from the frame. Fix the candidate list or declare them as expected "
            "absences rather than dropping them silently."
        )
    unknown = [c for c in chosen if c not in gate.columns]
    if unknown:
        raise KeyError(
            f"align_gate_to_rows: factor_cols {unknown} are not columns of the "
            f"gate (gate has {list(gate.columns)}). The gate and the requested "
            "subset must come from the same candidate list."
        )
    non_float = [c for c in chosen if not np.issubdtype(df[c].dtype, np.floating)]
    if non_float:
        raise TypeError(
            f"align_gate_to_rows: column(s) {non_float} are not floating point. "
            "A multiplicative gate on an integer column truncates (10 * 0.5 -> 0), "
            "so cast the factor to float before gating."
        )
    if not chosen:
        return df

    dates = _row_dates(df, date_col)
    pos = pd.DatetimeIndex(gate.index).get_indexer(dates)
    if (pos < 0).any():
        missing = pd.DatetimeIndex(dates[pos < 0]).unique()
        raise ValueError(
            f"align_gate_to_rows: {len(missing)} row date(s) are missing from "
            f"the gate index, first={missing[0].date().isoformat()}. "
            "The gate must cover every row date (build it on the full calendar) "
            "or the run would silently mix gated and ungated rows."
        )

    # Column-wise selection: gate values follow their factor name, never position.
    # The gate is cast to each column's own dtype so the factor keeps it.
    gate_block = gate.loc[:, chosen].to_numpy(dtype=np.float64)
    for j, col in enumerate(chosen):
        values = df[col].to_numpy()
        col_gate = gate_block[pos, j]
        if col_gate.dtype != values.dtype:
            col_gate = col_gate.astype(values.dtype, copy=False)
        df[col] = values * col_gate
    return df


# ----------------------------------------------------------------------------
# Causal assertions
# ----------------------------------------------------------------------------


def assert_gate_causality(
    gate: pd.DataFrame,
    ic_index: pd.Index,
    *,
    calendar: pd.DatetimeIndex,
    label_horizon: int,
    signal_asof: str,
) -> None:
    """Assert every gate date only uses labels settled by that date's cutoff.

    Two independent checks:

    1. ``ic_index`` must equal the calendar, because the rolling window is
       measured in trading days.  Dropping missing IC days and then shifting the
       surviving rows would silently shorten the window.
    2. For every gate date, ``label_end(settled(t)) <= asof(t)``.

    The mapping is recomputed here rather than read back from the builder, so a
    future change to the builder's mapping cannot pass silently.  This is a
    *structural* guard: it cannot see whether the gate values themselves were
    built from future IC — that content-level property is covered by the
    future-perturbation test (gate 15).
    """
    cal = pd.DatetimeIndex(calendar)
    if not pd.DatetimeIndex(ic_index).equals(cal):
        raise ValueError(
            "IC frame index must equal the trading calendar; rolling windows are "
            f"counted in trading days. ic_index={len(ic_index)} rows, "
            f"calendar={len(cal)} rows."
        )
    gate_dates = pd.DatetimeIndex(gate.index)
    settled = latest_settled_source_date(
        gate_dates, label_horizon, signal_asof, cal
    )
    asof = _signal_asof_dates(gate_dates, cal, signal_asof)

    use_pos = cal.get_indexer(settled.to_numpy())
    label_end_pos = use_pos + int(label_horizon)
    ok = use_pos >= 0
    if ok.any() and (label_end_pos[ok] >= len(cal)).any():
        bad = int(np.flatnonzero(ok & (label_end_pos >= len(cal)))[0])
        raise ValueError(
            f"gate date {gate_dates[bad].date()} maps to source "
            f"{settled.iloc[bad].date()} whose label ends beyond the calendar end"
        )
    label_end = np.full(len(gate_dates), np.datetime64("NaT"), dtype="datetime64[ns]")
    cal_values = cal.to_numpy()
    label_end[ok] = cal_values[label_end_pos[ok]]
    asof_values = asof.to_numpy()

    violated = ok & (label_end > asof_values)
    if violated.any():
        bad = int(np.flatnonzero(violated)[0])
        raise ValueError(
            "gate causality violated at "
            f"{gate_dates[bad].date()}: latest IC source date "
            f"{settled.iloc[bad].date()} has label_end "
            f"{pd.Timestamp(label_end[bad]).date()} > asof "
            f"{pd.Timestamp(asof_values[bad]).date()} "
            f"(label_horizon={label_horizon}, signal_asof={signal_asof})"
        )


def _signal_asof_dates(
    gate_dates: pd.DatetimeIndex,
    calendar: pd.DatetimeIndex,
    signal_asof: str,
) -> pd.Series:
    """Latest settled close for each gate date: ``t`` or ``t - 1``."""
    if signal_asof == "after_close":
        return pd.Series(gate_dates.to_numpy(), index=gate_dates, name="asof")
    if signal_asof != "before_close":
        raise ValueError(
            f"signal_asof must be one of {SIGNAL_ASOF_VALUES}, got {signal_asof!r}"
        )
    pos = calendar.get_indexer(gate_dates.to_numpy())
    prev = pos - 1
    out = np.full(len(gate_dates), np.datetime64("NaT"), dtype="datetime64[ns]")
    ok = prev >= 0
    out[ok] = calendar.to_numpy()[prev[ok]]
    return pd.Series(out, index=gate_dates, name="asof")


# ----------------------------------------------------------------------------
# Cache
# ----------------------------------------------------------------------------


@lru_cache(maxsize=4)
def _panel_fingerprint_cached(resolved_path: str, size: int, mtime_ns: int) -> str:
    """sha256 of a panel file.  Keyed by (path, size, mtime) so a changed file
    always invalidates the memo."""
    digest = hashlib.sha256()
    with open(resolved_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def panel_fingerprint(path: str | Path) -> str:
    """Content hash of a panel file — a stale cache must never be reused."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"panel not found: {p}")
    stat = p.stat()
    return _panel_fingerprint_cached(str(p.resolve()), stat.st_size, stat.st_mtime_ns)


def gate_cache_key(components: Mapping[str, Any]) -> str:
    """Stable digest over every input that can change the gate values."""
    blob = json.dumps(
        {k: components[k] for k in sorted(components)},
        sort_keys=True, ensure_ascii=False, default=str,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def save_gate_cache(
    cache_dir: str | Path,
    key: str,
    frames: Mapping[str, pd.DataFrame],
    meta: Mapping[str, Any],
) -> Path:
    """Persist gate artefacts under ``cache_dir/<key>`` and return that path."""
    target = Path(cache_dir) / key
    target.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_parquet(target / f"{name}.parquet")
    payload = dict(meta)
    payload["cache_key"] = key
    payload["implementation_version"] = IMPLEMENTATION_VERSION
    payload["gate_formula_version"] = GATE_FORMULA_VERSION
    (target / "meta.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return target


def load_gate_cache(
    cache_dir: str | Path,
    key: str,
    required: Sequence[str],
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]] | None:
    """Load a cached gate, or ``None`` when it is incomplete or unreadable.

    ``required`` names every table the caller needs.  A cache missing any of
    them is rejected as a whole rather than partially accepted — a partial hit
    would otherwise produce a run built from two different code versions.

    The caller owns the key, which already covers every input; ``meta.json``
    stores the same components dict the key was built from, so a hit is
    auditable field by field.
    """
    target = Path(cache_dir) / key
    meta_path = target / "meta.json"
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        missing = [n for n in required if not (target / f"{n}.parquet").exists()]
        if missing:
            return None
        frames = {n: pd.read_parquet(target / f"{n}.parquet") for n in required}
    except Exception:
        return None
    return frames, meta


# ----------------------------------------------------------------------------
# Config-driven build (the experiment runner's entry point)
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class GateArtifacts:
    """Everything one fold's gate build produces, for reuse and reporting."""

    gate: pd.DataFrame
    ic: pd.DataFrame
    mu: pd.DataFrame
    sigma: pd.DataFrame
    n_eff: pd.DataFrame
    q: pd.DataFrame
    reasons: pd.DataFrame
    orientation: dict[str, int]
    calendar: pd.DatetimeIndex
    min_eff: int
    cache_key: str
    cache_dir: Path
    cache_hit: bool

    def coverage(self, *, split_start: Any, split_end: Any) -> dict[str, Any]:
        """Gate-day coverage inside a half-open split, per factor."""
        cal = self.calendar
        mask = (cal >= pd.Timestamp(split_start)) & (cal < pd.Timestamp(split_end))
        gated = self.gate.loc[cal[mask]]
        reasons = self.reasons.loc[cal[mask]]
        out: dict[str, Any] = {
            "dates": int(mask.sum()),
            "any_factor_gated_dates": int((gated < 1.0).any(axis=1).sum()),
            "per_factor": {},
        }
        for c in gated.columns:
            active = reasons[c] == "none"
            out["per_factor"][c] = {
                "orientation": self.orientation[c],
                "gated_dates": int((gated[c] < 1.0).sum()),
                "active_dates": int(active.sum()),
                "min_g": float(gated[c].min()),
                "fallback_n_eff": int((reasons[c] == "n_eff").sum()),
                "fallback_orientation_zero": int((reasons[c] == "orientation_zero").sum()),
                "fallback_q_nan": int((reasons[c] == "q_nan").sum()),
            }
        return out


def build_candidate_gate(
    cfg: Any,
    *,
    train_source_dates: pd.DatetimeIndex,
    valid_start: Any | None = None,
    periods_per_year: int = 252,
    min_cross_section_n: int = 200,
    use_cache: bool = True,
) -> GateArtifacts:
    """Build one fold's candidate-factor gate from a :class:`DynamicICConfig`.

    ``train_source_dates`` must be the run's own train IC source dates *after*
    purging — the runner already owns that set, and passing it here keeps the
    orientation rule identical to the split the models actually see.

    The cache key covers every input that can change the gate values, so a
    stale cache can never be picked up silently; a hit is reported via
    ``cache_hit`` and auditable through ``meta.json``.
    """
    if not getattr(cfg, "enabled", False):
        raise ValueError("build_candidate_gate called with enabled=False")
    candidates = tuple(cfg.candidates)
    if not candidates:
        raise ValueError("DynamicICConfig.candidates is empty")
    if cfg.gate_form not in IMPLEMENTED_GATE_FORMS:
        raise ValueError(
            f"gate_form={cfg.gate_form!r} is not implemented in this stage; "
            f"implemented forms are {IMPLEMENTED_GATE_FORMS}"
        )

    # Every precondition is checked BEFORE the cache is consulted, so a hit only
    # skips computation -- it can never skip a validation (review Q03).
    train_dates = _validate_train_dates(train_source_dates, valid_start)

    cache_dir = Path(cfg.cache_dir)
    required_tables = (
        "gate", "ic", "mu", "sigma", "n_eff", "q", "reasons", "flat_dates",
    )
    # Full date-set digest, not first/last/count: two different train sets can
    # share their endpoints and size (review Q03).
    orientation_input = {
        "first_train_date": train_dates.min().date().isoformat(),
        "last_train_date": train_dates.max().date().isoformat(),
        "n_train_dates": int(len(train_dates)),
        "orientation_eps": float(cfg.orientation_eps),
        "train_dates_digest": _dates_digest(train_dates),
    }
    components: dict[str, Any] = {
        "panel_fingerprint": panel_fingerprint(cfg.panel_path),
        # Normalised to forward slashes: the separator is not part of the panel's
        # identity, and an un-normalised path split the cache in two -- a caller
        # passing a Path object (Windows backslashes) and one passing the string
        # constant (forward slashes) produced two keys holding byte-identical
        # tables.  Only the path identity changes here, never a gate value, so
        # IMPLEMENTATION_VERSION is deliberately NOT bumped: for callers that
        # already passed forward slashes the key is unchanged.
        "panel_path": Path(cfg.panel_path).as_posix(),
        "candidates": list(candidates),
        "allow_absent_candidates": list(cfg.allow_absent_candidates),
        "label": cfg.label,
        "label_horizon": int(cfg.label_horizon),
        "signal_asof": cfg.signal_asof,
        "window": int(cfg.window),
        "min_eff_frac": float(cfg.min_eff_frac),
        "min_cross_section_n": int(min_cross_section_n),
        "periods_per_year": int(periods_per_year),
        "gate_form": cfg.gate_form,
        "gate_formula_version": GATE_FORMULA_VERSION,
        "implementation_version": IMPLEMENTATION_VERSION,
        "g_min": float(cfg.g_min),
        "q_off": float(cfg.q_off),
        "orientation_input": orientation_input,
    }
    fingerprint = components["panel_fingerprint"]
    key = gate_cache_key(components)

    if use_cache:
        cached = load_gate_cache(cache_dir, key, required_tables)
        if cached is not None:
            frames, meta = cached
            cal = pd.DatetimeIndex(frames["gate"].index)
            return GateArtifacts(
                gate=frames["gate"], ic=frames["ic"], mu=frames["mu"],
                sigma=frames["sigma"], n_eff=frames["n_eff"], q=frames["q"],
                reasons=frames["reasons"],
                orientation={k: int(v) for k, v in meta["orientation"].items()},
                calendar=cal, min_eff=int(meta["min_eff"]),
                cache_key=key, cache_dir=cache_dir, cache_hit=True,
            )

    ic, flat_dates = compute_factor_rank_ic_with_diagnostics_from_parquet(
        cfg.panel_path, candidates, cfg.label,
        min_cross_section_n=min_cross_section_n,
        batch_size=len(candidates),
    )
    cal = pd.DatetimeIndex(ic.index)
    orientation = fit_orientation_on_source_dates(
        ic, train_dates, eps=cfg.orientation_eps, forbid_from=valid_start
    )
    stats = rolling_oriented_icir(
        ic, orientation, calendar=cal, gate_dates=cal,
        window=cfg.window, min_eff_frac=cfg.min_eff_frac,
        label_horizon=cfg.label_horizon, signal_asof=cfg.signal_asof,
        periods_per_year=periods_per_year, label=cfg.label,
    )
    orient_frame = pd.DataFrame(
        {c: np.full(len(cal), float(orientation[c])) for c in ic.columns},
        index=cal,
    )
    gate = build_shrink_only_gate(
        stats.q, stats.n_eff, min_eff=stats.min_eff,
        g_min=cfg.g_min, q_off=cfg.q_off, orientation=orient_frame,
    )
    reasons = gate_fallback_reasons(
        stats.q, stats.n_eff, orient_frame, min_eff=stats.min_eff
    )
    assert_gate_causality(
        gate, ic.index, calendar=cal,
        label_horizon=cfg.label_horizon, signal_asof=cfg.signal_asof,
    )

    if use_cache:
        save_gate_cache(
            cache_dir, key,
            {
                "gate": gate, "ic": ic, "mu": stats.mu, "sigma": stats.sigma,
                "n_eff": stats.n_eff, "q": stats.q, "reasons": reasons,
                "flat_dates": flat_dates,
            },
            {
                # The same components dict the key was built from, plus the
                # fitted orientation.  Storing it verbatim keeps the audit trail
                # from drifting away from the key (review Q03).
                "cache_components": components,
                "orientation": {k: int(v) for k, v in orientation.items()},
                "min_eff": int(stats.min_eff),
            },
        )

    return GateArtifacts(
        gate=gate, ic=ic, mu=stats.mu, sigma=stats.sigma, n_eff=stats.n_eff,
        q=stats.q, reasons=reasons, orientation=orientation, calendar=cal,
        min_eff=stats.min_eff, cache_key=key, cache_dir=cache_dir, cache_hit=False,
    )
