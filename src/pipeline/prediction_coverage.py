"""Refuse to publish a ledger built on incomplete model-day coverage.

An absent score is indistinguishable from "not selected": the next-day
execution sells the holding.  A single missing model-day therefore silently
liquidates one leg of the book.  Check every model against the trading
calendar before a ledger or the daily publisher runs.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.pipeline.live_store import LiveStore


@dataclass(frozen=True)
class CoverageGap:
    model: str
    missing_dates: tuple[pd.Timestamp, ...]

    def describe(self) -> str:
        preview = ", ".join(d.date().isoformat() for d in self.missing_dates[:5])
        extra = len(self.missing_dates) - 5
        if extra > 0:
            preview = f"{preview} (+{extra} more)"
        return f"{self.model}: {len(self.missing_dates)} missing day(s) [{preview}]"


class PredictionCoverageError(RuntimeError):
    """Raised when persisted predictions do not cover the requested calendar."""

    def __init__(self, gaps: list[CoverageGap], start: pd.Timestamp,
                 end: pd.Timestamp, exp_dir: Path) -> None:
        self.gaps = tuple(gaps)
        detail = "; ".join(gap.describe() for gap in self.gaps)
        super().__init__(
            f"prediction coverage gap in {start.date()}..{end.date()} under "
            f"{exp_dir}: {detail}. Rerun the prediction step "
            "(daily_update, or scripts.dataset.live_predict with the factor "
            "panel) before publishing the ledger."
        )


def prediction_dates(exp_dir: Path, model: str) -> set[pd.Timestamp]:
    path = Path(exp_dir) / f"predictions_live_{model}.parquet"
    if not path.exists():
        return set()
    frame = pd.read_parquet(path, columns=["time"])
    return {pd.Timestamp(t).normalize()
            for t in pd.to_datetime(frame["time"]).unique()}


def trading_dates(
    start: pd.Timestamp,
    end: pd.Timestamp | None,
    *,
    store_root: str | Path | None = None,
    price_path: str | Path | None = None,
) -> list[pd.Timestamp]:
    """Trading calendar from the live store, falling back to the price file."""
    start = pd.Timestamp(start).normalize()
    end = None if end is None else pd.Timestamp(end).normalize()
    dates: list[pd.Timestamp] = []
    if store_root is not None:
        try:
            store = LiveStore(store_root)
            frame = store.read("base_panel", columns=["time"],
                               start=start, end=end)
            dates = sorted({pd.Timestamp(t).normalize()
                            for t in pd.to_datetime(frame["time"])})
        except Exception:  # noqa: BLE001 - fall back to the price snapshot
            dates = []
    if not dates and price_path is not None:
        frame = pd.read_parquet(price_path, columns=["time"])
        dates = sorted({pd.Timestamp(t).normalize()
                        for t in pd.to_datetime(frame["time"])})
    if not dates:
        raise ValueError(
            "cannot resolve the trading calendar: pass a readable live store "
            f"({store_root}) or price path ({price_path})"
        )
    if end is None:
        end = dates[-1]
    return [d for d in dates if start <= d <= end]


def coverage_gaps(
    exp_dir: Path,
    models: tuple[str, ...],
    required_dates: list[pd.Timestamp],
) -> list[CoverageGap]:
    required = {pd.Timestamp(d) for d in required_dates}
    gaps = []
    for model in models:
        missing = tuple(sorted(required - prediction_dates(exp_dir, model)))
        if missing:
            gaps.append(CoverageGap(model=model, missing_dates=missing))
    return gaps


def ensure_coverage(
    exp_dir: Path,
    models: tuple[str, ...],
    start: pd.Timestamp,
    end: pd.Timestamp | None = None,
    *,
    store_root: str | Path | None = None,
    price_path: str | Path | None = None,
) -> dict[str, object]:
    """Raise ``PredictionCoverageError`` unless every model covers [start, end]."""
    start = pd.Timestamp(start).normalize()
    required = trading_dates(start, end, store_root=store_root, price_path=price_path)
    if not required:
        raise ValueError(f"no trading days in {start.date()}..{end} for coverage check")
    gaps = coverage_gaps(exp_dir, models, required)
    if gaps:
        raise PredictionCoverageError(gaps, required[0], required[-1], Path(exp_dir))
    return {
        "models": list(models),
        "first_date": required[0].date().isoformat(),
        "last_date": required[-1].date().isoformat(),
        "trade_days": len(required),
    }
