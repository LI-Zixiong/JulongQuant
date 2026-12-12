"""Prepare the ranked live portfolio before account execution."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.portfolio.scoring import smooth_predictions

from src.data.live_predictions import read_live_prediction, read_veto_prediction

# V2 live ensemble: dual DLinear (new79 + old79) + GDCN (C sm10, 2026-08-10).
MODELS = ("dlin_new79", "dlin_old79", "gdcn")


def load_live_predictions(
    exp_dir: Path, smooth_window: int, start: pd.Timestamp,
    models: tuple[str, ...] = MODELS,
    leg_weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Load frozen model predictions, smooth, rank, and compute the leg score.

    leg_weights: optional per-model weights over the rank space.  Missing models
    default to equal share; weights are renormalised over ``models``.
    """
    merged = None
    date_sets: dict[str, set[pd.Timestamp]] = {}
    for model in models:
        path = exp_dir / f"predictions_live_{model}.parquet"
        part = read_live_prediction(path)
        if not np.isfinite(part["y_pred"].to_numpy(dtype=float)).all():
            raise ValueError(f"{model} has non-finite live scores")
        dup = int(part.duplicated(["time", "stock_id"]).sum())
        if dup:
            print(f"  [warn] {model}: {dup} duplicate (time, stock_id) rows kept last", flush=True)
        part = part[["time", "stock_id", "y_pred"]].rename(columns={"y_pred": model})
        part = part.drop_duplicates(["time", "stock_id"], keep="last")
        date_sets[model] = set(pd.to_datetime(part["time"]).unique())
        merged = part if merged is None else merged.merge(part, on=["time", "stock_id"], how="inner")
    if merged is None or merged.empty:
        raise ValueError(f"No overlapping prediction rows across models {models}")
    union = set().union(*date_sets.values())
    inter = set.intersection(*date_sets.values())
    lost = sorted(union - inter)
    if lost:
        print(
            f"  [warn] prediction handoff: {len(lost)} date(s) dropped by inner join "
            f"({[str(pd.Timestamp(d).date()) for d in lost][:5]})",
            flush=True,
        )
    merged = merged.drop_duplicates(["time", "stock_id"], keep="last")
    merged = merged.sort_values(["time", "stock_id"]).reset_index(drop=True)
    dates = sorted(pd.to_datetime(merged["time"].unique()))
    before = [d for d in dates if d < start]
    if smooth_window > 1 and len(before) < smooth_window - 1:
        raise ValueError(
            f"EW {smooth_window}d needs {smooth_window - 1} warm-up dates before {start.date()}, "
            f"but predictions_live_* contain only {len(before)}. Run live_predict.py again."
        )
    if smooth_window > 1 and len(before) == smooth_window - 1:
        print(
            f"  [warn] warm-up has no slack: exactly {len(before)} dates before "
            f"{start.date()}; adding a model or date gap will break the ledger",
            flush=True,
        )
    smoothed = smooth_predictions(merged, models, smooth_window)
    for model in models:
        smoothed[f"{model}_rank"] = smoothed.groupby("time")[model].rank(pct=True)
    rank_cols = [f"{m}_rank" for m in models]
    if leg_weights:
        w_dbg = {m: float(leg_weights.get(m, 1.0)) for m in models}
        tot = sum(v for v in w_dbg.values() if v > 0) or 1.0
        print("  [weights] " + "  ".join(f"{m}={w_dbg[m] / tot:.3f}" for m in models), flush=True)
    smoothed = _combine_leg_score(smoothed, models, leg_weights)
    smoothed["rank"] = smoothed.groupby("time")["ew_score"].rank(method="first", ascending=False)
    return smoothed[smoothed["time"] >= start].sort_values(["time", "rank"]).reset_index(drop=True)


def _combine_leg_score(df: pd.DataFrame, models: tuple[str, ...],
                       leg_weights: dict[str, float] | None) -> pd.DataFrame:
    """Combine per-leg rank columns into ``ew_score`` (weighted or equal)."""
    out = df.copy()
    if leg_weights:
        raw = {m: float(leg_weights.get(m, 1.0)) for m in models}
        total = sum(v for v in raw.values() if v > 0)
        if total <= 0:
            raise ValueError(f"leg_weights must contain a positive weight, got {leg_weights}")
        w = {m: (v / total if v > 0 else 0.0) for m, v in raw.items()}
        out["ew_score"] = sum(out[f"{m}_rank"] * w[m] for m in models)
    else:
        out["ew_score"] = out[[f"{m}_rank" for m in models]].mean(axis=1)
    return out


def apply_price_veto(
    scores: pd.DataFrame, veto_path: Path | str, quantile: float = 0.10,
    smooth_window: int = 10,
) -> pd.DataFrame:
    """把价量排名最差的 ``quantile`` 从候选里剔除（改为最低分，不删行）。

    语义是"淘汰"而不是"删除"：被否决的股票仍留在 scores 里参与持仓管理，
    但分数被压到最低，因此不会再被选入 Top-N；已有持仓会在下一次调仓时被换出。
    """
    veto = read_veto_prediction(veto_path)
    veto = veto.drop_duplicates(["time", "stock_id"], keep="last")
    veto = veto.sort_values(["stock_id", "time"])
    if not np.isfinite(veto["y_pred"].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite veto scores")
    if smooth_window > 1:
        veto = veto.reset_index(drop=True)
        veto["y_pred"] = (veto.groupby("stock_id", sort=False)["y_pred"]
                          .rolling(smooth_window, min_periods=1).mean().droplevel(0))
    merged = scores.merge(
        veto[["time", "stock_id", "y_pred"]].rename(columns={"y_pred": "_veto_score"}),
        on=["time", "stock_id"], how="left",
    )
    missing_veto = merged["_veto_score"].isna()
    if missing_veto.any():
        raise ValueError(f"Missing veto predictions for {int(missing_veto.sum())} matched rows.")
    merged["_veto_rank"] = merged.groupby("time")["_veto_score"].rank(pct=True)
    blocked = merged["_veto_rank"] <= float(quantile)
    merged.loc[blocked, "ew_score"] = -1.0
    merged["rank"] = merged.groupby("time")["ew_score"].rank(method="first", ascending=False)
    print(
        f"  [veto] price-volume bottom {quantile:.0%} blocked: "
        f"{int(blocked.sum()):,} stock-days ({blocked.mean():.1%})",
        flush=True,
    )
    return merged.drop(columns=["_veto_score", "_veto_rank"])
