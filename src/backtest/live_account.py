"""Build the production EW-rank account ledger from frozen model predictions.

Run after ``daily_update`` and ``live_predict``.  Deterministic replay of the
real account from a start date using only date-available information.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.ensemble_utils import normalize_keys, smooth_predictions
from src.backtest.real_backtest import RealBacktestConfig, run_real_backtest
from src.config.write_guard import guard_write
from src.pipeline.live_store import LiveStore

# V2 live ensemble: dual DLinear (new79 + old79) + GDCN (C sm10, 2026-08-10).
MODELS = ("dlin_new79", "dlin_old79", "gdcn")
OPTIONAL_PRICE_COLUMNS = (
    "up_limit", "high_limit", "limit_up_price", "down_limit", "low_limit",
    "limit_down_price", "is_paused", "paused", "suspend", "suspended",
    "is_suspended", "trade_status", "is_st", "st", "risk_warning",
)


def _atomic_parquet(frame: pd.DataFrame, path: Path, index: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(tmp, index=index)
    tmp.replace(path)


def _atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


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
        if not path.exists():
            raise FileNotFoundError(f"Missing live prediction: {path}")
        part = normalize_keys(pd.read_parquet(path))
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
    path = Path(veto_path)
    if not path.exists():
        raise FileNotFoundError(f"veto prediction file not found: {path}")
    veto = pd.read_parquet(path, columns=["time", "stock_id", "y_pred"]).copy()
    veto["time"] = pd.to_datetime(veto["time"])
    veto["stock_id"] = veto["stock_id"].astype(str).str.zfill(6)
    veto = veto.drop_duplicates(["time", "stock_id"], keep="last")
    veto = veto.sort_values(["stock_id", "time"])
    if smooth_window > 1:
        veto["y_pred"] = veto.groupby("stock_id")["y_pred"].transform(
            lambda x: x.rolling(smooth_window, min_periods=1).mean()
        )
    merged = scores.merge(
        veto[["time", "stock_id", "y_pred"]].rename(columns={"y_pred": "_veto_score"}),
        on=["time", "stock_id"], how="left",
    )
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


def load_prices(path: Path, start: pd.Timestamp, store: LiveStore | None = None) -> pd.DataFrame:
    if store is not None and store.exists():
        prices = store.read("base_panel", start=start)
        required = {"time", "stock_id", "close", "pre_close"}
        missing = required - set(prices.columns)
        if not missing:
            return prices[prices["time"] >= start].copy()
    try:
        import pyarrow.parquet as pq
        available = set(pq.ParquetFile(path).schema.names)
        columns = [c for c in ("time", "stock_id", "close", "pre_close", *OPTIONAL_PRICE_COLUMNS)
                   if c in available]
        prices = pd.read_parquet(path, columns=columns)
    except Exception:
        prices = pd.read_parquet(path)
    required = {"time", "stock_id", "close", "pre_close"}
    missing = required - set(prices.columns)
    if missing:
        raise ValueError(f"Unified panel missing price columns: {sorted(missing)}")
    prices = normalize_keys(prices)
    return prices[prices["time"] >= start].copy()


def _website_ledger_tables(
    result: dict, config: RealBacktestConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    trades = result["trade_log"].copy()
    snapshots = result["position_snapshots"].copy()
    if trades.empty:
        trades = pd.DataFrame(columns=[
            "date", "action", "stock_id", "shares", "lots", "price", "gross", "fee",
            "commission", "transfer_fee", "stamp_tax", "reference_price", "slippage_cost",
        ])
    else:
        is_buy = trades["action"].eq("BUY")
        buy_bps = trades.get("bin", pd.Series(2, index=trades.index)).map(
            config.buy_slippage_bps,
        ).fillna(0.0)
        slip_rate = np.where(
            is_buy, buy_bps / 10000.0, config.sell_slippage_bps / 10000.0,
        )
        trades["reference_price"] = np.where(
            is_buy, trades["price"] / (1.0 + slip_rate),
            trades["price"] / (1.0 - slip_rate),
        )
        trades["slippage_cost"] = trades["shares"] * (trades["price"] - trades["reference_price"]).abs()
        trades["commission"] = np.maximum(trades["gross"] * config.commission_rate, config.min_commission)
        trades["stamp_tax"] = np.where(is_buy, 0.0, trades["gross"] * config.stamp_tax_rate)
        trades["transfer_fee"] = 0.0

    daily = pd.concat([
        result["daily_equity"], result["daily_cash"], result["daily_market_value"],
        result["daily_n_positions"], result["daily_n_buys"], result["daily_n_sells"],
        result["daily_filtered"].rename("blocked_buys"),
        result["daily_blocked_sells"].rename("blocked_sells"),
        result["daily_returns"].rename("daily_return"), result["daily_nav"],
        result["daily_target_ratio"].rename("target_ratio"),
        result["daily_capped_ratio"].rename("capped_ratio"),
        result["daily_realized_ratio"].rename("realized_ratio"),
        result["daily_budget_source"].rename("budget_source"),
    ], axis=1).reset_index().rename(columns={"index": "date"})

    if trades.empty:
        cost_daily = pd.DataFrame(index=pd.DatetimeIndex([], name="date"))
    else:
        temp = trades.copy()
        temp["gross_buy"] = np.where(temp["action"].eq("BUY"), temp["gross"], 0.0)
        temp["gross_sell"] = np.where(temp["action"].eq("SELL"), temp["gross"], 0.0)
        temp["realized_pnl_daily"] = temp.get("realized_pnl", pd.Series(0.0, index=temp.index)).fillna(0.0)
        cost_daily = temp.groupby("date")[[
            "gross_buy", "gross_sell", "commission", "transfer_fee", "stamp_tax",
            "slippage_cost", "realized_pnl_daily",
        ]].sum()
    daily = daily.merge(cost_daily, left_on="date", right_index=True, how="left")
    for col in ("gross_buy", "gross_sell", "commission", "transfer_fee", "stamp_tax",
                "slippage_cost", "realized_pnl_daily"):
        if col not in daily:
            daily[col] = 0.0
        daily[col] = daily[col].fillna(0.0)
    daily["fees"] = daily["commission"] + daily["transfer_fee"] + daily["stamp_tax"]
    daily["friction_cost"] = daily["fees"] + daily["slippage_cost"]
    daily["turnover"] = np.where(
        daily["equity"] > 0,
        (daily["gross_buy"] + daily["gross_sell"]) / (2.0 * daily["equity"]), 0.0,
    )
    daily["realized_pnl"] = daily["realized_pnl_daily"]
    if snapshots.empty:
        daily["unrealized_pnl"] = 0.0
    else:
        unrealized = snapshots.groupby("date")["unrealized_pnl"].sum()
        daily = daily.merge(unrealized.rename("unrealized_pnl"), left_on="date", right_index=True, how="left")
        daily["unrealized_pnl"] = daily["unrealized_pnl"].fillna(0.0)
    orders = pd.DataFrame(columns=["date", "stock_id", "side", "shares", "status", "reason"])
    return daily, trades, orders


def build_ledger(
    exp_dir: Path,
    price_path: Path,
    output_dir: Path,
    start: pd.Timestamp,
    capital: float,
    top_n: int,
    smooth_window: int,
    commission_rate: float,
    min_commission: float,
    stamp_tax_rate: float,
    buy_slippage_bps: tuple[float, float, float],
    sell_slippage_bps: float,
    cash_ratio: float,
    buffer_exit_n: int = 50,
    buffer_mode: str = "fixed",
    tier1_only: bool = False,
    leg_weights: dict[str, float] | None = None,
    regime_csv_path: str = "",
    regime_defense_score: float | None = None,
    regime_danger_ratio: float = 0.80,
    regime_recovery_steps: int = 3,
    models: tuple[str, ...] = MODELS,
    dividend_path: str | Path | None = None,
    timing_csv: str | Path | None = None,
    veto_path: str | Path | None = None,
    veto_quantile: float = 0.10,
    end: pd.Timestamp | None = None,
) -> dict:
    scores = load_live_predictions(exp_dir, smooth_window, start, models=models,
                                   leg_weights=leg_weights)
    if veto_path:
        scores = apply_price_veto(scores, veto_path, veto_quantile, smooth_window)
    if end is not None:
        scores = scores[scores["time"] <= end].copy()
    store = LiveStore()
    prices = load_prices(price_path, start, store=store)
    if end is not None:
        prices = prices[prices["time"] <= end].copy()
    config = RealBacktestConfig(
        capital=capital, max_stocks=top_n, pred_col="ew_score",
        position_sizing="budget", cash_ratio=cash_ratio,
        start_date=start,
        commission_rate=commission_rate, min_commission=min_commission,
        stamp_tax_rate=stamp_tax_rate,
        buy_slippage_bps={1: buy_slippage_bps[0], 2: buy_slippage_bps[1],
                          3: buy_slippage_bps[2]},
        sell_slippage_bps=sell_slippage_bps,
        buffer_exit_n=buffer_exit_n,
        buffer_mode=buffer_mode,
        tier1_only=tier1_only,
        regime_csv_path=regime_csv_path,
        regime_defense_score=regime_defense_score,
        regime_danger_ratio=regime_danger_ratio,
        regime_recovery_steps=regime_recovery_steps,
        timing_csv=str(timing_csv) if timing_csv else None,
    )
    dividends = None
    if dividend_path:
        _div_path = Path(dividend_path)
        if not _div_path.exists():
            raise FileNotFoundError(f"dividend file not found: {_div_path}")
        dividends = pd.read_parquet(_div_path)
        if "stock_id" not in dividends.columns and "ts_code" in dividends.columns:
            dividends["stock_id"] = dividends["ts_code"].astype(str).str[:6].str.zfill(6)
        if "stock_id" in dividends.columns:
            dividends["stock_id"] = dividends["stock_id"].astype(str).str.zfill(6)
    result = run_real_backtest(scores, prices, config=config, dividends=dividends)
    account, trades, orders = _website_ledger_tables(result, config)
    summary = dict(result["summary"])
    summary.update({
        "total_fees": float(account["fees"].sum()),
        "total_slippage_cost": float(account["slippage_cost"].sum()),
        "total_friction_cost": float(account["friction_cost"].sum()),
        "execution_assumptions": {
            "position_sizing": f"top{int(config.max_stocks)}_{config.position_sizing}",
            "bin_budget_weights": {"strong": 1.0, "elite": 2.0},
            "cash_ratio": float(cash_ratio),
            "commission_rate_each_side": float(commission_rate),
            "minimum_commission_per_order": float(min_commission),
            "stamp_tax_sell_rate": float(stamp_tax_rate),
            "transfer_fee_each_side_rate": 0.0,
            "buy_slippage_bps_by_tier": {
                "1": float(buy_slippage_bps[0]), "2": float(buy_slippage_bps[1]),
                "3": float(buy_slippage_bps[2]),
            },
            "sell_slippage_bps": float(sell_slippage_bps),
            "lot_size": int(config.lot_size),
        },
    })
    for name in ("real_account_ew5d.parquet", "real_returns_ew5d.parquet",
                 "real_positions_ew5d.parquet", "real_trades_ew5d.parquet",
                 "real_orders_ew5d.parquet", "real_scores_ew5d.parquet",
                 "real_summary_ew5d.json"):
        guard_write(output_dir / name, purpose="account ledger", allow=True)
    _atomic_parquet(account, output_dir / "real_account_ew5d.parquet")
    _atomic_parquet(result["daily_returns"].rename("strategy_return").reset_index(),
                    output_dir / "real_returns_ew5d.parquet")
    _atomic_parquet(result["position_snapshots"], output_dir / "real_positions_ew5d.parquet")
    _atomic_parquet(trades, output_dir / "real_trades_ew5d.parquet")
    _atomic_parquet(orders, output_dir / "real_orders_ew5d.parquet")
    _atomic_parquet(scores, output_dir / "real_scores_ew5d.parquet")
    _atomic_json(summary, output_dir / "real_summary_ew5d.json")
    timing_cols = [c for c in ("target_ratio", "capped_ratio", "realized_ratio",
                               "budget_source") if c in account.columns]
    if timing_cols:
        _atomic_parquet(account[["date", *timing_cols]],
                        output_dir / "real_timing_ew5d.parquet")
    result["daily_account"] = account.set_index("date")
    result["trade_log"] = trades
    result["order_log"] = orders
    result["summary"] = summary
    return result
