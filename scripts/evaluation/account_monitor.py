"""Append one daily row per live account: NAV/回撤、规模分位、换手、腿间相关。

用法: python -m scripts.evaluation.account_monitor
输出: reports/monitor/account_style.csv（追加，按 (date, account) 去重）
"""
from __future__ import annotations

from pathlib import Path

import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "dataset/processed/v2/factor_panel_106f_cur1500_static_20261124.parquet"
LIVE_FACTOR = ROOT / "dataset/cache/live/generations"
ACCOUNTS = {
    "JLQ-4.1-Flash": ROOT / "reports/strategy_v1/jlq4_flash",
    "JLQ-4.1-Pro": ROOT / "reports/strategy_v1/jlq4_pro",
}
OUT = ROOT / "reports/monitor/account_style.csv"
SNAPSHOT = ROOT / "dataset/cache/live/universe_snapshot.json"


def bench_returns(start, end) -> pd.Series:
    """全池 1500 等权、收盘-收盘日收益（取自 live store）。"""
    from src.pipeline.live_store import LiveStore

    snap = json.load(open(SNAPSHOT, encoding="utf-8"))
    ids = set(snap.get("stocks") or snap.get("stock_ids") or [])
    px = LiveStore().read("base_panel", columns=["time", "stock_id", "close"],
                          start=str(pd.Timestamp(start).date()), end=str(pd.Timestamp(end).date()))
    px = px[px.stock_id.isin(ids)]
    piv = px.pivot_table(index="time", columns="stock_id", values="close").sort_index()
    return piv.pct_change().mean(axis=1).dropna()


def _live_factor_month() -> Path | None:
    gens = sorted(LIVE_FACTOR.glob("generation_*"))
    if not gens:
        return None
    parts = sorted((gens[-1] / "files/factor_panel").glob("*.parquet"))
    return parts[-1] if parts else None


def size_table() -> pd.DataFrame:
    cols = ["time", "stock_id", "F001SIZE", "1d_next_raw"]
    live = _live_factor_month()
    frames = [pd.read_parquet(PANEL, columns=cols)]
    if live is not None:
        frames.append(pd.read_parquet(live, columns=[c for c in cols if c != "1d_next_raw"]))
    p = pd.concat(frames, ignore_index=True).drop_duplicates(["time", "stock_id"], keep="last")
    p["time"] = pd.to_datetime(p["time"]).dt.normalize()
    p["stock_id"] = p.stock_id.astype(str).str.zfill(6)
    p["q"] = p.groupby("time")["F001SIZE"].transform(
        lambda s: pd.qcut(s, 5, labels=False, duplicates="drop"))
    return p


def main() -> None:
    size = size_table()
    size_pct = size.groupby("time")["F001SIZE"].rank(pct=True)
    size = size.assign(size_pct=size_pct.to_numpy())
    last_day = size.time.max()
    q_ret = (size.dropna(subset=["1d_next_raw"])
                 .groupby(["time", "q"])["1d_next_raw"].mean().unstack())
    rows = []
    for name, d in ACCOUNTS.items():
        daily = pd.read_parquet(d / "real_account_ew5d.parquet").set_index("date")
        pos = pd.read_parquet(d / "real_positions_ew5d.parquet")
        day = pos[pos.date == pos.date.max()]
        nav = daily["nav"]
        dd = float((nav / nav.cummax() - 1).min())
        snap = size[size.time == size.time.max()][["stock_id", "size_pct"]]
        m = day.merge(snap, on="stock_id")
        w = m.market_value / m.market_value.sum()
        # 近 20 日小盘桶（Q1）与大盘桶（Q5）的等权收益差
        spread = float((q_ret[0].tail(20).add(1).prod() - q_ret[4].tail(20).add(1).prod()))
        bench = bench_returns(daily.index.min(), daily.index.max())
        if len(bench):
            b = (1 + bench).cumprod()
            b = b / b.iloc[0]
            common = b.index.intersection(daily.index)
            bench_nav = float(b.loc[common[-1]])
            bench_dd = float((b.loc[common] / b.loc[common].cummax() - 1).min())
            excess_20d = float(nav.iloc[-1] / nav.iloc[-21]) - float(b.loc[common[-1]] / b.loc[common[-21]])
        else:
            bench_nav = bench_dd = excess_20d = float("nan")
        rows.append({
            "date": pd.Timestamp(daily.index[-1]).date(),
            "account": name,
            "nav": round(float(nav.iloc[-1]), 6),
            "drawdown": round(dd, 4),
            "positions": int(len(day)),
            "size_pct_weighted": round(float((m.size_pct * w).sum()), 3),
            "q1_weight": round(float(w[m.size_pct <= 0.2].sum()), 3),
            "turnover": round(float(daily["turnover"].iloc[-1]), 4),
            "q1_minus_q5_20d": round(spread, 4),
            "bench_nav": round(bench_nav, 4),
            "bench_drawdown": round(bench_dd, 4),
            "dd_vs_bench": round(dd - bench_dd, 4),
            "excess_20d": round(excess_20d, 4),
        })
    new = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=new.columns)
    merged = pd.concat([old, new]).drop_duplicates(subset=["date", "account"], keep="last")
    merged.sort_values(["date", "account"]).to_csv(OUT, index=False)
    print(new.to_string(index=False))


if __name__ == "__main__":
    main()
