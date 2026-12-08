"""Build the pure-Tushare unified daily base panel (v2).

Consumes `dataset/raw/tushare/*` (full re-pull 2012-01 ~ today) and emits a
new base under `dataset/processed/v2/`.  The old CSMAR+Tushare mixed pipeline
inputs were deleted on 2026-08-08; this script is the replacement producer.

口径 (agreed 2026-08-07/08, see mds/TUSHARE_REBUILD_20260807.md):
  - 后复权: close_adj = close * adj_factor (Tushare adj_factor)
  - ret_daily = close / pre_close - 1 (raw close)
  - volume = vol(手) * 100, amount = amount(千元) * 1000
  - mktcap_total = total_mv(万元) * 1e4, shares(万股) * 1e4
  - limit_status: 官方 daily_basic 字段（0-6，2/3=涨停、5/6=跌停、3/6=一字），
    下游因子/过滤已适配官方编码；缺省时由 stk_limit + OHLC 推导
  - universe: index_weight ZZ500/ZZ1000 月度成分 → PIT 标志 universe_member
  - 行业: index_member SW2014 L1 PIT → industry_sw (6 位 industry_code)
  - is_st: namechange 名称含 ST/*ST 的区间 → PIT 标志
  - 财务: income/balancesheet/cashflow report_type=1 + disclosure_date
    actual_date (fallback f_ann_date, fallback 理论披露日) → 季度面板
  - 停牌: 上市区间内无 daily 行即为停牌（稀疏面板，天然缺行）
  - 交易日历: daily 去重 trade_date 推导（trade_cal 未落盘）
  - mkt_ret_vw: 每日全市场市值加权收益率（CAPM 残差因子批次直接读取）

Outputs (new paths, 不覆盖生产):
  dataset/processed/v2/unified_daily_panel.parquet
  dataset/processed/v2/financial_quarterly_panel.parquet
  dataset/processed/v2/base_panel_audit.json

Usage:
    python -m scripts.dataset.build_base_panel
"""
from __future__ import annotations


import json
import sys
from pathlib import Path

from src.config.paths import RAW_TUSHARE, V2
from src.config.write_guard import guard_write
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd



from src.pipeline.base_panel import (
    BasePanelConfig,
    forward_fill_financial_to_daily,
    run_base_panel_checks,
    shift_to_theoretical_available_date,
)

RAW = RAW_TUSHARE
OUT = V2

START_DATE = "2012-01-01"

# Financial statement column maps (Tushare -> old unified panel names).
BS_MAP = {
    "total_assets": "total_assets",
    "total_liab": "total_liabilities",
    "total_hldr_eqy_exc_min_int": "equity_parent",
    "total_hldr_eqy_inc_min_int": "total_equity",
    "total_cur_assets": "current_assets",
    "total_nca": "noncurrent_assets",
    "total_cur_liab": "current_liabilities",
    "total_ncl": "noncurrent_liabilities",
    "money_cap": "cash",
    "accounts_receiv": "receivables",
    "inventories": "inventory",
    "acct_payable": "payables_trade",
    "goodwill": "goodwill",
    "fix_assets": "fix_assets",
}
IS_MAP = {
    "total_revenue": "revenue_total",
    "revenue": "revenue",
    "oper_cost": "cost_revenue",
    "n_income_attr_p": "net_profit_parent",
    "n_income": "net_profit",
    "operate_profit": "operating_profit",
    "sell_exp": "sell_expense",
    "admin_exp": "admin_expense",
    "fin_exp": "finance_expense",
    "rd_exp": "rd_expense",
    "income_tax": "income_tax",
    "basic_eps": "eps_basic",
}
CF_MAP = {
    "n_cashflow_act": "cf_operating",
    "c_fr_sale_sg": "cf_sales_cash",
    "c_pay_acq_const_fiolta": "cf_capex",
    "c_recp_borrow": "cf_borrow",
    "c_prepay_amt_borr": "cf_repay_debt",
    "c_recp_cap_contrib": "cf_equity_issue",
    "c_pay_dist_dpcp_int_exp": "cf_dividend_paid",
}


def load_monthly(
    interface: str,
    years: set[str] | None = None,
    months: set[str] | None = None,
) -> pd.DataFrame:
    """Concatenate monthly parquet partitions of one raw interface.

    ``months`` (full ``YYYY-MM`` stems) is authoritative when provided: it
    filters the files AND fails fast on any expected month missing. Only the
    four daily tables (daily / adj_factor / daily_basic / stk_limit) pass
    ``months``; PIT / event tables must never be month-truncated because the
    current-day PIT state may come from months or years ago.
    """
    d = RAW / interface
    files = sorted(d.glob("*.parquet"))
    files = [f for f in files if f.name != "_unknown.parquet"]
    if months is not None:
        stems = {f.stem for f in files}
        missing = set(months) - stems
        if missing:
            raise FileNotFoundError(
                f"{interface}: missing monthly partitions: {sorted(missing)}"
            )
        files = [f for f in files if f.stem in months]
    elif years:
        files = [f for f in files if f.stem.split("-")[0] in years]
    if not files:
        raise FileNotFoundError(f"no parquet files under {d}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def build_daily_master(
    years: set[str] | None = None,
    date_min: str | None = None,
    date_max: str | None = None,
) -> pd.DataFrame:
    """Merge daily / adj_factor / daily_basic / stk_limit into the daily master.

    ``date_min``/``date_max`` (inclusive) restrict which monthly partitions are
    read for the four daily tables — an I/O optimization that is
    output-equivalent to reading the full years and truncating, because all
    four tables join on (stock_id, time) and no row depends on earlier rows.
    ``date_min=None`` keeps the legacy whole-years behavior.
    """
    months = None
    if date_min is not None:
        m_min = pd.Timestamp(date_min).to_period("M")
        m_max = (
            pd.Timestamp(date_max).to_period("M")
            if date_max is not None else m_min
        )
        months = {str(p) for p in pd.period_range(m_min, m_max, freq="M")}
    daily = load_monthly("daily", years, months)
    adj = load_monthly("adj_factor", years, months)[
        ["ts_code", "trade_date", "adj_factor"]
    ]
    basic = load_monthly("daily_basic", years, months)
    limit = load_monthly("stk_limit", years, months)

    daily = daily.rename(
        columns={
            "ts_code": "stock_id",
            "trade_date": "time",
            "vol": "volume_raw",
            "amount": "amount_raw",
        }
    )
    daily["stock_id"] = daily["stock_id"].str[:6].str.zfill(6)
    daily["time"] = pd.to_datetime(daily["time"], errors="coerce")
    if date_max is not None:
        cutoff = pd.Timestamp(date_max)
        daily = daily[daily["time"] <= cutoff]
    daily["volume"] = daily["volume_raw"] * 100.0
    daily["amount"] = daily["amount_raw"] * 1000.0
    daily["ret_daily"] = daily["close"] / daily["pre_close"] - 1.0
    daily = daily.drop(columns=["volume_raw", "amount_raw"])

    for df in (adj, basic, limit):
        df["stock_id"] = df["ts_code"].str[:6].str.zfill(6)
        df["time"] = pd.to_datetime(df["trade_date"], errors="coerce")
    if date_max is not None:
        adj = adj[adj["time"] <= cutoff]
        basic = basic[basic["time"] <= cutoff]
        limit = limit[limit["time"] <= cutoff]

    adj = adj[["stock_id", "time", "adj_factor"]].drop_duplicates(
        ["stock_id", "time"], keep="last"
    )
    daily = daily.merge(adj, on=["stock_id", "time"], how="left")
    daily["close_adj"] = daily["close"] * daily["adj_factor"]

    basic_cols = {
        "total_mv": "mktcap_total",
        "circ_mv": "mktcap_float",
        "total_share": "total_share",
        "float_share": "float_share",
        "free_share": "free_share",
        "turnover_rate": "turnover_rate",
        "turnover_rate_f": "turnover_rate_f",
        "volume_ratio": "volume_ratio",
        "pe_ttm": "pe_ttm",
        "ps_ttm": "ps_ttm",
        "pb": "pb",
        "dv_ttm": "dv_ttm",
        "limit_status": "limit_status",
    }
    keep = ["stock_id", "time"] + [c for c in basic_cols if c in basic.columns]
    basic = basic[keep].rename(columns=basic_cols).drop_duplicates(
        ["stock_id", "time"], keep="last"
    )
    for col in ("mktcap_total", "mktcap_float"):
        if col in basic.columns:
            basic[col] = basic[col] * 1e4
    for col in ("total_share", "float_share", "free_share"):
        if col in basic.columns:
            basic[col] = basic[col] * 1e4
    daily = daily.merge(basic, on=["stock_id", "time"], how="left")

    lim = limit[["stock_id", "time", "up_limit", "down_limit"]].drop_duplicates(
        ["stock_id", "time"], keep="last"
    )
    daily = daily.merge(lim, on=["stock_id", "time"], how="left")

    if "limit_status" in daily.columns:
        daily["limit_status"] = pd.to_numeric(
            daily["limit_status"], errors="coerce")
        missing = daily["limit_status"].isna()
        if missing.any():
            daily.loc[missing, "limit_status"] = derive_limit_status(
                daily.loc[missing])
    else:
        daily["limit_status"] = derive_limit_status(daily)

    daily = daily.drop_duplicates(["stock_id", "time"], keep="last")
    daily = daily[daily["close"].notna()].copy()
    return daily.sort_values(["stock_id", "time"]).reset_index(drop=True)


def derive_limit_status(df: pd.DataFrame) -> pd.Series:
    """Fallback official-encoding limit_status from stk_limit + OHLC."""
    eps = 1e-6
    up = (df["close"] >= df["up_limit"] * (1 - eps)) & df["up_limit"].notna()
    dn = (df["close"] <= df["down_limit"] * (1 + eps)) & df["down_limit"].notna()
    same_ohlc = (df["open"] == df["high"]) & (df["low"] == df["close"])
    status = pd.Series(0, index=df.index, dtype="int8")
    status[df["ret_daily"] > 0] = 1
    status[df["ret_daily"] < 0] = 4
    status[up] = 2
    status[dn] = 5
    status[same_ohlc & up] = 3
    status[same_ohlc & dn] = 6
    return status


def merge_listing_info(daily: pd.DataFrame) -> pd.DataFrame:
    """Merge list_date/delist_date/market from stock_basic."""
    sb = pd.read_parquet(RAW / "stock_basic" / "all.parquet")
    sb["stock_id"] = sb["ts_code"].str[:6].str.zfill(6)
    sb["list_date"] = pd.to_datetime(sb["list_date"], errors="coerce")
    sb["delist_date"] = pd.to_datetime(sb["delist_date"], errors="coerce")
    info = sb[["stock_id", "list_date", "delist_date", "market"]].drop_duplicates(
        "stock_id"
    )
    return daily.merge(info, on="stock_id", how="left")


def merge_is_st(daily: pd.DataFrame) -> pd.DataFrame:
    """PIT ST flag from namechange (name contains ST/*ST)."""
    nc = load_monthly("namechange")
    nc["stock_id"] = nc["ts_code"].str[:6].str.zfill(6)
    nc["start"] = pd.to_datetime(nc["start_date"], errors="coerce")
    nc["end"] = pd.to_datetime(nc["end_date"], errors="coerce")
    st = nc[
        nc["name"].astype(str).str.contains("ST", case=False, na=False)
    ].copy()
    st = st[["stock_id", "start", "end"]].dropna(subset=["start"])
    st = st.drop_duplicates(["stock_id", "start"], keep="last")
    st["is_st"] = 1
    return apply_interval_flag(daily, st, "is_st", 0)


def apply_interval_flag(
    daily: pd.DataFrame,
    intervals: pd.DataFrame,
    value_col: str,
    default,
    end_inclusive: bool = False,
) -> pd.DataFrame:
    """Flag daily rows covered by [start, end) intervals (per-stock).

    intervals: DataFrame with stock_id, start, end and value_col.
    Covered rows get value_col = interval value; others keep default.
    Uses per-stock searchsorted (pandas merge_asof + by= is unreliable here).
    end_inclusive=True treats the interval as [start, end] (industry: the out
    date is still the old industry's last day); False keeps [start, end)
    (ST: the rename day is no longer flagged).
    """
    daily = daily.copy()
    daily[value_col] = default
    if intervals.empty:
        return daily
    intervals = intervals.dropna(subset=["start"]).sort_values(
        ["stock_id", "start"])
    sids = intervals["stock_id"].unique()
    sub = daily[daily["stock_id"].isin(sids)]
    if sub.empty:
        return daily
    parts = []
    for sid, g in sub.groupby("stock_id", sort=False):
        iv = intervals[intervals["stock_id"] == sid]
        starts = iv["start"].to_numpy()
        ends = iv["end"].to_numpy()
        vals = iv[value_col].to_numpy()
        t = g["time"].to_numpy()
        idx = np.searchsorted(starts, t, side="right") - 1
        valid = idx >= 0
        covered = np.zeros(len(g), dtype=bool)
        if valid.any():
            e = ends[idx[valid]]
            if end_inclusive:
                covered[valid] = pd.isna(e) | (t[valid] <= e)
            else:
                covered[valid] = pd.isna(e) | (t[valid] < e)
        g = g.copy()
        if covered.any():
            g.loc[covered, value_col] = vals[idx[covered]]
        parts.append(g)
    flagged = pd.concat(parts, ignore_index=True)
    daily = daily.merge(
        flagged[["stock_id", "time", value_col]],
        on=["stock_id", "time"],
        how="left",
        suffixes=("", "_f"),
    )
    daily[value_col] = daily[f"{value_col}_f"].fillna(daily[value_col])
    return daily.drop(columns=[f"{value_col}_f"])


def merge_universe_pit(daily: pd.DataFrame) -> pd.DataFrame:
    """Monthly ZZ500/ZZ1000 constituency -> per-(stock, month) member flag."""
    iw = load_monthly("index_weight")
    iw = iw[iw["index_code"].isin(("000905.SH", "000852.SH"))]
    iw["stock_id"] = iw["con_code"].str[:6].str.zfill(6)
    iw["ym"] = pd.to_datetime(iw["trade_date"], errors="coerce").dt.to_period("M")
    members = iw[["stock_id", "ym"]].drop_duplicates().assign(member=1)
    daily["ym"] = daily["time"].dt.to_period("M")
    daily = daily.merge(members, on=["stock_id", "ym"], how="left")
    daily["universe_member"] = daily["member"].fillna(0).astype("int8")
    return daily.drop(columns=["ym", "member"])


def merge_industry_pit(daily: pd.DataFrame) -> pd.DataFrame:
    """SW2014 L1 PIT industry from index_member + index_classify."""
    im = pd.read_parquet(RAW / "index_member" / "all.parquet")
    cls = pd.read_parquet(RAW / "index_classify" / "all.parquet")
    l1 = cls[
        (cls["level"] == "L1") & (cls["src"] == "SW2014")
    ][["index_code", "industry_code"]].drop_duplicates("index_code")
    im = im.merge(l1, on="index_code", how="inner")
    im["stock_id"] = im["con_code"].str[:6].str.zfill(6)
    im["in"] = pd.to_datetime(im["in_date"], errors="coerce")
    im["out"] = pd.to_datetime(im["out_date"], errors="coerce")
    im = im[["stock_id", "in", "out", "industry_code"]].dropna(subset=["in"])
    im = im.drop_duplicates(["stock_id", "in"], keep="last")
    im["industry_sw"] = pd.to_numeric(im["industry_code"], errors="coerce")
    return apply_interval_flag(
        daily,
        im.rename(columns={"in": "start", "out": "end"}),
        "industry_sw",
        np.nan,
        end_inclusive=True,
    )


def add_market_return(daily: pd.DataFrame) -> pd.DataFrame:
    """Per-date value-weighted market return over the full base panel.

    Matches the legacy base contract: mkt_ret_vw is identical for every stock
    on a date and is computed from all stocks with valid return and market cap
    (computed before any universe filter, so it is the full-market return).
    The CAPM residual factor batch (F004/F005/F013/F014/F017) reads this column.
    """
    valid = daily["ret_daily"].notna() & daily["mktcap_total"].gt(0)
    v = daily.loc[valid]
    num = (v["ret_daily"] * v["mktcap_total"]).groupby(v["time"]).sum()
    den = v["mktcap_total"].groupby(v["time"]).sum()
    vw = num / den.where(den > 0)
    daily["mkt_ret_vw"] = daily["time"].map(vw)
    return daily


FFILL_QUARTER_LIMIT = 4

FINANCIAL_META_COLS = {
    "stock_id",
    "accper",
    "available_date",
    "disclosure_source",
    "financial_source",
    "theoretical_available_date",
    "is_accper_0101_duplicate",
}


def carry_forward_financial_fields(
    fin: pd.DataFrame, limit: int = FFILL_QUARTER_LIMIT,
) -> pd.DataFrame:
    """Carry each financial field forward within a stock, bounded by `limit` quarters.

    Tushare's Q1/Q3 statements routinely omit 固定资产 (fix_assets) for a large
    share of companies (2026Q1 49%, 2026Q3 98% missing, vs Q2 under 1%).  The
    daily merge copies one whole report row, so a missing field in the newest
    row replaces the previous valid value with NaN.  Fill per column here
    instead: earlier disclosed value, at most `limit` consecutive quarters.
    Never backwards -- backward filling would use a later disclosure to rewrite
    history and breaks PIT.
    """
    value_cols = [
        c for c in fin.columns
        if c not in FINANCIAL_META_COLS and pd.api.types.is_numeric_dtype(fin[c])
    ]
    fin = fin.sort_values(["stock_id", "accper"]).copy()
    fin[value_cols] = (
        fin[value_cols]
        .groupby(fin["stock_id"], sort=False)
        .ffill(limit=limit)
    )
    return fin


def build_financial_quarterly() -> pd.DataFrame:
    """Income/BS/CF (report_type=1) + disclosure lag -> quarterly panel."""
    bs = load_monthly("balancesheet")
    inc = load_monthly("income")
    cf = load_monthly("cashflow")

    def prep(frame: pd.DataFrame, mapping: dict[str, str], source: str) -> pd.DataFrame:
        frame = frame[frame["report_type"].astype(str) == "1"].copy()
        frame["stock_id"] = frame["ts_code"].str[:6].str.zfill(6)
        frame["accper"] = pd.to_datetime(frame["end_date"], errors="coerce")
        frame = frame.dropna(subset=["accper"])
        frame["f_ann_date"] = pd.to_datetime(frame["f_ann_date"], errors="coerce")
        keep = {"stock_id", "accper", "f_ann_date", "update_flag"} | set(mapping)
        out = frame[[c for c in keep if c in frame.columns]].rename(columns=mapping)
        out["financial_source"] = source
        # Tushare ships one row per announcement plus a corrected row
        # (update_flag=1) for the same date; the corrected row carries the
        # reported values while the original may be all-NaN.
        out["update_flag"] = (
            pd.to_numeric(out["update_flag"], errors="coerce").fillna(0)
            if "update_flag" in out.columns
            else 0
        )
        out = out.sort_values(["stock_id", "accper", "f_ann_date", "update_flag"])
        out = out.drop_duplicates(["stock_id", "accper"], keep="last")
        return out.drop(columns=["update_flag"], errors="ignore")

    bs = prep(bs, BS_MAP, "tushare_bs").rename(columns={"f_ann_date": "f_ann_date_bs"})
    inc = prep(inc, IS_MAP, "tushare_income")
    cf = prep(cf, CF_MAP, "tushare_cf").rename(columns={"f_ann_date": "f_ann_date_cf"})

    fin = inc.merge(
        bs.drop(columns=["financial_source"], errors="ignore"),
        on=["stock_id", "accper"],
        how="outer",
    )
    fin = fin.merge(
        cf.drop(columns=["financial_source"], errors="ignore"),
        on=["stock_id", "accper"],
        how="outer",
    )
    # A revised balance sheet or cash flow statement is published after the
    # income statement; the row only becomes fully knowable at the latest of
    # the three announcement dates.
    ann_cols = [c for c in ("f_ann_date", "f_ann_date_bs", "f_ann_date_cf") if c in fin.columns]
    fin["f_ann_date"] = fin[ann_cols].max(axis=1)
    fin = fin.drop(columns=[c for c in ("f_ann_date_bs", "f_ann_date_cf") if c in fin.columns])

    # Raw Tushare parquet can contain Python None in object columns.  Coerce all
    # financial fields to numeric so downstream vectorized factor math sees NaN
    # instead of None.
    meta_cols = {"stock_id", "accper", "f_ann_date", "financial_source"}
    for col in fin.columns:
        if col not in meta_cols:
            fin[col] = pd.to_numeric(fin[col], errors="coerce")

    # Disclosure: actual_date from disclosure_date, fallback f_ann_date.
    dd = load_monthly("disclosure_date")
    dd["stock_id"] = dd["ts_code"].str[:6].str.zfill(6)
    dd["accper"] = pd.to_datetime(dd["end_date"], errors="coerce")
    dd["actual_date"] = pd.to_datetime(dd["actual_date"], errors="coerce")
    dd = dd[["stock_id", "accper", "actual_date"]].dropna(subset=["accper"])
    dd = dd.drop_duplicates(["stock_id", "accper"], keep="last")
    fin = fin.merge(dd, on=["stock_id", "accper"], how="left")

    fin["available_date"] = fin["actual_date"].fillna(fin["f_ann_date"])
    fin["disclosure_source"] = np.where(
        fin["actual_date"].notna(), "disclosure_date",
        np.where(fin["f_ann_date"].notna(), "f_ann_date", "theoretical"),
    )
    theo = shift_to_theoretical_available_date(fin["accper"])
    fallback = fin["available_date"].isna() | (
        fin["available_date"] <= fin["accper"]
    )
    fin.loc[fallback, "available_date"] = theo[fallback]

    # PIT: raw keeps several statement versions per (stock, accper) once a
    # report is restated.  Keep the version that was already public on the
    # disclosure date; pairing a revised value with the first disclosure date
    # would leak later information into the past.
    fin["_ann"] = fin["f_ann_date"].fillna(fin["available_date"])
    fin["_known"] = (fin["_ann"] <= fin["available_date"]).astype(np.int8)
    fin = fin.sort_values(
        ["stock_id", "accper", "_known", "_ann"], na_position="first"
    )
    chosen = fin.groupby(["stock_id", "accper"], sort=False).tail(1)
    late_only = chosen["_known"].eq(0)
    if bool(late_only.any()):
        earliest = (
            fin[fin["_known"].eq(0)]
            .sort_values(["stock_id", "accper", "_ann"])
            .groupby(["stock_id", "accper"], sort=False).head(1)
        )
        chosen = pd.concat([chosen[~late_only], earliest])
    # The stored values come from a version published at f_ann_date; a later
    # revision must not become visible on the earlier disclosure date.
    ann = pd.to_datetime(chosen["f_ann_date"], errors="coerce")
    late_revision = ann.notna() & (ann > chosen["available_date"])
    chosen.loc[late_revision, "available_date"] = ann[late_revision]
    fin = (
        chosen.drop(columns=["_ann", "_known", "f_ann_date", "actual_date"])
        .sort_values(["stock_id", "accper"])
        .reset_index(drop=True)
    )
    fin = carry_forward_financial_fields(fin)
    # F106 FIXED_ASSET_TURN avg denominator: previous quarter's fix_assets,
    # carried with the current record's available_date (the average only becomes
    # knowable when the current report is public).
    fin = fin.sort_values(["stock_id", "accper"])
    fin["fix_assets_lag"] = fin.groupby("stock_id")["fix_assets"].shift(1)
    return fin.reset_index(drop=True)


def merge_event_pit(daily: pd.DataFrame) -> pd.DataFrame:
    """Attach PIT daily columns for forecast / express / holder / unlock events.

    All columns are "latest announced as of date t" (merge_asof backward on the
    announcement date), so no future information leaks into history.
    """
    daily = daily.sort_values(["stock_id", "time"]).reset_index(drop=True)

    def asof_attach(events: pd.DataFrame, ts_col: str, cols: tuple[str, ...]) -> pd.DataFrame:
        """Latest-event-as-of per stock (searchsorted; merge_asof+by unreliable)."""
        events = events.sort_values(["stock_id", ts_col]).reset_index(drop=True)
        ev_by_stock = {
            sid: grp for sid, grp in events.groupby("stock_id", sort=False)
        }
        out = daily.copy()
        for col in cols:
            if pd.api.types.is_datetime64_any_dtype(events[col]):
                out[col] = pd.NaT
            else:
                out[col] = np.nan
        for stock_id, g in daily.groupby("stock_id", sort=False):
            ev = ev_by_stock.get(stock_id)
            if ev is None or ev.empty:
                continue
            ev_ts = ev[ts_col].to_numpy()
            idx = np.searchsorted(ev_ts, g["time"].to_numpy(), side="right") - 1
            valid = idx >= 0
            if not valid.any():
                continue
            for col in cols:
                out.loc[g.index[valid], col] = ev[col].to_numpy()[idx[valid]]
        return out

    # F101: forecast (net_profit_min/max, last_parent_net; 万元)
    fc = load_monthly("forecast")
    fc["stock_id"] = fc["ts_code"].str[:6].str.zfill(6)
    fc["ann_date"] = pd.to_datetime(fc["ann_date"], errors="coerce")
    fc = fc.dropna(subset=["ann_date"])
    fc["np_mid"] = (
        pd.to_numeric(fc["net_profit_min"], errors="coerce")
        + pd.to_numeric(fc["net_profit_max"], errors="coerce")
    ) / 2.0
    fc["np_last"] = pd.to_numeric(fc["last_parent_net"], errors="coerce")
    fc = fc.dropna(subset=["np_mid"])
    fc = fc.sort_values(["stock_id", "ann_date"]).drop_duplicates(
        ["stock_id", "ann_date"], keep="last"
    )
    fc_events = fc[["stock_id", "ann_date", "np_mid", "np_last"]].rename(
        columns={
            "ann_date": "forecast_ann_ts",
            "np_mid": "forecast_np_mid",
            "np_last": "forecast_np_last",
        }
    )
    daily = asof_attach(
        fc_events, "forecast_ann_ts",
        ("forecast_ann_ts", "forecast_np_mid", "forecast_np_last"),
    )

    # F102: express (n_income 元 -> 万元; yoy_net_profit %), revision vs forecast mid
    ex = load_monthly("express")
    ex["stock_id"] = ex["ts_code"].str[:6].str.zfill(6)
    ex["ann_date"] = pd.to_datetime(ex["ann_date"], errors="coerce")
    ex["accper"] = pd.to_datetime(ex["end_date"], errors="coerce")
    ex = ex.dropna(subset=["ann_date", "accper"])
    ex["express_np"] = pd.to_numeric(ex["n_income"], errors="coerce") / 1e4
    ex["express_yoy"] = pd.to_numeric(ex["yoy_net_profit"], errors="coerce")
    ex = ex.dropna(subset=["express_np"])
    ex = ex.sort_values(["stock_id", "accper", "ann_date"]).drop_duplicates(
        ["stock_id", "accper"], keep="last"
    )
    fc_period = fc.copy()
    fc_period["accper"] = pd.to_datetime(fc_period["end_date"], errors="coerce")
    fc_period = fc_period.dropna(subset=["accper"])
    fc_period = fc_period.sort_values(["stock_id", "accper", "ann_date"]).drop_duplicates(
        ["stock_id", "accper"], keep="last"
    )
    ex = ex.merge(
        fc_period[["stock_id", "accper", "np_mid"]].rename(columns={"np_mid": "express_fc_mid"}),
        on=["stock_id", "accper"], how="left",
    )
    ex_events = ex[["stock_id", "ann_date", "express_np", "express_yoy", "express_fc_mid"]].rename(
        columns={"ann_date": "express_ann_ts"}
    )
    daily = asof_attach(
        ex_events, "express_ann_ts",
        ("express_ann_ts", "express_np", "express_yoy", "express_fc_mid"),
    )

    # F103: holder count (ann_date / end_date; keep latest end_date per ann_date)
    hd = load_monthly("stk_holdernumber")
    hd["stock_id"] = hd["ts_code"].str[:6].str.zfill(6)
    hd["ann_date"] = pd.to_datetime(hd["ann_date"], errors="coerce")
    hd["end_date"] = pd.to_datetime(hd["end_date"], errors="coerce")
    hd = hd.dropna(subset=["ann_date", "end_date"])
    hd["holder_num"] = pd.to_numeric(hd["holder_num"], errors="coerce")
    hd = hd.dropna(subset=["holder_num"])
    hd = hd.sort_values(["stock_id", "ann_date", "end_date"]).drop_duplicates(
        ["stock_id", "ann_date"], keep="last"
    )
    hd = hd.sort_values(["stock_id", "end_date"])
    hd["holder_num_prev"] = hd.groupby("stock_id")["holder_num"].shift(1)
    hd_events = hd[["stock_id", "ann_date", "holder_num", "holder_num_prev"]].rename(
        columns={"ann_date": "holder_ann_ts"}
    )
    daily = asof_attach(
        hd_events, "holder_ann_ts",
        ("holder_ann_ts", "holder_num", "holder_num_prev"),
    )

    # F104: unlock pressure — announced unlocks with float_date in (t, t+60d].
    sf = load_monthly("share_float")
    sf["stock_id"] = sf["ts_code"].str[:6].str.zfill(6)
    sf["ann_date"] = pd.to_datetime(sf["ann_date"], errors="coerce")
    sf["float_date"] = pd.to_datetime(sf["float_date"], errors="coerce")
    sf = sf.dropna(subset=["ann_date", "float_date"])
    sf["float_share"] = pd.to_numeric(sf["float_share"], errors="coerce").fillna(0.0)
    sf = sf.groupby(["stock_id", "ann_date", "float_date"], as_index=False)["float_share"].sum()

    daily = daily.sort_values(["stock_id", "time"]).reset_index(drop=True)
    sf_by_stock = {
        sid: grp for sid, grp in sf.groupby("stock_id", sort=False)
    }
    diff = np.zeros(len(daily), dtype=np.float64)
    for stock_id, g in daily.groupby("stock_id", sort=False):
        dates = pd.to_datetime(g["time"]).to_numpy(dtype="datetime64[us]")
        ev = sf_by_stock.get(stock_id)
        if ev is None or ev.empty:
            continue
        for _, row in ev.iterrows():
            start = np.datetime64(
                max(row["ann_date"], row["float_date"] - pd.Timedelta(days=60)), "us",
            )
            end = np.datetime64(row["float_date"] - pd.Timedelta(days=1), "us")
            i0 = int(np.searchsorted(dates, start, side="left"))
            i1 = int(np.searchsorted(dates, end, side="right"))
            if i0 < i1:
                diff[g.index[i0]] += row["float_share"]
                if i1 < len(g):
                    diff[g.index[i1]] -= row["float_share"]
    daily = daily.copy()
    daily["unlock_share_60d"] = 0.0
    for stock_id, g in daily.groupby("stock_id", sort=False):
        daily.loc[g.index, "unlock_share_60d"] = np.cumsum(diff[g.index])
    return daily


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true",
                        help="build only 2012Q1 into dataset/processed/v2/_smoke")
    parser.add_argument("--start", default="2012-01-01")
    parser.add_argument("--end", default="",
                        help="inclusive end date YYYY-MM-DD (default: latest data)")
    parser.add_argument("--out-dir", default=None,
                        help="output directory (default: dataset/processed/v2); "
                             "use a new directory for a rebuild so the existing "
                             "panels are never overwritten")
    args = parser.parse_args()

    global OUT
    if args.out_dir:
        OUT = Path(args.out_dir)
    if args.smoke:
        args.start, args.end = "2012-01-01", "2012-03-31"
        OUT = V2 / "_smoke"
        years = {"2012"}
    else:
        years = None

    for name in ("unified_daily_panel.parquet", "financial_quarterly_panel.parquet",
                 "base_panel_audit.json"):
        guard_write(OUT / name, purpose="base panel output")
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Step 1/4: daily master ({START_DATE} ~ today)...", flush=True)
    daily = build_daily_master(years)
    if args.start:
        daily = daily[daily["time"] >= pd.Timestamp(args.start)]
    if args.end:
        daily = daily[daily["time"] <= pd.Timestamp(args.end)]
    print(f"  daily rows: {len(daily):,}", flush=True)

    print("Step 2/4: listing / is_st / universe / industry PIT...", flush=True)
    daily = merge_listing_info(daily)
    daily = merge_is_st(daily)
    daily = merge_universe_pit(daily)
    daily = merge_industry_pit(daily)
    print("Step 2.4/4: forecast / express / holder / unlock PIT events...", flush=True)
    daily = merge_event_pit(daily)
    print(f"  daily cols now: {len(daily.columns)}", flush=True)

    # Pre-listing / post-delisting filter.
    listed = daily["time"] >= daily["list_date"].fillna(pd.Timestamp.min)
    not_delisted = daily["delist_date"].isna() | (
        daily["time"] <= daily["delist_date"]
    )
    n_pre = int((~listed).sum())
    n_post = int((~not_delisted).sum())
    daily = daily[listed & not_delisted].copy()
    print(f"  dropped pre-listing: {n_pre:,}, post-delisting: {n_post:,}", flush=True)

    print("Step 2.5/4: market VW return (mkt_ret_vw)...", flush=True)
    daily = add_market_return(daily)

    print("Step 3/4: financial quarterly panel + forward fill...", flush=True)
    financial = build_financial_quarterly()
    print(f"  financial quarterly rows: {len(financial):,}", flush=True)

    config = BasePanelConfig(
        start_date=args.start,
        end_date=args.end,
        output_dir=OUT,
        unified_panel_name="unified_daily_panel.parquet",
        financial_panel_name="financial_quarterly_panel.parquet",
        audit_name="base_panel_audit.json",
    )
    panel = forward_fill_financial_to_daily(daily, financial, config)

    print("Step 4/4: audit + save...", flush=True)
    audit = run_base_panel_checks(panel, financial, config)
    panel.to_parquet(OUT / "unified_daily_panel.parquet", index=False)
    financial.to_parquet(OUT / "financial_quarterly_panel.parquet", index=False)
    (OUT / "base_panel_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2, default=str))
    print(f"Saved v2 base under {OUT}")


if __name__ == "__main__":
    main()
