"""滚动 250 日 FF5 风险快照：α、t、风格载荷、规模分位。

用途: python -m scripts.evaluation.risk_snapshot
输出: reports/monitor/risk_snapshot.csv（按 (date, account) 追加去重）

口径: 账户日收益 vs 收盘-收盘 FF5（ff5_factors_v2_close.parquet），
Newey-West 标准误，窗口 = 最近 250 个共同交易日。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

from src.utils.stats import newey_west_se

ROOT = Path(__file__).resolve().parents[2]
FF5 = ROOT / "dataset/processed/v2/ff5_factors_v2_close.parquet"
ACCOUNTS = {
    "JLQ-4.1-Flash": ROOT / "reports/strategy_v1/jlq4_flash",
    "JLQ-4.1-Pro": ROOT / "reports/strategy_v1/jlq4_pro",
}
OUT = ROOT / "reports/monitor/risk_snapshot.csv"
WINDOW = 250
COLS = ["MKT", "SMB", "HML", "RMW", "CMA"]


def regress(y: np.ndarray, X: np.ndarray) -> dict[str, float]:
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    se = np.array([max(s, 1e-12) for s in newey_west_se(X, y, beta)])
    t = beta / se
    resid = y - X @ beta
    r2 = 1 - resid.var() / y.var()
    out = {"alpha_ann_pct": beta[0] * 252 * 100, "alpha_t": t[0], "r2": r2}
    for i, c in enumerate(COLS, start=1):
        out[c] = beta[i]
        out[f"{c}_t"] = t[i]
    return out


def main() -> None:
    ff5 = pd.read_parquet(FF5)
    ff5.index = pd.to_datetime(ff5.index)
    rows = []
    for name, d in ACCOUNTS.items():
        acc = pd.read_parquet(d / "real_account_ew5d.parquet")
        acc["date"] = pd.to_datetime(acc["date"])
        ret = acc.set_index("date")["nav"].pct_change().dropna()
        j = pd.concat([ret.rename("ret"), ff5[COLS]], axis=1).dropna().tail(WINDOW)
        if len(j) < 60:
            print(f"[warn] {name}: only {len(j)} overlapping days, skipped")
            continue
        X = np.column_stack([np.ones(len(j)), j[COLS].values])
        res = regress(j["ret"].values, X)
        row = {
            "date": j.index[-1].date(),
            "account": name,
            "window": len(j),
            "start": j.index[0].date(),
            "alpha_ann_pct": round(res["alpha_ann_pct"], 2),
            "alpha_t": round(res["alpha_t"], 2),
            "r2": round(res["r2"], 3),
        }
        for c in COLS:
            row[c] = round(res[c], 3)
            row[f"{c}_t"] = round(res[f"{c}_t"], 2)
        mkt_p = 2 * st.t.sf(abs(res["alpha_t"]), len(j) - X.shape[1])
        row["alpha_p"] = round(float(mkt_p), 4)
        rows.append(row)
    if not rows:
        return
    new = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=new.columns)
    merged = pd.concat([old, new]).drop_duplicates(subset=["date", "account"], keep="last")
    merged.sort_values(["date", "account"]).to_csv(OUT, index=False)
    print(new.to_string(index=False))


if __name__ == "__main__":
    main()
