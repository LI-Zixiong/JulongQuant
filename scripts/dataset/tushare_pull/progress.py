"""Show pull progress across all interfaces (read progress.json + parquet)."""
from __future__ import annotations

from src.config.paths import RAW_TUSHARE

import json
from pathlib import Path

RAW = RAW_TUSHARE


def main() -> None:
    by_date = ["daily", "adj_factor", "daily_basic", "stk_limit"]
    by_stock = ["income", "balancesheet", "cashflow", "namechange", "dividend",
                "forecast", "express", "stk_holdernumber", "share_float",
                "pledge_stat"]
    misc = ["stock_basic", "index_daily", "disclosure_date", "index_classify",
            "index_weight", "index_member"]

    print("=== by_date (target ~3500 trade dates) ===", flush=True)
    for name in by_date:
        _show(name, "dates")

    print("\n=== by_stock (target ~5878 stocks) ===", flush=True)
    for name in by_stock:
        _show(name, "stocks")

    print("\n=== misc ===", flush=True)
    for name in misc:
        _show(name, None)


def _show(name: str, key: str | None) -> None:
    p = RAW / f"{name}.progress.json"
    done = 0
    if p.exists():
        data = json.loads(p.read_text(encoding="utf-8"))
        if key:
            v = data.get(key, {})
            done = len(v) if isinstance(v, (dict, list)) else 0
        else:
            done = len(data.get("done", []))
    d = RAW / name
    files = len(list(d.glob("*.parquet"))) if d.exists() else 0
    print(f"  {name:<22s} done={done}  month_files={files}", flush=True)


if __name__ == "__main__":
    main()
