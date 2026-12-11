"""Run the actual ledger CLI on synthetic tables with a memory-backed Parquet adapter.

In the original checkout, use --legacy --baseline /tmp/ledger.pkl. In the
refactored checkout, omit --legacy and reuse the baseline. Pass the same
--config-template from the refactored checkout to both runs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from benchmark_refactor import FIXTURES, LEGS, WEIGHTS, frames
from scripts.evaluation import live_portfolio


def replay(template: Path, legacy: bool) -> dict[str, pd.DataFrame]:
    frame, dates, _ = frames()
    frame = frame.loc[frame["time"].le(dates[16])]

    with tempfile.TemporaryDirectory(dir=FIXTURES) as work:
        root = Path(work)
        tables = {}

        def add(path, table):
            path.touch()
            tables[path] = table

        for leg in LEGS:
            add(root / f"predictions_live_{leg}.parquet",
                frame[["time", "stock_id", leg]].rename(columns={leg: "y_pred"}))
        add(root / "predictions_live_dlin_price52.parquet",
            frame[["time", "stock_id", "y_true"]].rename(columns={"y_true": "y_pred"}))
        prices = root / "prices.parquet"
        price_cols = ["time", "stock_id", "close", "pre_close", "up_limit", "down_limit", "is_paused"]
        add(prices, frame.loc[frame["time"].ge(dates[11]), price_cols])
        output = root / "ledger"
        config = json.loads(template.read_text(encoding="utf-8"))
        config.update(
            exp_dir=str(root), price_path=str(prices), live_store_root=None,
            start=str(dates[11].date()), dividend_path=None,
        )
        for account in config["accounts"].values():
            account.update(models=list(LEGS), leg_weights=WEIGHTS, output_dir=str(output),
                           buffer_exit_n=65)
        config_path = root / "strategy-fixture.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")

        def synthetic_read(path, columns=None):
            table = tables[Path(path)]
            return table.copy() if columns is None else table[columns].copy()

        def synthetic_write(table, path, **kwargs):
            path = Path(path)
            path.touch()
            tables[path.with_suffix("")] = table.copy()

        argv = ["live_portfolio", "--strategy", "pro", "--models", "quad"]
        if legacy:
            argv += ["--start", config["start"], "--exp-dir", str(root),
                     "--price-path", str(prices), "--output-dir", str(output)]
        with (
            patch.dict(os.environ, {"JULONG_STRATEGY_CONFIG": str(config_path)}),
            patch.object(sys, "argv", argv),
            patch("pandas.read_parquet", side_effect=synthetic_read),
            patch.object(pd.DataFrame, "to_parquet", synthetic_write),
        ):
            live_portfolio.main()
        return {path.name: table for path, table in tables.items() if path.parent == output}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--config-template", type=Path,
                        default=Path("configs/strategy.example.json"))
    parser.add_argument("--legacy", action="store_true")
    args = parser.parse_args()
    tables = replay(args.config_template, args.legacy)
    account = tables["real_account_ew5d.parquet"]
    trades = tables["real_trades_ew5d.parquet"]
    print("Daily NAV:", account["nav"].to_list())
    print(f"Trades: {len(trades)}, fees: {account['fees'].sum():.2f}")
    if args.legacy:
        pd.to_pickle(tables, args.baseline)
        return
    expected = pd.read_pickle(args.baseline)
    assert tables.keys() == expected.keys()
    for name, table in tables.items():
        pd.testing.assert_frame_equal(expected[name], table, check_exact=True)
    print(f"Exact parity across {len(expected)} ledger tables.")


if __name__ == "__main__":
    main()
