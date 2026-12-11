"""Configuration diagnostics and the live CLI override contract."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from scripts.evaluation import live_portfolio
from src.config.strategy_config import load_live_strategy

ROOT = Path(__file__).resolve().parents[1]


class LiveStrategyConfigTests(unittest.TestCase):
    def setUp(self):
        fixtures = ROOT / "tests" / "fixtures"
        tmp = tempfile.TemporaryDirectory(dir=fixtures)
        self.addCleanup(tmp.cleanup)
        self.config_path = Path(tmp.name) / "strategy-fixture.json"
        self.config = json.loads((ROOT / "configs/strategy.example.json").read_text(encoding="utf-8"))

    def write_config(self):
        self.config_path.write_text(json.dumps(self.config), encoding="utf-8")

    def test_missing_account_key_identifies_path_key_and_type(self):
        del self.config["accounts"]["JLQ-4.1-Pro"]["buffer_exit_n"]
        self.write_config()
        with self.assertRaises(ValueError) as raised:
            load_live_strategy(self.config_path)
        message = str(raised.exception)
        self.assertIn(str(self.config_path), message)
        self.assertIn("accounts.JLQ-4.1-Pro.buffer_exit_n", message)
        self.assertIn("expected int; missing key", message)

    def test_ledger_reads_config_and_preserves_explicit_zero_override(self):
        self.config["costs"]["commission_rate"] = 0.0007
        self.config["accounts"]["JLQ-4.1-Pro"]["buffer_exit_n"] = 87
        self.config["veto"]["enabled"] = False
        self.write_config()
        result = {
            "daily_account": pd.DataFrame(
                {"nav": [1.0], "equity": [200_000.0], "n_positions": [0]},
                index=pd.to_datetime(["2026-07-20"]),
            ),
            "summary": {"total_friction_cost": 0.0},
        }
        with (
            patch.dict(os.environ, {"JULONG_STRATEGY_CONFIG": str(self.config_path)}),
            patch.object(sys, "argv", ["live_portfolio", "--strategy", "pro",
                                       "--min-commission", "0"]),
            patch.object(live_portfolio, "build_ledger", return_value=result) as build,
        ):
            live_portfolio.main()
        args, kwargs = build.call_args
        self.assertEqual(args[7:9], (0.0007, 0.0))
        self.assertEqual(kwargs["buffer_exit_n"], 87)
        self.assertEqual(kwargs["models"], tuple(self.config["accounts"]["JLQ-4.1-Pro"]["models"]))
        self.assertIsNone(kwargs["veto_path"])

    def test_models_alias_is_rejected(self):
        self.write_config()
        with (
            patch.dict(os.environ, {"JULONG_STRATEGY_CONFIG": str(self.config_path)}),
            patch.object(sys, "argv", ["live_portfolio", "--strategy", "pro",
                                       "--models", "trio"]),
            patch.object(live_portfolio, "build_ledger") as build,
        ):
            with self.assertRaises(SystemExit) as raised:
                live_portfolio.main()
        self.assertEqual(raised.exception.code, 2)
        build.assert_not_called()

    def test_explicit_zero_buffer_exit_overrides_config(self):
        self.config["accounts"]["JLQ-4.1-Pro"]["buffer_exit_n"] = 87
        self.write_config()
        result = {
            "daily_account": pd.DataFrame(
                {"nav": [1.0], "equity": [200_000.0], "n_positions": [0]},
                index=pd.to_datetime(["2026-07-20"]),
            ),
            "summary": {"total_friction_cost": 0.0},
        }
        with (
            patch.dict(os.environ, {"JULONG_STRATEGY_CONFIG": str(self.config_path)}),
            patch.object(sys, "argv", ["live_portfolio", "--strategy", "pro",
                                       "--buffer-exit-n", "0"]),
            patch.object(live_portfolio, "build_ledger", return_value=result) as build,
        ):
            live_portfolio.main()
        self.assertEqual(build.call_args.kwargs["buffer_exit_n"], 0)
