"""Monitoring can start before the full 20-session window is available."""
import unittest

import numpy as np
import pandas as pd

from scripts.evaluation.account_monitor import _benchmark_summary


class AccountMonitorTests(unittest.TestCase):
    def test_retains_available_metrics_for_short_or_disjoint_histories(self):
        dates = pd.bdate_range("2026-01-01", periods=4)
        nav = pd.Series([1.0, 1.01, 1.02, 1.04], index=dates)
        benchmark = pd.Series([0.0, 0.01, -0.01], index=dates[1:])
        bench_nav, bench_dd, excess = _benchmark_summary(nav, benchmark)
        self.assertAlmostEqual(bench_nav, 1.01 * 0.99)
        self.assertAlmostEqual(bench_dd, -0.01)
        self.assertTrue(np.isnan(excess))

        shifted = benchmark.set_axis(pd.bdate_range("2026-02-01", periods=3))
        self.assertTrue(np.isnan(_benchmark_summary(nav, shifted)).all())
