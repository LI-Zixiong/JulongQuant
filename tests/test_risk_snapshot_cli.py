"""risk_snapshot must expose a real CLI: --help prints and exits without doing IO."""
from __future__ import annotations

import unittest
from unittest.mock import patch

from scripts.evaluation import risk_snapshot


class RiskSnapshotCliTests(unittest.TestCase):
    def test_help_exits_before_loading_data(self):
        with patch.object(risk_snapshot, "load_live_strategy") as load:
            with self.assertRaises(SystemExit) as raised:
                risk_snapshot.main(["--help"])
        self.assertEqual(raised.exception.code, 0)
        load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
