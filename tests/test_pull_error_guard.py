"""The pull-error guard must report only the lines THIS pull appended.

Regression test for the 2026-09-14 misdiagnosis: the guard printed the last five
lines of an append-only error log, so two old failures (20260813 / 20260824, both
later re-pulled successfully) showed up as if they had just happened.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.dataset.daily_update import (  # noqa: E402
    _check_pull_errors,
    _error_log_snapshot,
    _interfaces_for,
)


def _write_log(root: Path, iface: str, lines: list[str]) -> Path:
    path = root / f"{iface}.errors.txt"
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return path


OLD = ["20260813\tempty/partial response: 0 rows",
       "20260824\tempty/partial response: 0 rows"]
NEW = ["20260914\tempty/partial response: 0 rows"]


def test_snapshot_counts_existing_lines(tmp_path) -> None:
    _write_log(tmp_path, "daily", OLD)
    assert _error_log_snapshot(tmp_path, ["daily"]) == {"daily": 2}
    assert _error_log_snapshot(tmp_path, ["daily_basic"]) == {"daily_basic": 0}


def test_guard_reports_only_the_lines_appended_by_this_pull(tmp_path) -> None:
    _write_log(tmp_path, "daily", OLD)
    snapshot = _error_log_snapshot(tmp_path, ["daily"])
    # this pull appends one more failure
    with (tmp_path / "daily.errors.txt").open("a", encoding="utf-8") as fh:
        fh.write(NEW[0] + "\n")

    with pytest.raises(RuntimeError) as excinfo:
        _check_pull_errors(tmp_path, ["daily"], since=0.0, snapshot=snapshot)
    message = str(excinfo.value)
    assert "1 error line(s) appended during this pull" in message
    assert "20260914" in message
    # the historically recovered dates must NOT be presented as current failures
    assert "20260813" not in message
    assert "20260824" not in message
    assert "2 older line(s)" in message


def test_guard_without_a_snapshot_still_fires(tmp_path) -> None:
    """The mtime trigger is unchanged: no snapshot must never mean 'no check'."""
    _write_log(tmp_path, "daily", NEW)
    with pytest.raises(RuntimeError, match="appended during this pull"):
        _check_pull_errors(tmp_path, ["daily"], since=0.0)


def test_guard_is_silent_when_the_log_was_not_touched(tmp_path) -> None:
    path = _write_log(tmp_path, "daily", OLD + NEW)
    import os

    os.utime(path, (1_600_000_000, 1_600_000_000))
    _check_pull_errors(tmp_path, ["daily"], since=1_700_000_000.0, snapshot={})


def test_interfaces_for_includes_events_only_when_weekly() -> None:
    plain = _interfaces_for(weekly=False)
    assert "daily" in plain
    weekly = _interfaces_for(weekly=True)
    assert set(plain) < set(weekly)
    assert "income" in weekly
    assert "forecast" in weekly
