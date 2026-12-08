"""B5 acceptance: production artifacts cannot be overwritten by accident."""

import os
from pathlib import Path

import pytest

from src.config.paths import EVIDENCE, OUTPUT, V2
from src.config.write_guard import ALLOW_ENV_VAR, guard_write

EXISTING_PANEL = V2 / "factor_panel_106f_cur1500_static_20261124.parquet"


def test_new_dated_panel_is_allowed() -> None:
    target = V2 / "factor_panel_106f_cur1500_static_20270101.parquet"
    assert guard_write(target, purpose="test") == target




def test_production_experiment_dir_is_always_protected() -> None:
    target = OUTPUT / "experiment_888" / "models" / "dlinear" / "new.pt"
    with pytest.raises(PermissionError, match="experiment_888"):
        guard_write(target, purpose="test")


def test_live_generations_are_protected() -> None:
    target = Path("dataset/cache/live/generations/generation_00000064_x/staging")
    with pytest.raises(PermissionError):
        guard_write(target, purpose="test")






def test_temp_and_scratch_paths_are_allowed(tmp_path: Path) -> None:
    target = tmp_path / "scratch.parquet"
    assert guard_write(target) == target


def test_override_env_allows_and_announces(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(ALLOW_ENV_VAR, "1")
    target = OUTPUT / "experiment_888" / "models" / "dlinear" / "new.pt"
    assert guard_write(target, purpose="test") == target
    assert "[WRITE-GUARD] allowed protected write" in capsys.readouterr().out




def test_new_file_inside_existing_experiment_dir_is_allowed() -> None:
    target = OUTPUT / "experiment_001" / "notes_b5_probe.txt"
    assert guard_write(target, purpose="test") == target


def test_production_chain_is_allowed_to_refresh_its_own_outputs() -> None:
    from scripts.dataset import daily_update

    from src.config.write_guard import guard_write
    for name in ("financial_quarterly_panel.parquet", "predictions_live_dlin_new79.parquet"):
        guard_write(Path(name), purpose="daily update", allow=True)
    assert callable(daily_update.main)
