"""Contracts for the sealed-test (option A) training and opening machinery.

The research protocol is: train all 36 cells with a **zero-width** test window,
freeze the analysis protocol, then open test once from the saved checkpoints.
Two things must therefore be structurally true, not merely intended:

1. ``build_window_config(sealed_test=True)`` removes only the test window.  Train
   and valid boundaries must be untouched, otherwise the sealed run is not the
   same experiment.
2. ``open_test_from_checkpoint`` is for torch models only and defaults to
   ``None``, so the original non-sealed path is unchanged for every existing
   caller.

The behavioural half of the isolation claim (sealed vs normal produce
bit-identical valid artifacts) is measured on real data by
``scripts/check/check_test_isolation.py``; a unit test cannot establish it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.experiment.run_walkforward import (  # noqa: E402
    WINDOWS,
    _cell_state,
    _find_checkpoint,
    _find_tabular_checkpoint,
    _find_torch_checkpoint,
    _resume_filter,
    _stitch_oos,
    build_window_config,
    load_101_factors,
    resolve_scan_top,
    scan_grid,
)
from src.experiment.config import ExperimentConfig  # noqa: E402


@pytest.fixture(scope="module")
def factors() -> tuple[str, ...]:
    return load_101_factors()


@pytest.mark.parametrize("fold", ["W1", "W2", "W3"])
def test_sealed_test_only_changes_the_test_window(factors, fold) -> None:
    normal = build_window_config("D101-G", 140503, fold, factors=factors)
    sealed = build_window_config("D101-G", 140503, fold, factors=factors,
                                 sealed_test=True)

    n = normal.date_boundaries
    s = sealed.date_boundaries

    assert n[:4] == s[:4], "sealed test must not move the train/valid boundaries"
    assert n[4] == s[4], "the test window must keep its start date"
    assert s[4] == s[5], "sealed test must be a zero-width (empty) half-open window"
    assert s[5] < n[5]
    assert n[5] == WINDOWS[fold]["test"][1]


def test_sealed_and_normal_agree_on_everything_except_the_test_window(factors) -> None:
    normal = build_window_config("L101-G", 20240115, "W2", factors=factors)
    sealed = build_window_config("L101-G", 20240115, "W2", factors=factors,
                                 sealed_test=True)
    for name in normal.__dataclass_fields__:
        if name in {"date_boundaries", "output_dir", "report_path"}:
            continue
        assert getattr(normal, name) == getattr(sealed, name), (
            f"sealing test changed {name}")


def test_open_test_from_checkpoint_defaults_to_the_untouched_path() -> None:
    assert ExperimentConfig().open_test_from_checkpoint is None


def test_open_test_from_checkpoint_accepts_both_families() -> None:
    """Torch and tree cells are both openable, each from its own artifact."""
    torch_cfg = ExperimentConfig(
        model_names=("dlinear",),
        open_test_from_checkpoint="some/DLinearPanelRegressor_best_composite.pt",
    )
    assert torch_cfg.open_test_from_checkpoint.endswith(".pt")

    tree_cfg = ExperimentConfig(
        model_names=("lightgbm",),
        open_test_from_checkpoint="some/LightGBMReturnRegressor_best1200.txt",
    )
    assert tree_cfg.open_test_from_checkpoint.endswith(".txt")


def test_open_test_from_checkpoint_rejects_an_empty_path() -> None:
    with pytest.raises(ValueError, match="non-empty artifact path"):
        ExperimentConfig(model_names=("dlinear",), open_test_from_checkpoint="  ")


TREE_BARE = "LightGBMReturnRegressor.txt"
TREE_TRUNC = "LightGBMReturnRegressor_best1200.txt"


def test_tabular_checkpoint_is_the_truncated_booster(tmp_path) -> None:
    """The bare .txt is the full-tree audit asset, not what predictions used."""
    model_dir = tmp_path / "models" / "lightgbm"
    model_dir.mkdir(parents=True)
    (model_dir / TREE_BARE).write_bytes(b"x")
    (model_dir / TREE_TRUNC).write_bytes(b"x")

    chosen = _find_tabular_checkpoint(tmp_path, "lightgbm")
    assert chosen.name == TREE_TRUNC
    assert _find_checkpoint(tmp_path, "lightgbm").name == TREE_TRUNC
    # A torch arm reading the same directory must fail, not silently pick a .txt.
    with pytest.raises(FileNotFoundError):
        _find_checkpoint(tmp_path, "dlinear")


def test_tabular_checkpoint_fails_loudly_without_a_truncated_booster(tmp_path) -> None:
    model_dir = tmp_path / "models" / "lightgbm"
    model_dir.mkdir(parents=True)
    (model_dir / TREE_BARE).write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match="truncated booster"):
        _find_tabular_checkpoint(tmp_path, "lightgbm")


def _touch_model_dir(root: Path, names: list[str]) -> Path:
    model_dir = root / "models" / "dlinear"
    model_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        (model_dir / name).write_bytes(b"x")
    return model_dir


BARE = "DLinearPanelRegressor.pt"
COMPOSITE = "DLinearPanelRegressor_best_composite.pt"
ICIR = "DLinearPanelRegressor_best_icir.pt"
EPOCH = "DLinearPanelRegressor_epoch32.pt"


def test_checkpoint_selection_mirrors_the_trainer(tmp_path) -> None:
    """``train_torch`` reloads composite > icir > bare; opening must match.

    Getting this wrong is not cosmetic: on a real cell the bare file was a
    different epoch from the selected one and moved valid predictions by 1.3e-02.
    """
    _touch_model_dir(tmp_path, [BARE, COMPOSITE, ICIR, EPOCH])
    assert _find_torch_checkpoint(tmp_path, "dlinear").name == COMPOSITE

    (tmp_path / "models" / "dlinear" / COMPOSITE).unlink()
    assert _find_torch_checkpoint(tmp_path, "dlinear").name == ICIR

    (tmp_path / "models" / "dlinear" / ICIR).unlink()
    assert _find_torch_checkpoint(tmp_path, "dlinear").name == BARE


def test_checkpoint_selection_ignores_per_epoch_files(tmp_path) -> None:
    _touch_model_dir(tmp_path, [BARE, EPOCH])
    assert _find_torch_checkpoint(tmp_path, "dlinear").name == BARE


def test_checkpoint_selection_fails_loudly_without_a_model(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="no saved model under"):
        _find_torch_checkpoint(tmp_path, "dlinear")


# ── --resume: never redo a finished cell, never touch a live one ──────────────


def _make_cell(root: Path, arm: str, fold: str, seed: int, finished: bool) -> Path:
    """Create the directory layout ``build_window_config`` would produce."""
    cell = root / arm / fold / f"seed{seed}"
    cell.mkdir(parents=True, exist_ok=True)
    (cell / "run_manifest.json").write_text(
        '{"finished_at": %s}' % ('"2026-09-14T01:41:38"' if finished else "null"),
        encoding="utf-8",
    )
    return cell


def _resume_args(root: Path, arm: str, fresh_seconds: int):
    from types import SimpleNamespace

    return SimpleNamespace(
        arm=arm, panel=None, out_root=str(root),
        sealed_test=True, smoke=False, resume_fresh_seconds=fresh_seconds,
        n_scan_min=None, n_scan_step=None, n_scan_max=None,
    )


def test_cell_state_distinguishes_the_three_states(tmp_path) -> None:
    missing = tmp_path / "D101-G" / "W1" / "seed140503"
    assert _cell_state(missing) == "missing"

    partial = _make_cell(tmp_path, "D101-G", "W2", 140503, finished=False)
    assert _cell_state(partial) == "partial"

    finished = _make_cell(tmp_path, "D101-G", "W1", 140503, finished=True)
    assert _cell_state(finished) == "finished"

    corrupt = tmp_path / "D101-G" / "W3" / "seed140503"
    corrupt.mkdir(parents=True)
    (corrupt / "run_manifest.json").write_text("{not json", encoding="utf-8")
    assert _cell_state(corrupt) == "partial"


def test_resume_skips_finished_cells_without_training(tmp_path, factors) -> None:
    _make_cell(tmp_path, "D101-G", "W1", 140503, finished=True)
    _make_cell(tmp_path, "D101-G", "W2", 140503, finished=True)
    _make_cell(tmp_path, "D101-G", "W3", 140503, finished=True)

    kept = _resume_filter(
        _resume_args(tmp_path, "D101-G", fresh_seconds=0), factors,
        [(140503, "W1"), (140503, "W2"), (140503, "W3")],
    )
    assert kept == []


def test_resume_reruns_a_missing_cell(tmp_path, factors) -> None:
    _make_cell(tmp_path, "D101-G", "W1", 140503, finished=True)
    kept = _resume_filter(
        _resume_args(tmp_path, "D101-G", fresh_seconds=0), factors,
        [(140503, "W1"), (140503, "W2")],
    )
    assert kept == [(140503, "W2")]


def test_resume_moves_a_stale_partial_cell_aside(tmp_path, factors) -> None:
    """A genuinely interrupted cell is renamed, never deleted, so it reruns clean."""
    cell = _make_cell(tmp_path, "D101-G", "W2", 140503, finished=False)
    (cell / "models").mkdir()
    (cell / "models" / "DLinearPanelRegressor_epoch7.pt").write_bytes(b"stale")
    # age it well past the freshness gate
    import os
    import time as _time

    old = _time.time() - 3600
    for p in cell.rglob("*"):
        os.utime(p, (old, old))
    os.utime(cell, (old, old))

    kept = _resume_filter(
        _resume_args(tmp_path, "D101-G", fresh_seconds=180), factors, [(140503, "W2")],
    )
    assert kept == [(140503, "W2")]
    assert not cell.exists(), "the partial cell must be moved out of the way"
    moved = list(cell.parent.glob("seed140503__partial_*"))
    assert len(moved) == 1
    assert (moved[0] / "models" / "DLinearPanelRegressor_epoch7.pt").exists()


def test_resume_refuses_to_move_a_cell_that_is_being_written(tmp_path, factors) -> None:
    """The dangerous case: another process is mid-fit in that very cell."""
    _make_cell(tmp_path, "D101-G", "W2", 140503, finished=False)
    with pytest.raises(SystemExit, match="REFUSING to touch"):
        _resume_filter(
            _resume_args(tmp_path, "D101-G", fresh_seconds=180), factors,
            [(140503, "W2")],
        )


# ── stitch: seed-aware, latest-fold-wins, arm-scoped filename, empty guard ────


def _write_test_preds(root, arm, fold, seed, dates, y_pred):
    cell = root / arm / fold / f"seed{seed}"
    cell.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "time": pd.to_datetime(dates),
        "stock_id": "000001",
        "y_pred": float(y_pred),
        "y_true": 0.0,
        "model_name": "dlinear",
    }).to_parquet(cell / "predictions_test_dlinear.parquet", index=False)


D1, D2, D3, D4 = ("2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04")
FOLDS2 = ["W1", "W2"]
SEEDS2 = [11, 22]


def _build_two_fold_root(root, *, empty=False):
    for seed in SEEDS2:
        offset = 0.0 if seed == 11 else 100.0
        for fold, dates, value in (("W1", (D1, D2, D3), 1.0),
                                   ("W2", (D2, D3, D4), 2.0)):
            if empty:
                cell = root / "D101-G" / fold / f"seed{seed}"
                cell.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({
                    "time": pd.to_datetime([]), "stock_id": [],
                    "y_pred": [], "y_true": [], "model_name": [],
                }).to_parquet(cell / "predictions_test_dlinear.parquet", index=False)
            else:
                _write_test_preds(root, "D101-G", fold, seed, dates, value + offset)


def test_stitch_keeps_each_seed_as_its_own_series(tmp_path) -> None:
    """The three seeds must NOT be collapsed into one mixed series.

    With the old dedup key (time, stock_id, model) ``keep="last"`` silently kept
    whichever seed came last, so the "stitched" NAV was a mix of seeds rather than
    any single one of them.
    """
    _build_two_fold_root(tmp_path)
    _stitch_oos(tmp_path, ["D101-G"], FOLDS2, SEEDS2)

    out = tmp_path / "stitched_oos_latest_D101-G.parquet"
    assert out.exists()
    df = pd.read_parquet(out)

    assert sorted(df["seed"].unique()) == SEEDS2, "seeds were collapsed"
    for seed, offset in ((11, 0.0), (22, 100.0)):
        sub = df[df["seed"] == seed]
        assert len(sub) == 4, f"seed {seed} should span all four dates"
        assert sorted(sub["time"].dt.strftime("%Y-%m-%d")) == [D1, D2, D3, D4]


def test_stitch_keeps_the_latest_fold_on_overlapping_dates(tmp_path) -> None:
    _build_two_fold_root(tmp_path)
    _stitch_oos(tmp_path, ["D101-G"], FOLDS2, SEEDS2)
    df = pd.read_parquet(tmp_path / "stitched_oos_latest_D101-G.parquet")

    for seed, offset in ((11, 0.0), (22, 100.0)):
        sub = df[df["seed"] == seed].set_index(
            df[df["seed"] == seed]["time"].dt.strftime("%Y-%m-%d"))
        assert sub.loc[D1, "y_pred"] == pytest.approx(1.0 + offset)   # W1 only
        assert sub.loc[D2, "y_pred"] == pytest.approx(2.0 + offset)   # W2 wins
        assert sub.loc[D3, "y_pred"] == pytest.approx(2.0 + offset)   # W2 wins
        assert sub.loc[D4, "y_pred"] == pytest.approx(2.0 + offset)   # W2 only
        assert sub.loc[D2, "fold"] == "W2"


def test_stitch_output_is_arm_scoped_so_two_arms_do_not_overwrite(tmp_path) -> None:
    _build_two_fold_root(tmp_path)
    _write_test_preds(tmp_path, "D101-N", "W1", 11, (D1,), 7.0)
    _stitch_oos(tmp_path, ["D101-G"], FOLDS2, SEEDS2)
    _stitch_oos(tmp_path, ["D101-N"], FOLDS2, SEEDS2)

    assert (tmp_path / "stitched_oos_latest_D101-G.parquet").exists()
    assert (tmp_path / "stitched_oos_latest_D101-N.parquet").exists()
    assert not (tmp_path / "stitched_oos_latest.parquet").exists()


def test_stitch_refuses_an_all_empty_root_and_writes_nothing(tmp_path) -> None:
    """Signature of a SEALED root: files exist but every test prediction is empty."""
    _build_two_fold_root(tmp_path, empty=True)
    _stitch_oos(tmp_path, ["D101-G"], FOLDS2, SEEDS2)
    assert not (tmp_path / "stitched_oos_latest_D101-G.parquet").exists()


# ── n-scan grid: torch arms have none; a cap must move the always-appended top ─


def test_scan_grid_is_empty_for_torch_arms(factors) -> None:
    cfg = build_window_config("D101-G", 140503, "W1", factors=factors)
    assert scan_grid(cfg) == []


def test_scan_grid_includes_n_estimators_and_honours_the_cap(factors) -> None:
    """``n_estimators`` is always appended, so only a cap can exclude it.

    This is why ``--n-scan-step`` alone can never scan "up to 1000" while the
    model still trains 3000 trees.
    """
    default = build_window_config("L101-G", 140503, "W1", factors=factors)
    grid = scan_grid(default)
    assert grid[-1] == resolve_scan_top(default) == 3000
    assert len(grid) == 28

    capped = build_window_config("L101-G", 140503, "W1", factors=factors,
                                 n_scan_min=200, n_scan_step=200, n_scan_max=1000)
    assert resolve_scan_top(capped) == 1000
    assert scan_grid(capped) == [200, 400, 600, 800, 1000]
    assert 3000 not in scan_grid(capped)


def test_scan_cap_above_n_estimators_is_a_no_op(factors) -> None:
    cfg = build_window_config("L101-G", 140503, "W1", factors=factors,
                              n_scan_max=99_999)
    assert resolve_scan_top(cfg) == 3000
