"""Test-isolation verification, with a determinism control.

A three-fold loop does not by itself prove that the training/selection path can
never see test data.  This check makes it behavioural, and separates two things
that must not be confused:

  1. **thread noise** -- how much two *identical* runs differ when LightGBM is
     allowed all cores.  Without this control, a difference between the sealed
     and normal runs cannot be attributed to anything.
  2. **isolation** -- with single-threaded, bit-reproducible training, a run with
     the pre-registered test window and a run with a **zero-width** test window
     must produce byte-identical valid artifacts.

This is the evidence behind the sealed-test (option A) training protocol: if
sealing test changes nothing on the valid/training side, then withholding test
until the analysis protocol is frozen costs no information.

Runs (reduced scale: lightgbm, 200 trees, one scan point, fold W1):

    base_A       n_jobs=1  normal test        determinism + isolation reference
    base_A_rep   n_jobs=1  normal test        determinism control
    sealed_B     n_jobs=1  zero-width test    isolation target
    thr_A1       all cores normal test        thread-noise reference
    thr_A2       all cores normal test        thread-noise control

    python -m scripts.check.check_test_isolation

Promoted 2026-09-13 from ``temp/dynamic_ic/v3/stage2_isolation_check.py``, whose
output is recorded in ``mds/DYNAMIC_IC_V3_STAGE2.md`` section 3.
"""
from __future__ import annotations


import hashlib
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.config.paths import checks_dir
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))



from scripts.experiment.run_walkforward import (  # noqa: E402
    ARMS,
    PANEL,
    build_window_config,
    load_101_factors,
)
from src.experiment.runner import run_experiment

OUT = checks_dir("test_isolation")
ARM_NAME = "L101-G"
WINDOW = "W1"
SEED = 140503


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(tag: str, *, sealed: bool, single_thread: bool) -> Path:
    out_root = OUT / tag
    if out_root.exists():
        shutil.rmtree(out_root)
    factors = load_101_factors(PANEL)
    cfg = build_window_config(
        ARM_NAME, SEED, WINDOW, factors=factors, panel_path=PANEL,
        out_root=str(out_root), sealed_test=sealed, smoke=True,
    )
    params = {k: dict(v) for k, v in (cfg.model_params or {}).items()}
    params["lightgbm"]["n_estimators"] = 200
    if single_thread:
        params["lightgbm"]["n_jobs"] = 1
    cfg = replace(cfg, model_params=params, n_scan_min=200, n_scan_step=200)
    print(f"\n{'=' * 74}\n[{tag}] sealed={sealed} single_thread={single_thread}"
          f"\n{'=' * 74}", flush=True)
    run_experiment(cfg)
    return Path(cfg.output_dir)


def _load(d: Path, name: str) -> pd.DataFrame:
    return pd.read_parquet(d / name)


def _model_sha(d: Path) -> str:
    p = d / "models" / "lightgbm" / "LightGBMReturnRegressor.txt"
    return _sha(p) if p.exists() else "missing"


def _max_pred_diff(a: Path, b: Path) -> float:
    fa = _load(a, "predictions_valid_lightgbm.parquet")
    fb = _load(b, "predictions_valid_lightgbm.parquet")
    return float(np.max(np.abs(fa["y_pred"].to_numpy() - fb["y_pred"].to_numpy())))


def _valid_side_equal(a: Path, b: Path) -> tuple[bool, list[str]]:
    da = pd.read_csv(a / "model_comparison.csv")
    db = pd.read_csv(b / "model_comparison.csv")
    side = (
        "model", "model_family", "train_rmse", "best_icir", "best_icir_epoch",
        "best_rmse_epoch", "best_n", "total_n",
    )
    cols = [c for c in da.columns
            if c in db.columns and (c.startswith("valid_") or c in side)]
    return all(da[c].equals(db[c]) for c in cols), cols


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"arm={ARM_NAME} model={ARMS[ARM_NAME]['model']} fold={WINDOW} seed={SEED}")

    base_a = _run("base_A", sealed=False, single_thread=True)
    base_rep = _run("base_A_rep", sealed=False, single_thread=True)
    sealed_b = _run("sealed_B", sealed=True, single_thread=True)
    thr_a1 = _run("thr_A1", sealed=False, single_thread=False)
    thr_a2 = _run("thr_A2", sealed=False, single_thread=False)

    checks: dict[str, bool] = {}
    details: dict[str, object] = {}

    # 1. determinism control (single thread): the comparison must be exact,
    #    otherwise the isolation result below would be uninterpretable.
    det_pred = _max_pred_diff(base_a, base_rep)
    det_model = _model_sha(base_a) == _model_sha(base_rep)
    checks["single_thread_is_bit_reproducible"] = det_pred == 0.0 and det_model
    details["determinism_control"] = {
        "max_abs_y_pred_diff": det_pred, "model_identical": det_model,
    }

    # 2. isolation: test rows exist in A, none in B, and every valid artifact is
    #    byte-identical.
    a_test = base_a / "predictions_test_lightgbm.parquet"
    b_test = sealed_b / "predictions_test_lightgbm.parquet"
    rows_a = int(len(_load(base_a, "predictions_test_lightgbm.parquet"))) if a_test.exists() else 0
    rows_b = int(len(_load(sealed_b, "predictions_test_lightgbm.parquet"))) if b_test.exists() else 0
    checks["A_test_has_rows"] = rows_a > 0
    checks["B_test_has_zero_rows"] = rows_b == 0
    details["test_rows"] = {"A": rows_a, "B": rows_b}

    iso_pred = _max_pred_diff(base_a, sealed_b)
    iso_model = _model_sha(base_a) == _model_sha(sealed_b)
    checks["valid_predictions_identical"] = iso_pred == 0.0
    checks["fitted_model_identical"] = iso_model
    checks["n_scan_identical"] = (
        pd.read_csv(base_a / "n_scan_lightgbm.csv")
        .equals(pd.read_csv(sealed_b / "n_scan_lightgbm.csv"))
    )
    side_ok, cols = _valid_side_equal(base_a, sealed_b)
    checks["valid_side_columns_identical"] = side_ok
    details["isolation"] = {
        "max_abs_y_pred_diff": iso_pred, "model_identical": iso_model,
        "valid_side_columns": len(cols),
    }

    # 3. thread noise (all cores, identical config): reported, not gated.
    thr_pred = _max_pred_diff(thr_a1, thr_a2)
    thr_model = _model_sha(thr_a1) == _model_sha(thr_a2)
    side_ok_thr, _ = _valid_side_equal(thr_a1, thr_a2)
    details["thread_noise"] = {
        "max_abs_y_pred_diff": thr_pred,
        "model_byte_identical": thr_model,
        "valid_side_metrics_identical": side_ok_thr,
    }

    print("\n" + "=" * 74)
    print("checks")
    print("=" * 74)
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print("\n" + json.dumps(details, ensure_ascii=False, indent=2))

    (OUT / "isolation_result.json").write_text(
        json.dumps({"checks": checks, "details": details}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nsaved: {OUT / 'isolation_result.json'}")
    if not all(checks.values()):
        raise SystemExit("test-isolation verification FAILED")


if __name__ == "__main__":
    main()
