"""Measure the L101 arm's per-fit cost at production settings.

This is a **cost measurement**, not a matrix fit: nothing is written to the
experiment output tree and no result is recorded.  It exists because the 36-fit
budget cannot be updated honestly from the D101 measurement alone.

Times, on the real W1 train/valid frames with the 101f library:
  * one LightGBM fit at the production settings (3,000 trees)
  * one truncated-`n` valid evaluation (the unit of the n-tree scan)
  * therefore the scan overhead of one fit

    python -m scripts.check.check_lgbm_cost

Promoted 2026-09-13 from ``temp/dynamic_ic/v3/stage2_lgbm_cost.py``; the recorded
measurement is in ``mds/DYNAMIC_IC_V3_STAGE2.md`` section 4.4.
"""
from __future__ import annotations


import sys
import time
from pathlib import Path

import numpy as np

from src.config.paths import checks_dir
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))



from scripts.experiment.run_walkforward import (
    PANEL,
    build_window_config,
    load_101_factors,
)
from src.backtest.engine import TransactionCostConfig
from src.backtest.portfolio import PortfolioConfig
from src.data.dataset_builder import PanelDatasetBuilder
from src.experiment.data import prepare_experiment_data
from src.experiment.evaluation import evaluate_prediction_split
from src.experiment.model_factory import build_experiment_model, get_model_params
from src.experiment.runner import _get_total_trees, _tabular_predict_at_n

ARM = "L101-N"          # the gate adds nothing measurable to a LightGBM fit
SEED = 140503
WINDOW = "W1"

factors = load_101_factors(PANEL)
cfg = build_window_config(
    ARM, SEED, WINDOW, factors=factors, panel_path=PANEL,
    out_root=str(checks_dir("lgbm_cost") / "runs"),
)
n_features = len(factors)
print(f"features={n_features} "
      f"lgbm_params={get_model_params('lightgbm', cfg)}", flush=True)

t0 = time.perf_counter()
data = prepare_experiment_data(cfg)
print(f"[timing] prepare_experiment_data: {time.perf_counter() - t0:.1f} s", flush=True)

builder = PanelDatasetBuilder(
    feature_cols=factors, target_col=cfg.target_col, date_col=cfg.date_col,
    stock_col=cfg.stock_col, seq_len=1, meta_cols=list(cfg.meta_cols),
)
t0 = time.perf_counter()
train_data = builder.build_tabular_dataset(data.train_df)
valid_data = builder.build_tabular_dataset(data.valid_df)
print(f"[timing] build datasets (train {len(train_data.X):,} x {n_features}): "
      f"{time.perf_counter() - t0:.1f} s", flush=True)

model = build_experiment_model(
    model_name="lightgbm", seed=SEED, seq_len=1,
    n_features=n_features, config=cfg,
)
# Read the configured tree count: _get_total_trees() reports the *fitted*
# booster's iteration count, which is not meaningful before fit().
total_trees = int(cfg.model_params["lightgbm"]["n_estimators"])
t0 = time.perf_counter()
model.fit(train_data.X, train_data.y, valid_data.X, valid_data.y)
fit_seconds = time.perf_counter() - t0
print(f"[timing] LightGBM fit ({total_trees} trees, n_jobs=default): "
      f"{fit_seconds:.1f} s = {fit_seconds / 60:.2f} min", flush=True)
print(f"[check] _get_total_trees after fit = {_get_total_trees(model)}", flush=True)

portfolio_config = PortfolioConfig(strategy="top_n", top_n=cfg.top_n,
                                   pred_col="y_pred", stock_col=cfg.stock_col)
cost_config = TransactionCostConfig()

for n in (total_trees, 300):
    t0 = time.perf_counter()
    pred = _tabular_predict_at_n(
        model, valid_data, n, cfg.date_col, cfg.stock_col,
    )
    predict_s = time.perf_counter() - t0
    # The scan point is NOT just the prediction: _tabular_n_scan also runs the
    # full valid evaluation (IC + spread + backtest).  Timing only the prediction
    # understated the scan cost, so both halves are measured here.
    t0 = time.perf_counter()
    evaluate_prediction_split(
        pred_df=pred, returns_df=data.returns_df, config=cfg,
        portfolio_config=portfolio_config, cost_config=cost_config,
        split_name="valid",
    )
    evaluate_s = time.perf_counter() - t0
    print(f"[timing] truncated-n={n}: predict {predict_s:.2f} s "
          f"+ evaluate {evaluate_s:.2f} s = {predict_s + evaluate_s:.2f} s "
          f"({len(pred):,} rows)", flush=True)
    if n == total_trees:
        one_eval = predict_s + evaluate_s
        per_tree_predict = predict_s / float(total_trees)

step = max(1, cfg.n_scan_step)
grid = sorted({n for n in range(cfg.n_scan_min, total_trees + 1, step)} | {total_trees})
scan_points = len(grid)
# Prediction scales with the number of trees; the evaluation is a constant per point.
pred_total = per_tree_predict * sum(grid)
eval_total = evaluate_s * scan_points
scan_seconds = pred_total + eval_total
per_fit = fit_seconds + scan_seconds
print()
print("== L101 per-fit estimate (W1 scale) ==")
print(f"  fit                 : {fit_seconds / 60:6.2f} min  ({total_trees} trees)")
print(f"  scan points         : {scan_points} "
      f"({cfg.n_scan_min}..{total_trees} step {step})")
print(f"  scan: predictions   : {pred_total / 60:6.2f} min "
      f"({per_tree_predict * 1000:.3f} ms/tree x {sum(grid):,} trees)")
print(f"  scan: evaluations   : {eval_total / 60:6.2f} min "
      f"({evaluate_s:.2f} s x {scan_points})")
print(f"  scan total          : {scan_seconds / 60:6.2f} min")
print(f"  => per fit          : {per_fit / 60:6.2f} min")
print(f"  => 18 L101 fits     : {18 * per_fit / 3600:6.2f} h")
print()
print("  NOTE: preparation/build time is excluded (it is paid once per driver")
print("  invocation, not per fit); the runner also adds an industry_id")
print("  categorical column, so treat this as a close lower bound.")
print("  The two refine points _tabular_n_scan adds around the coarse peak are")
print("  NOT included above, so the true scan is up to ~2 points longer.")
