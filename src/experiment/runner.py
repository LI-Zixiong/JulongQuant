"""
Experiment runner.

This module orchestrates the end-to-end experiment flow:

    raw data
        -> preprocess
        -> train / valid / test split
        -> dataset building
        -> model training
        -> valid/test prediction generation
        -> valid/test evaluation
        -> comparison table
        -> markdown report

Model definitions, training loops, prediction generation, metrics, and
backtest engines remain in their own src modules.
"""

from __future__ import annotations

import gc
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

# LightGBM uses np.array for features; feature names warning is just noise.
warnings.filterwarnings("ignore", message="X does not have valid feature names")

from src.backtest.engine import TransactionCostConfig
from src.backtest.portfolio import PortfolioConfig
from src.config.write_guard import guard_write
from src.data.dataset_builder import PanelDatasetBuilder
from src.experiment.config import ExperimentConfig
from src.experiment.data import ExperimentData, expand_onehot_columns, prepare_experiment_data
from src.experiment.dynamic_ic import align_gate_to_rows
from src.experiment.evaluation import evaluate_prediction_split
from src.experiment.industry import (
    apply_industry_ids,
    build_industry_mapping,
    describe_industry_coverage,
)
from src.experiment.evaluation import limit_up_mask
from src.experiment.model_factory import (
    build_experiment_model,
    get_active_tabular_models,
    get_active_torch_models,
    get_model_params,
)
from src.experiment.report import build_model_comparison_df, save_markdown_report
from src.predict.generate_predictions import (
    PredictionConfig,
    generate_predictions,
    save_predictions,
)
from src.train.train_tabular import train_tabular_model
from src.train.train_torch import (
    TorchTrainConfig,
    _load_state_dict_safely,
    _resolve_device,
    train_torch_model,
)
from src.utils.seed import set_seed


def _model_features(
    model_name: str, config: ExperimentConfig
) -> tuple[str, ...]:
    """Return feature columns for a specific model."""
    if config.model_feature_cols and model_name in config.model_feature_cols:
        return tuple(config.model_feature_cols[model_name])
    return tuple(config.feature_cols)


def _save_model_features(output_dir: Path, model_name: str, cols: tuple[str, ...]) -> None:
    """Save per-model feature list for audit reproducibility."""
    import json as _json
    path = output_dir / f"model_features_{model_name}.json"
    path.write_text(_json.dumps(list(cols), ensure_ascii=False), encoding="utf-8")


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype="float64").reshape(-1)
    y_pred = np.asarray(y_pred, dtype="float64").reshape(-1)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _save_truncated_tabular_model(
    model: Any,
    best_n: int,
    output_dir: Path,
    model_name: str,
) -> Path:
    """Persist a booster truncated at best_n as the deployable model asset.

    The full-tree model written by train_tabular_model stays untouched as the
    audit asset; this file is what research predictions actually used.
    """
    import lightgbm as lgb

    inner = getattr(model, "model", model)
    cls_name = model.__class__.__name__
    if isinstance(inner, lgb.Booster):
        booster = inner
    elif hasattr(inner, "booster_"):
        booster = inner.booster_
    else:
        # XGBoost: truncated persistence not supported by this wrapper; the
        # full model saved by train_tabular_model is the deployable asset.
        return Path(output_dir) / "models" / model_name / f"{cls_name}.json"

    path = Path(output_dir) / "models" / model_name / f"{cls_name}_best{int(best_n)}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(path), num_iteration=int(best_n))
    check = lgb.Booster(model_file=str(path))
    if check.num_trees() != int(best_n):
        raise RuntimeError(
            f"Truncated model tree count mismatch: expected {best_n}, "
            f"got {check.num_trees()} at {path}"
        )
    return path


def _save_lightgbm_contract(
    output_dir: Path,
    cols: tuple[str, ...],
    cat_indices: list[int],
    ind_to_id: dict,
    config: ExperimentConfig,
    best_n: int | None,
    total_n: int | None,
) -> Path:
    """Save the full feature contract needed to reload a LightGBM model."""
    import json as _json
    import lightgbm as lgb

    model_features = list(cols) + (["industry_id"] if cat_indices else [])
    contract = {
        "model": "lightgbm",
        "continuous_features": list(cols),
        "model_features": model_features,
        "categorical_feature_indices": [int(i) for i in cat_indices],
        "industry_mapping": {str(k): int(v) for k, v in ind_to_id.items()},
        "id_to_code": {str(v): int(k) for k, v in ind_to_id.items()},
        "unknown_industry_id": 0,
        "target_col": config.target_col,
        "return_col": config.return_col,
        "backtest_return_mode": config.backtest_return_mode,
        "backtest_return_source": config.backtest_return_source,
        "end_date": config.end_date,
        "seed": config.seed,
        "best_n": int(best_n) if best_n is not None else None,
        "total_n": int(total_n) if total_n is not None else None,
        "lightgbm_version": lgb.__version__,
    }
    path = Path(output_dir) / "models" / "lightgbm" / "lightgbm_contract.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _git_commit() -> str:
    import subprocess

    try:
        root = Path(__file__).resolve().parents[2]
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _apply_feature_signs(
    df: pd.DataFrame, model_name: str, config: ExperimentConfig
) -> pd.DataFrame:
    """Flip configured factor signs for one model on a caller-owned copy.

    The function is intentionally strict. A typo in model_feature_signs should
    fail fast instead of silently producing a different experiment.
    """
    if not config.model_feature_signs or model_name not in config.model_feature_signs:
        return df

    for col, sign in config.model_feature_signs[model_name].items():
        if sign not in (-1, 1):
            raise ValueError(
                f"Invalid feature sign for {model_name}.{col}: {sign!r}. "
                "Expected -1 or 1."
            )
        if col not in df.columns:
            raise KeyError(
                f"Feature sign configured for {model_name}.{col}, "
                "but the column is absent from the experiment dataframe."
            )
        if sign == -1:
            df[col] = -df[col]
    return df


def _feature_sign_key(
    model_name: str, config: ExperimentConfig
) -> tuple[tuple[str, int], ...]:
    """Return a hashable representation of a model's sign overrides."""
    if not config.model_feature_signs or model_name not in config.model_feature_signs:
        return ()
    return tuple(
        sorted((str(col), int(sign)) for col, sign in config.model_feature_signs[model_name].items())
    )


def _with_model_param(
    config: ExperimentConfig,
    model_name: str,
    key: str,
    value: Any,
) -> ExperimentConfig:
    """Return a config copy with one extra model param; never mutates input."""
    merged = dict(config.model_params)
    merged[model_name] = {**merged.get(model_name, {}), key: value}
    return replace(config, model_params=merged)


def _persist_industry_mapping(
    output_dir: Path,
    n_industries: int,
    ind_rank: int,
    id_to_code: dict[str, int],
) -> None:
    import json

    path = Path(output_dir) / "models" / "dlinear" / "industry_mapping.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"n_industries": n_industries, "ind_rank": ind_rank,
             "id_to_code": id_to_code},
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )


def _apply_dynamic_gate(
    df: pd.DataFrame,
    artifacts: Any,
    config: ExperimentConfig,
    model_name: str,
) -> pd.DataFrame:
    """Multiply one frame's candidate factors by the gate of each row's own date.

    Called once per frame on every train / valid / test / live path.  The gate
    covers all registered candidates; a model only multiplies the candidates its
    own feature set actually contains, and any registered candidate that is
    missing from that feature set must already be declared in
    ``allow_absent_candidates`` (checked when the gate is resolved).

    ``artifacts=None`` returns the frame untouched, which is the production
    default.
    """
    if artifacts is None:
        return df
    gate = artifacts.gate
    cols = _model_features(model_name, config)
    present = [c for c in gate.columns if c in cols]
    if not present:
        return df
    return align_gate_to_rows(df, gate, date_col=config.date_col, factor_cols=present)


def _resolve_run_gate(
    config: ExperimentConfig,
    data: ExperimentData,
) -> Any:
    """Build (or load) this run's fold gate, or return ``None`` when disabled.

    The orientation source dates come from the run's own purged train split,
    so the gate is fitted on exactly the segment the models train on.
    """
    from src.experiment.dynamic_ic import build_candidate_gate

    cfg = config.dynamic_ic
    if cfg is None or not cfg.enabled:
        return None

    train_dates = pd.DatetimeIndex(
        pd.to_datetime(data.train_df[config.date_col]).dt.normalize().unique()
    ).sort_values()
    valid_start = (
        pd.Timestamp(data.valid_df[config.date_col].min())
        if not data.valid_df.empty else None
    )
    artifacts = build_candidate_gate(
        cfg,
        train_source_dates=train_dates,
        valid_start=valid_start,
        periods_per_year=config.periods_per_year,
    )

    print(
        f"[dynamic_ic] gate {cfg.gate_form} w={cfg.window} "
        f"min_eff={artifacts.min_eff} label={cfg.label} "
        f"h={cfg.label_horizon} asof={cfg.signal_asof} "
        f"cache={'hit' if artifacts.cache_hit else 'miss'} "
        f"key={artifacts.cache_key}"
    )
    print(f"[dynamic_ic] orientation: {artifacts.orientation}")
    for split_name, start, end in (
        ("train", train_dates.min(), train_dates.max()),
        ("valid", valid_start, pd.Timestamp(data.valid_df[config.date_col].max())
         if not data.valid_df.empty else None),
        ("test", pd.Timestamp(data.test_df[config.date_col].min())
         if not data.test_df.empty else None,
         pd.Timestamp(data.test_df[config.date_col].max())
         if not data.test_df.empty else None),
    ):
        if start is None or end is None:
            continue
        cov = artifacts.coverage(split_start=start, split_end=end + pd.Timedelta(days=1))
        print(
            f"[dynamic_ic] coverage {split_name}: {cov['dates']} dates, "
            f"{cov['any_factor_gated_dates']} with any factor gated"
        )
    return artifacts


def run_experiment(config: ExperimentConfig | None = None) -> dict[str, Any]:
    """
    Run one full experiment.

    Parameters
    ----------
    config:
        ExperimentConfig. If None, use ExperimentConfig().

    Returns
    -------
    dict[str, Any]
        Experiment outputs, including prepared data, model results,
        comparison DataFrame, and report path.
    """

    if config is None:
        config = ExperimentConfig()

    set_seed(config.seed)

    output_dir = guard_write(Path(config.output_dir) / "run_manifest.json",
                             purpose="experiment output").parent
    output_dir.mkdir(parents=True, exist_ok=True)

    import json as _json

    _manifest_path = output_dir / "run_manifest.json"
    _manifest = {
        "started_at": pd.Timestamp.now().isoformat(),
        "git_commit": _git_commit(),
        "data_path": str(config.data_path),
        "end_date": config.end_date,
        "model_names": list(config.model_names),
        "model_params": {
            str(k): dict(v) if isinstance(v, dict) else v
            for k, v in (config.model_params or {}).items()
        },
        "seed": config.seed,
        "target_col": config.target_col,
        "return_col": config.return_col,
        "backtest_return_mode": config.backtest_return_mode,
        "backtest_return_source": config.backtest_return_source,
    }
    from src.experiment.manifest import build_run_contract

    _features = {
        name: list((config.model_feature_cols or {}).get(name, config.feature_cols))
        for name in config.model_names
    }
    _manifest["contract"] = build_run_contract(
        data_path=config.data_path,
        features=_features,
        strategy={
            "top_n": config.top_n,
            "target_col": config.target_col,
            "return_col": config.return_col,
            "backtest_return_mode": config.backtest_return_mode,
            "backtest_return_source": config.backtest_return_source,
            "split_ratio": list(config.split_ratio),
            "seed": config.seed,
        },
    )
    _manifest_path.write_text(
        _json.dumps(_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    data = prepare_experiment_data(config)
    # raw/clean frames are unused after splitting; drop them so torch training
    # does not thrash Windows memory compression (was holding ~7GB stale).
    data.raw_df = None
    data.clean_df = None
    gc.collect()

    portfolio_config = PortfolioConfig(
        strategy="top_n",
        top_n=config.top_n,
        pred_col="y_pred",
        stock_col=config.stock_col,
    )
    cost_config = TransactionCostConfig()

    model_results: dict[str, dict[str, Any]] = {}

    tabular_names = get_active_tabular_models(config)
    torch_names = get_active_torch_models(config)

    dynamic_gate = _resolve_run_gate(config, data)

    if tabular_names:
        tabular_results = _run_tabular_models(
            config=config,
            data=data,
            model_names=tabular_names,
            output_dir=output_dir,
            portfolio_config=portfolio_config,
            cost_config=cost_config,
            dynamic_gate=dynamic_gate,
        )
        model_results.update(tabular_results)

    if torch_names:
        torch_results = _run_torch_models(
            config=config,
            data=data,
            model_names=torch_names,
            output_dir=output_dir,
            portfolio_config=portfolio_config,
            cost_config=cost_config,
            dynamic_gate=dynamic_gate,
        )
        model_results.update(torch_results)

    comparison_df = build_model_comparison_df(model_results)
    comparison_path = output_dir / "model_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)

    report_path = save_markdown_report(
        report_path=config.report_path,
        config=config,
        preprocess_report=data.preprocess_report,
        split_sizes=data.split_sizes,
        model_results=model_results,
        comparison_df=comparison_df,
    )

    print("\nExperiment completed.")
    print(f"Training target:  {config.target_col}")
    print(
        f"Backtest return: {config.backtest_return_mode}:"
        f"{config.backtest_return_source} -> {config.return_col}"
    )
    print("Split sizes:")
    print(data.split_sizes)
    print("\nModel comparison:")
    print(comparison_df)
    print(f"\nModel comparison saved to: {comparison_path}")
    print(f"Report saved to: {report_path}")

    models_summary = {}
    for name, rec in model_results.items():
        ts = rec.get("train_summary", {})
        models_summary[name] = {
            "model_family": rec.get("model_family"),
            "best_n": ts.get("best_n"),
            "total_n": ts.get("total_n"),
            "best_model_path": ts.get("best_model_path"),
            "contract_path": ts.get("contract_path"),
            "valid_sharpe": rec.get("valid_backtest_summary", {}).get("sharpe_ratio"),
            "test_sharpe": rec.get("test_backtest_summary", {}).get("sharpe_ratio"),
            "test_total_return": rec.get("test_backtest_summary", {}).get("total_return"),
        }
    from src.experiment.manifest import add_industry_contract, add_prediction_contract

    if "contract" in _manifest:
        add_industry_contract(
            _manifest["contract"], output_dir / "models" / "dlinear" / "industry_mapping.json"
        )
        add_prediction_contract(
            _manifest["contract"],
            {name: output_dir / f"predictions_test_{name}.parquet" for name in config.model_names},
        )
    _manifest.update({
        "finished_at": pd.Timestamp.now().isoformat(),
        "split": {
            "train_end": config.train_end,
            "valid_end": config.valid_end,
            "split_sizes": data.split_sizes,
        },
        "models": models_summary,
    })
    _manifest_path.write_text(
        _json.dumps(_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return {
        "config": config,
        "data": data,
        "model_results": model_results,
        "comparison_df": comparison_df,
        "comparison_path": comparison_path,
        "report_path": report_path,
    }


def _get_total_trees(model) -> int:
    inner = model.model
    if hasattr(inner, "booster_"):
        return inner.booster_.num_trees()
    # A raw lgb.Booster (stage-3 opening) exposes num_trees() directly.  Without
    # this branch the except-fallback below returned 1, and _tabular_predict_at_n
    # would then silently predict with a single tree.
    if hasattr(inner, "num_trees"):
        return int(inner.num_trees())
    try:
        return inner.get_booster().num_boosted_rounds()
    except Exception:
        return 1


def scan_span(config, total_trees: int) -> int:
    """Upper end of the n_tree scan grid for a booster holding *total_trees*.

    Single source of truth for the ``n_scan_max`` cap: ``_tabular_n_scan`` uses it
    to build the grid, ``_run_tabular_models`` uses it to refuse training trees
    that could never be scored, and the walk-forward driver uses it to derive
    ``n_estimators`` so the two can never diverge.
    """
    cap = getattr(config, "n_scan_max", None)
    if cap is None:
        return total_trees
    return min(int(cap), total_trees)


def check_trees_within_span(model_name: str, total_trees: int, config) -> int:
    """Refuse a fit whose trees could never be scored; return the scan span.

    The ``n_scan_max`` cap moves the top of the grid, so a booster trained past it
    keeps trees the scan can never reach (a 1000 cap over a 3000-tree fit threw
    away two thirds of every fit).  The walk-forward driver derives
    ``n_estimators`` from the same span, so this only fires for an entry point
    that sets the two independently.
    """
    span = scan_span(config, total_trees)
    if total_trees > span:
        raise ValueError(
            f"{model_name}: n_estimators={total_trees} exceeds the n_tree scan "
            f"span {span} (n_scan_max={getattr(config, 'n_scan_max', None)}), so "
            f"{total_trees - span} tree(s) would be trained and never scored. "
            f"Set n_estimators={span} or raise n_scan_max."
        )
    return span


def refine_candidates(
    best_n: int, r_step: int, lo: int, hi: int, seen: set[int],
) -> list[int]:
    """Next refine points for *best_n*, or [] when there is nothing new to try.

    Candidates land strictly inside ``(lo, hi)`` so a peak sitting on either grid
    endpoint only refines inward and the scan never extrapolates past the range
    the coarse stage actually covered.
    """
    if r_step < 1:
        return []
    return sorted(
        n for n in {best_n - r_step, best_n + r_step} - seen if lo < n < hi
    )


def _tabular_predict_at_n(model, dataset, n, date_col, stock_col, model_name=None):
    """Predict using first N trees, return pred_df with meta columns."""
    inner = model.model
    X = dataset.X
    n = min(int(n), _get_total_trees(model))
    if hasattr(inner, "best_iteration_"):
        y_pred = inner.predict(X, num_iteration=n)
    else:
        y_pred = inner.predict(X, iteration_range=(0, n))
    pred_df = dataset.meta.copy()
    pred_df["y_pred"] = y_pred
    pred_df["y_true"] = dataset.y
    if model_name is not None:
        pred_df["model_name"] = model_name
    return pred_df


def _build_tabular_sample_weight(
    train_data: Any,
    config: ExperimentConfig,
) -> np.ndarray | None:
    """Build per-row training sample weights from config.sample_weight_scheme."""
    scheme = config.sample_weight_scheme
    if scheme is None:
        return None
    dates = pd.to_datetime(train_data.meta[config.date_col])
    if scheme == "b1_2022_2024_0.3":
        mask = (dates >= pd.Timestamp("2022-01-01")) & (
            dates < pd.Timestamp("2024-02-22")
        )
        weights = np.where(mask, 0.3, 1.0)
    elif scheme == "w2_exclude_2022_2024":
        mask = (dates >= pd.Timestamp("2022-01-01")) & (
            dates < pd.Timestamp("2024-02-22")
        )
        weights = np.where(mask, 0.0, 1.0)
    elif scheme == "t_tail3":
        # Explicit tail weighting: the label's cross-sectional rank decides how
        # much a row counts (top 20% -> 1.0, mid -> 0.3, bottom -> 0.1).
        ranks = pd.Series(np.asarray(train_data.y, dtype="float64")).groupby(
            dates.to_numpy()
        ).rank(pct=True)
        r = ranks.to_numpy()
        weights = np.where(r >= 0.8, 1.0, np.where(r >= 0.3, 0.3, 0.1))
    elif scheme.startswith("b3_halflife_"):
        hl_years = float(scheme.rsplit("_", 1)[-1][:-1])
        train_end = pd.Timestamp(config.train_end)
        age_years = (train_end - dates).dt.days / 365.25
        weights = np.exp(-np.log(2.0) * age_years / hl_years)
    else:
        raise ValueError(
            f"Unknown sample_weight_scheme {scheme!r}; expected None, "
            "b1_2022_2024_0.3, w2_exclude_2022_2024, t_tail3, or b3_halflife_<n>y"
        )
    weights = weights / weights.mean()
    return weights.astype("float64")


def _load_tabular_for_open_test(
    model: Any,
    artifact: Path,
    model_name: str,
) -> tuple[Any, int, dict[str, Any]]:
    """Load a truncated LightGBM booster for stage-3 test opening.

    The sealed run predicted with the booster truncated at ``best_n``, which
    ``_save_truncated_tabular_model`` names ``<Class>_best<n>.txt``.  Because
    ``best_n`` is in the filename, the n-scan does not have to be replayed --
    but the selection rule must be read from the artifact name, never guessed.
    """
    import lightgbm as lgb
    import re

    match = re.search(r"_best(\d+)\.txt$", artifact.name)
    if match is None:
        raise ValueError(
            "a tree cell must be opened from its truncated booster "
            f"<Class>_best<n>.txt, got {artifact.name!r}. The bare "
            "<Class>.txt is the full-tree audit asset and is NOT what "
            "predictions used."
        )
    best_n = int(match.group(1))
    booster = lgb.Booster(model_file=str(artifact))
    if booster.num_trees() != best_n:
        raise RuntimeError(
            f"truncated booster {artifact.name} holds {booster.num_trees()} "
            f"trees, expected best_n={best_n}"
        )
    model.model = booster
    summary = {
        "model_family": "tabular",
        "opened_from_checkpoint": True,
        "trained": False,
        "best_n": best_n,
        "best_model_path": str(artifact),
        "total_n": None,
    }
    print(
        f"  [{model_name}] OPEN-TEST: loaded {artifact} "
        f"({booster.num_trees()} trees, best_n={best_n}); training and n_scan "
        f"skipped",
        flush=True,
    )
    return model, best_n, summary


def _tabular_n_scan(
    model, valid_data, data, config, portfolio_config,
    cost_config, model_name, output_dir,
):
    """Scan candidate n_tree values, pick best by valid total return.

    Two-stage scan:

    1. a **coarse grid** = ``range(config.n_scan_min, scan_top + 1,
       config.n_scan_step)`` plus ``scan_top``.  With the production defaults
       (``n_scan_min=300``, ``n_scan_step=100``) that is a **28-point sweep**, not
       the 5-point grid this docstring used to claim; the fine step dates from the
       2026-08-12 audit, which found that with the previous 1500/500 grid the
       selected ``best_n`` sat on the grid's lower endpoint while the true peak was
       below it (``mds/LGBM_P4_SCAN_20260812.md``);
    2. **refine** around the coarse peak, halving the step each pass down to
       ``step/4`` (so step=400 refines at 200 then 100).  Endpoint peaks only
       refine inward (no extrapolation beyond the grid).

    ``scan_top`` is ``scan_span(config, total_trees)``: the ``n_scan_max`` cap can
    only move a grid point, it cannot shrink a booster that was already trained.
    ``n_estimators`` is derived from the same value by the driver and
    ``_run_tabular_models`` refuses to train past it, so the cap can never leave
    unscored trees behind -- which is what happened when a 1000 cap sat on top of
    a 3000-tree fit.

    Each point costs one truncated prediction (scales with n) **plus a full valid
    evaluation** (IC, spread and a complete backtest).  The prediction dominates:
    measured 9.81 ms/tree against a flat ~5 s evaluation, so a 28-point sweep is
    ~10 min while the LightGBM fit itself is only ~5 min.
    """
    total_trees = _get_total_trees(model)
    step = max(1, config.n_scan_step)
    # ``scan_top`` is always a grid point, so the cap has to move it.  The cap is
    # mirrored into ``n_estimators`` by the driver and enforced as a refusal to
    # train above it in ``_run_tabular_models``; with both in place every fitted
    # tree is scannable, which this inline ``min()`` alone did not guarantee.
    scan_top = scan_span(config, total_trees)
    coarse = sorted({
        n for n in range(config.n_scan_min, scan_top + 1, step)
    } | {scan_top})
    coarse = [c for c in coarse if c <= scan_top]
    if not coarse:
        coarse = [scan_top]
    best_n = coarse[0]
    best_valid_ret = -float("inf")
    best_score = -float("inf")
    scan_metric = getattr(config, "tabular_scan_metric", "total_return")
    scan_records: list[dict[str, object]] = []

    def _scan_score(valid_eval: dict[str, Any]) -> float:
        metrics = valid_eval["metrics"]
        if scan_metric == "rank_ic5":
            return float(metrics.get("valid_rank_ic_mean", -float("inf")))
        if scan_metric == "ic5":
            return float(metrics.get("valid_ic_mean", -float("inf")))
        if scan_metric == "rank_ic_ir5":
            return float(metrics.get("valid_rank_ic_ir", -float("inf")))
        return float(valid_eval["backtest_result"]["summary"]["total_return"])

    def evaluate(n: int) -> None:
        nonlocal best_n, best_valid_ret, best_score
        valid_pred = _tabular_predict_at_n(
            model, valid_data, n, config.date_col, config.stock_col,
        )
        valid_eval = evaluate_prediction_split(
            pred_df=valid_pred,
            returns_df=data.returns_df,
            config=config,
            portfolio_config=portfolio_config,
            cost_config=cost_config,
            split_name="valid",
        )
        v_ret = valid_eval["backtest_result"]["summary"]["total_return"]
        v_sr = valid_eval["backtest_result"]["summary"]["sharpe_ratio"]
        v_to = valid_eval["backtest_result"]["summary"]["mean_turnover"]
        score = _scan_score(valid_eval)
        scan_records.append({
            "n_tree": n,
            "valid_total_return": v_ret,
            "valid_sharpe": v_sr,
            "valid_turnover": v_to,
            "scan_metric": scan_metric,
            "scan_score": score,
        })
        marker = "*" if score > best_score else ""
        print(f" {n}:{v_ret:.3f}({score:.4f}){marker}", end="", flush=True)
        if score > best_score:
            best_score = score
            best_valid_ret = v_ret
            best_n = n

    print("  n_scan:", end="", flush=True)
    for n in coarse:
        evaluate(n)

    # Stages 2..k: halve the refine step around the current peak down to step/4,
    # so a coarse first stage costs few points while the final granularity stays
    # fine.  Candidates always land strictly inside (coarse[0], scan_top): a peak
    # on either endpoint only refines inward, never extrapolating beyond the grid.
    lo, hi = coarse[0], coarse[-1]
    seen = set(coarse)
    for r_step in (step // 2, step // 4):
        candidates = refine_candidates(best_n, r_step, lo, hi, seen)
        if not candidates:
            continue
        print(" refine:", end="", flush=True)
        for n in candidates:
            evaluate(n)
            seen.add(n)
    print(flush=True)

    scan_df = pd.DataFrame(scan_records).sort_values("n_tree")
    scan_path = output_dir / f"n_scan_{model_name}.csv"
    scan_df.to_csv(scan_path, index=False)
    print(f"  best_n={best_n}  valid_ret={best_valid_ret:.4f}"
          f"  scan_metric={scan_metric} score={best_score:.4f}"
          f"  scan_top={scan_top}  total_trees={total_trees}")
    if best_n == scan_top:
        print(f"  [warn] best_n sits ON the scan ceiling {scan_top}: the true peak may "
              f"lie above it, so this cell's n is a lower bound -- raise n_scan_max "
              f"(n_estimators follows it) and re-run to confirm", flush=True)
    print(f"  scan saved to {scan_path}")

    return best_n, best_valid_ret, scan_records


def _filter_train_limit_up_entry(
    train_df: pd.DataFrame,
    date_col: str,
    stock_col: str,
) -> pd.DataFrame:
    """Remove training samples whose signal-day close is limit-up.

    With T-close/post-close entry, a limit-up on T is generally not executable.
    A limit-up on T+1 is an outcome after entry and must remain in the target.
    """
    if "limit_status" not in train_df.columns:
        return train_df

    df = train_df.sort_values([stock_col, date_col])
    before = len(df)
    # Drop T-day limit-up rows (not executable at T close). Encoding-aware:
    # official 2/3 or legacy 1.
    keep = ~limit_up_mask(df["limit_status"]) | df["limit_status"].isna()
    df = df[keep].copy()
    after = len(df)
    pct = (1 - after / before) * 100 if before else 0
    print(f"  [limit-up filter] train: {before:,} → {after:,} rows ({pct:.1f}% removed)")
    return df


def _run_tabular_models(
    config: ExperimentConfig,
    data: ExperimentData,
    model_names: tuple[str, ...],
    output_dir: Path,
    portfolio_config: PortfolioConfig,
    cost_config: TransactionCostConfig,
    dynamic_gate: pd.DataFrame | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Train, predict, and evaluate active tabular models.
    """

    results: dict[str, dict[str, Any]] = {}

    for model_name in model_names:
        print(f"\nRunning model: {model_name}")

        cols = _model_features(model_name, config)
        train_df = _filter_train_limit_up_entry(
            data.train_df.copy(), config.date_col, config.stock_col,
        )
        if config.drop_train_window is not None:
            drop_start = pd.Timestamp(config.drop_train_window[0])
            drop_end = pd.Timestamp(config.drop_train_window[1])
            in_window = (train_df[config.date_col] >= drop_start) & (
                train_df[config.date_col] < drop_end
            )
            before = len(train_df)
            train_df = train_df.loc[~in_window].reset_index(drop=True)
            print(f"  [drop_train_window] {before:,} → {len(train_df):,} rows "
                  f"({before - len(train_df):,} dropped)")
        valid_df = data.valid_df.copy()
        test_df = data.test_df.copy()
        _apply_feature_signs(train_df, model_name, config)
        _apply_feature_signs(valid_df, model_name, config)
        _apply_feature_signs(test_df, model_name, config)
        _apply_dynamic_gate(train_df, dynamic_gate, config, model_name)
        _apply_dynamic_gate(valid_df, dynamic_gate, config, model_name)
        _apply_dynamic_gate(test_df, dynamic_gate, config, model_name)

        # Append industry_id as native categorical for LightGBM
        _cat_indices: list[int] = []
        _expanded_cols = list(cols)
        ind_to_id: dict = {}
        if model_name == "lightgbm" and "industry_sw" in train_df.columns:
            ind_to_id, _n_ind_ids, ind_coverage = build_industry_mapping(
                train_df, valid_df, test_df
            )
            if ind_to_id:
                for df in (train_df, valid_df, test_df):
                    apply_industry_ids(df, ind_to_id)
                _expanded_cols.append("industry_id")
                _cat_indices = [len(_expanded_cols) - 1]
                print(
                    f"  [{model_name}] industry_id categorical: idx={_cat_indices[0]}, "
                    f"{_n_ind_ids} ids (0=UNKNOWN, fit on train)"
                )
                print(describe_industry_coverage(model_name, ind_coverage))

        builder_meta = list(config.meta_cols)
        if _cat_indices:
            builder_meta.append("industry_id")

        builder = PanelDatasetBuilder(
            feature_cols=_expanded_cols,
            target_col=config.target_col,
            date_col=config.date_col,
            stock_col=config.stock_col,
            seq_len=1,
            meta_cols=builder_meta,
        )

        train_data = builder.build_tabular_dataset(train_df)
        valid_data = builder.build_tabular_dataset(valid_df)
        test_data = (
            builder.build_tabular_dataset(test_df)
            if not test_df.empty else None
        )

        live_date = pd.Timestamp(data.inference_df[config.date_col].max())
        live_df = data.inference_df.loc[
            data.inference_df[config.date_col].eq(live_date)
        ].copy()
        _apply_feature_signs(live_df, model_name, config)
        _apply_dynamic_gate(live_df, dynamic_gate, config, model_name)

        if _cat_indices and "industry_sw" in live_df.columns:
            apply_industry_ids(live_df, ind_to_id)

        live_data = builder.build_tabular_dataset(live_df, require_target=False)

        build_config = (
            _with_model_param(config, model_name, "categorical_feature", _cat_indices)
            if _cat_indices
            else config
        )

        # Isolate each model from RNG consumed by any previous model.
        set_seed(config.seed)
        model = build_experiment_model(
            model_name=model_name,
            seed=config.seed,
            seq_len=1,
            n_features=len(cols),
            config=build_config,
        )

        # Reset again so training-time randomness, if any, also starts from the
        # same state in single-model and multi-model runs.
        set_seed(config.seed)
        train_weight = _build_tabular_sample_weight(train_data, config)
        if config.open_test_from_checkpoint is not None:
            model, best_n, train_summary = _load_tabular_for_open_test(
                model=model,
                artifact=Path(config.open_test_from_checkpoint),
                model_name=model_name,
            )
        else:
            # Read the CONFIGURED tree count, not _get_total_trees(model): the
            # booster does not exist before fit(), so _get_total_trees falls back
            # to 1 and the banner printed "fitting up to 1 trees".
            total_trees = int(
                (config.model_params or {}).get(model_name, {}).get("n_estimators")
                or _get_total_trees(model)
            )
            span = check_trees_within_span(model_name, total_trees, config)
            print(f"  [{model_name}] fitting up to {total_trees} trees "
                  f"(all scannable: scan span={span}) "
                  f"(may be silent for minutes), then scanning n_tree on valid",
                  flush=True)
            train_summary = train_tabular_model(
                model=model,
                train_data=train_data,
                valid_data=valid_data,
                output_dir=output_dir / "models" / model_name,
                sample_weight=train_weight,
            )

            # ── n_tree scan: pick best_n by valid total return ──
            best_n, best_valid_ret, scan_records = _tabular_n_scan(
                model=model,
                valid_data=valid_data,
                data=data,
                config=config,
                portfolio_config=portfolio_config,
                cost_config=cost_config,
                model_name=model_name,
                output_dir=output_dir,
            )
            train_summary["best_n"] = best_n
            train_summary["best_valid_ret"] = best_valid_ret

        # Shared tail: an opened cell rebuilds the same artifacts the trained cell
        # wrote, so it stays self-contained and independently auditable.
        _save_model_features(output_dir, model_name, cols)

        train_summary["best_n"] = best_n
        # Persist the truncated best_n booster as the deployable model asset.
        train_summary["best_model_path"] = str(_save_truncated_tabular_model(
            model=model,
            best_n=best_n,
            output_dir=output_dir,
            model_name=model_name,
        ))

        # RMSE at best_n.  Research predictions use best_n, while
        # train_tabular_model's RMSE used the full tree count.  For an opened
        # cell this doubles as a cross-check against the sealed run.
        inner_model = getattr(model, "model", model)
        if hasattr(inner_model, "booster_"):
            train_pred_best = inner_model.predict(train_data.X, num_iteration=best_n)
            valid_pred_best = inner_model.predict(valid_data.X, num_iteration=best_n)
        else:
            train_pred_best = inner_model.predict(
                train_data.X, iteration_range=(0, best_n)
            )
            valid_pred_best = inner_model.predict(
                valid_data.X, iteration_range=(0, best_n)
            )
        train_summary["train_rmse_best_n"] = _rmse(train_data.y, train_pred_best)
        train_summary["valid_rmse_best_n"] = _rmse(valid_data.y, valid_pred_best)

        # Save the full LightGBM reload contract (features + industry mapping).
        if model_name == "lightgbm" and _cat_indices:
            train_summary["contract_path"] = str(_save_lightgbm_contract(
                output_dir=output_dir,
                cols=cols,
                cat_indices=_cat_indices,
                ind_to_id=ind_to_id,
                config=config,
                best_n=best_n,
                total_n=train_summary.get("total_n"),
            ))

        # ── Predict with best_n, bypass generate_predictions ──
        valid_pred_df = _tabular_predict_at_n(
            model, valid_data, best_n, config.date_col, config.stock_col,
            model_name=model_name,
        )
        test_pred_df = (
            _tabular_predict_at_n(
                model, test_data, best_n, config.date_col, config.stock_col,
                model_name=model_name,
            )
            if test_data is not None
            else pd.DataFrame(
                columns=[config.date_col, config.stock_col, "y_true", "y_pred", "model_name"]
            )
        )
        live_pred_df = _tabular_predict_at_n(
            model, live_data, best_n, config.date_col, config.stock_col,
            model_name=model_name,
        )

        prediction_paths = _save_prediction_outputs(
            valid_pred_df=valid_pred_df,
            test_pred_df=test_pred_df,
            model_name=model_name,
            output_dir=output_dir,
        )
        live_path = save_predictions(
            pred_df=live_pred_df,
            output_path=output_dir / f"predictions_live_{model_name}.parquet",
        )
        prediction_paths["prediction_live_path"] = str(live_path)

        valid_eval = _evaluate_and_save_split(
            pred_df=valid_pred_df,
            returns_df=data.returns_df,
            model_name=model_name,
            split_name="valid",
            config=config,
            output_dir=output_dir,
            portfolio_config=portfolio_config,
            cost_config=cost_config,
        )

        test_eval = _evaluate_and_save_split(
            pred_df=test_pred_df,
            returns_df=data.returns_df,
            model_name=model_name,
            split_name="test",
            config=config,
            output_dir=output_dir,
            portfolio_config=portfolio_config,
            cost_config=cost_config,
        )

        results[model_name] = _build_model_result_record(
            model_family="tabular",
            train_summary=train_summary,
            prediction_paths=prediction_paths,
            valid_eval=valid_eval,
            test_eval=test_eval,
        )

        best_valid_ret = train_summary.get("best_valid_ret")
        ret_note = (f"{best_valid_ret:.4f}" if isinstance(best_valid_ret, (int, float))
                    else "n/a (opened from checkpoint)")
        print(f"{model_name} completed."
              f"\n  best_n={best_n}"
              f"  best_valid_ret={ret_note}"
              f"  total_n={train_summary.get('total_n', 'N/A')}")
        print("Valid metrics:")
        print(valid_eval["backtest_summary"])
        print("Test metrics:")
        print(test_eval["backtest_summary"])

    return results


def _run_torch_models(
    config: ExperimentConfig,
    data: ExperimentData,
    model_names: tuple[str, ...],
    output_dir: Path,
    portfolio_config: PortfolioConfig,
    cost_config: TransactionCostConfig,
    dynamic_gate: pd.DataFrame | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Train, predict, and evaluate active torch sequence models.

    Models are grouped by seq_len to avoid rebuilding identical sequence
    datasets repeatedly.
    """

    results: dict[str, dict[str, Any]] = {}

    # Group by (seq_len, feature_cols, feature_signs).
    # Signs must be part of the key; otherwise a signed model can silently reuse
    # an unsigned dataset from another model with the same feature list.
    group_key: dict[str, tuple[int, tuple[str, ...], tuple[tuple[str, int], ...]]] = {}
    for model_name in model_names:
        params = get_model_params(model_name, config)
        cols = _model_features(model_name, config)
        group_key[model_name] = (int(params["seq_len"]), cols, _feature_sign_key(model_name, config))

    groups: dict[tuple[int, tuple[str, ...], tuple[tuple[str, int], ...]], list[str]] = {}
    for model_name in model_names:
        groups.setdefault(group_key[model_name], []).append(model_name)

    prediction_config = PredictionConfig(
        batch_size=config.predict_batch_size,
        device=config.torch_device,
    )

    for (seq_len, cols, _sign_key), names in groups.items():
        print(
            f"\nBuilding sequence datasets "
            f"(seq_len={seq_len}, n_feat={len(cols)}) for: {', '.join(names)}..."
        )

        # Apply signs once per compatible group, on copies only.
        sign_model = names[0]
        train_df = _filter_train_limit_up_entry(
            data.train_df.copy(), config.date_col, config.stock_col,
        )
        valid_df = data.valid_df.copy()
        test_df = data.test_df.copy()
        _apply_feature_signs(train_df, sign_model, config)
        _apply_feature_signs(valid_df, sign_model, config)
        _apply_feature_signs(test_df, sign_model, config)
        _apply_dynamic_gate(train_df, dynamic_gate, config, sign_model)
        _apply_dynamic_gate(valid_df, dynamic_gate, config, sign_model)
        _apply_dynamic_gate(test_df, dynamic_gate, config, sign_model)

        # One-hot expansion: per-model categorical → dummy columns.
        # Expands feature_cols in-place so the builder sees the dummies.
        expanded_cols = list(cols)
        _onehot_meta: dict[str, tuple[list[str], list]] = {}  # col → (names, cat_values)
        for model_name in names:
            if config.one_hot_features and model_name in config.one_hot_features:
                for oh_col in config.one_hot_features[model_name]:
                    if oh_col in train_df.columns:
                        cats = sorted(train_df[oh_col].dropna().unique())
                        train_df, valid_df, test_df, new_cols = expand_onehot_columns(
                            train_df, valid_df, test_df, oh_col,
                        )
                        expanded_cols = [c for c in expanded_cols if c != oh_col] + new_cols
                        _onehot_meta[oh_col] = (new_cols, cats)
                        print(f"  [{model_name}] one-hot {oh_col} → {len(new_cols)} columns "
                              f"({len(expanded_cols)} total features)")

        # Create sequential industry_id from industry_sw for DLinear embedding.
        # industry_sw is already in meta_cols. Map to 0..N-1 for nn.Embedding.
        _n_industries = 0
        _ind_to_id: dict = {}
        if "industry_sw" in train_df.columns:
            _ind_to_id, _n_industries, ind_coverage = build_industry_mapping(
                train_df, valid_df, test_df
            )
        if _ind_to_id:
            for df in (train_df, valid_df, test_df):
                apply_industry_ids(df, _ind_to_id)
            print(f"  industry_id: {_n_industries} categories (0=UNKNOWN, fit on train)")
            print(describe_industry_coverage("sequence", ind_coverage))

            if "dlinear" in names:
                dlinear_params = get_model_params("dlinear", config)
                _persist_industry_mapping(
                    output_dir=output_dir,
                    n_industries=_n_industries,
                    ind_rank=int(dlinear_params.get("ind_rank", 0) or 0),
                    id_to_code={str(v): int(k) for k, v in _ind_to_id.items()},
                )

        builder_meta = list(config.meta_cols)
        if _n_industries > 0:
            builder_meta.append("industry_id")

        builder = PanelDatasetBuilder(
            feature_cols=expanded_cols,
            target_col=config.target_col,
            date_col=config.date_col,
            stock_col=config.stock_col,
            seq_len=seq_len,
            meta_cols=builder_meta,
        )

        # Build sequence windows on the concatenated chronological panel, then
        # split by the window end date. This keeps validation/test warm-up
        # history available without leaking future targets: each sample still
        # belongs to the split of its endpoint row.
        if config.sequence_build_mode == "lazy":
            from src.data.lazy_sequence import build_lazy_sequence_splits_from_frames
            train_data, valid_data, test_data = \
                build_lazy_sequence_splits_from_frames(
                    train_df=train_df,
                    valid_df=valid_df,
                    test_df=test_df if not test_df.empty else None,
                    feature_cols=expanded_cols,
                    target_col=config.target_col,
                    date_col=config.date_col,
                    stock_col=config.stock_col,
                    seq_len=seq_len,
                    meta_cols=builder_meta,
                )
        else:
            train_data, valid_data, test_data = builder.build_sequence_splits_from_frames(
                train_df=train_df,
                valid_df=valid_df,
                test_df=test_df if not test_df.empty else None,
            )
        if valid_data is None or (test_data is None and not test_df.empty):
            raise RuntimeError(
                "Failed to build non-empty valid/test sequence datasets. "
                f"seq_len={seq_len}, models={names}"
            )
        # The lazy/eager datasets are self-contained; split frames are no
        # longer needed and hold ~3GB.  Release before training.
        del train_df, valid_df, test_df
        gc.collect()

        live_date = pd.Timestamp(data.inference_df[config.date_col].max())
        live_frame = data.inference_df.copy()
        _apply_feature_signs(live_frame, sign_model, config)
        # Gate before the seq_len tail: each timestep then carries the gate of
        # its own date, exactly as in train/valid/test.
        _apply_dynamic_gate(live_frame, dynamic_gate, config, sign_model)
        live_frame = (
            live_frame.sort_values([config.stock_col, config.date_col])
            .groupby(config.stock_col, sort=False)
            .tail(seq_len)
            .copy()
        )
        live_frame["_live_endpoint"] = live_frame[config.date_col].eq(live_date)

        if _ind_to_id and "industry_sw" in live_frame.columns:
            live_frame["industry_id"] = (
                live_frame["industry_sw"].fillna(-1).astype(int).map(_ind_to_id).fillna(0).astype("int64")
            )

        for oh_col, (oh_names, cats) in _onehot_meta.items():
            if oh_col in live_frame.columns:
                for name, cat in zip(oh_names, cats):
                    live_frame[name] = (live_frame[oh_col] == cat).astype("uint8")
                live_frame.drop(columns=[oh_col], inplace=True)

        live_data = builder.build_sequence_dataset(
            live_frame,
            end_filter_col="_live_endpoint",
            end_filter_value=True,
            require_target=False,
        )

        for model_name in names:
            print(f"\nRunning model: {model_name}")

            params = get_model_params(model_name, config)

            build_config = (
                _with_model_param(config, model_name, "n_industries", _n_industries)
                if _n_industries > 0
                else config
            )

            # IMPORTANT: reset BEFORE model construction.
            # Otherwise the initial weights depend on RNG consumed by earlier
            # models (e.g. DLinear before GatedDWTCN in the full run).
            set_seed(config.seed)
            model = build_experiment_model(
                model_name=model_name,
                seed=config.seed,
                seq_len=int(params["seq_len"]),
                n_features=len(expanded_cols),
                config=build_config,
            )

            # Reset again so training-time randomness (dropout, CUDA kernels,
            # DataLoader shuffling if enabled) is also independent of model order.
            set_seed(config.seed)
            if config.open_test_from_checkpoint is not None:
                # Stage-3 test opening: the sealed run never evaluated test, and
                # sealing is bit-identical on the valid/train side, so the saved
                # checkpoint IS the model the unsealed run would have selected.
                # Load it and let the unchanged predict/evaluate code below run.
                checkpoint_path = Path(config.open_test_from_checkpoint)
                if not checkpoint_path.exists():
                    raise FileNotFoundError(
                        "open_test_from_checkpoint does not exist: "
                        f"{checkpoint_path}. It must be the state_dict saved by "
                        "the sealed run (models/<model>/<ClassName>.pt)."
                    )
                state_dict = _load_state_dict_safely(
                    checkpoint_path, _resolve_device(config.torch_device)
                )
                model.load_state_dict(state_dict)
                train_summary = {
                    "model_family": "torch",
                    "model_path": str(checkpoint_path),
                    "opened_from_checkpoint": True,
                    "trained": False,
                }
                print(
                    f"  [{model_name}] OPEN-TEST: loaded {checkpoint_path} "
                    f"({len(state_dict)} tensors); training skipped",
                    flush=True,
                )
            else:
                ttc = TorchTrainConfig(
                    epochs=int(params["epochs"]),
                    patience=int(params.get("patience", config.torch_patience)),
                    batch_size=config.torch_batch_size,
                    learning_rate=float(params["lr"]),
                    weight_decay=float(params["wd"]),
                    device=config.torch_device,
                    seed=config.seed,
                    date_col=config.date_col,
                    enable_compile=bool(params.get("enable_compile", False)),
                    loss_type=str(params.get("loss_type", "mse")),
                    # Forward RankNet-specific params (use defaults when absent)
                    rank_pos_quantile=float(params.get("rank_pos_quantile", 0.95)),
                    rank_neg_quantile=float(params.get("rank_neg_quantile", 0.80)),
                    rank_tau=float(params.get("rank_tau", 0.20)),
                    rank_weight_mode=str(params.get("rank_weight_mode", "return_diff_log_mad")),
                    rank_hard_neg_frac=float(params.get("rank_hard_neg_frac", 0.20)),
                    rank_hard_neg_score_quantile=float(params.get("rank_hard_neg_score_quantile", 0.90)),
                    rank_hard_neg_y_quantile=float(params.get("rank_hard_neg_y_quantile", 0.30)),
                    rank_hard_neg_mode=str(params.get("rank_hard_neg_mode", "score")),
                    rank_hard_neg_warmup_epochs=int(params.get("rank_hard_neg_warmup_epochs", 3)),
                    rank_tail_neg_frac=float(params.get("rank_tail_neg_frac", 0.10)),
                    early_stop_metric=str(params.get("early_stop_metric", "auto")),
                    pairs_per_pos=int(params.get("pairs_per_pos", 10)),
                    dates_per_batch=int(params.get("dates_per_batch", 8)),
                )
                train_summary = train_torch_model(
                    model=model,
                    train_data=train_data,
                    valid_data=valid_data,
                    output_dir=output_dir / "models" / model_name,
                    config=ttc,
                )

            # Save feature list alongside model for audit reproducibility
            _save_model_features(output_dir, model_name, cols)

            valid_pred_df = generate_predictions(
                model=model,
                dataset=valid_data,
                model_name=model_name,
                config=prediction_config,
                required_meta_cols=(config.date_col, config.stock_col),
            )

            test_pred_df = (
                generate_predictions(
                    model=model,
                    dataset=test_data,
                    model_name=model_name,
                    config=prediction_config,
                    required_meta_cols=(config.date_col, config.stock_col),
                )
                if test_data is not None
                else pd.DataFrame(
                    columns=[config.date_col, config.stock_col, "y_true", "y_pred", "model_name"]
                )
            )

            live_pred_df = generate_predictions(
                model=model,
                dataset=live_data,
                model_name=model_name,
                config=prediction_config,
                required_meta_cols=(config.date_col, config.stock_col),
            )

            prediction_paths = _save_prediction_outputs(
                valid_pred_df=valid_pred_df,
                test_pred_df=test_pred_df,
                model_name=model_name,
                output_dir=output_dir,
            )
            live_path = save_predictions(
                pred_df=live_pred_df,
                output_path=output_dir / f"predictions_live_{model_name}.parquet",
            )
            prediction_paths["prediction_live_path"] = str(live_path)

            valid_eval = _evaluate_and_save_split(
                pred_df=valid_pred_df,
                returns_df=data.returns_df,
                model_name=model_name,
                split_name="valid",
                config=config,
                output_dir=output_dir,
                portfolio_config=portfolio_config,
                cost_config=cost_config,
            )

            test_eval = _evaluate_and_save_split(
                pred_df=test_pred_df,
                returns_df=data.returns_df,
                model_name=model_name,
                split_name="test",
                config=config,
                output_dir=output_dir,
                portfolio_config=portfolio_config,
                cost_config=cost_config,
            )

            results[model_name] = _build_model_result_record(
                model_family="torch",
                train_summary=train_summary,
                prediction_paths=prediction_paths,
                valid_eval=valid_eval,
                test_eval=test_eval,
            )

            print(f"{model_name} completed."
                  f"\n  best_composite_epoch={train_summary.get('best_composite_epoch', 'N/A')}"
                  f"  selection_metric={train_summary.get('selection_metric', 'N/A')}")
            print("Valid metrics:")
            print(valid_eval["backtest_summary"])
            print("Test metrics:")
            print(test_eval["backtest_summary"])

    return results


def _save_prediction_outputs(
    valid_pred_df,
    test_pred_df,
    model_name: str,
    output_dir: Path,
) -> dict[str, str]:
    """
    Save valid/test predictions.

    For backward compatibility:
        predictions_<model>.parquet is still written as the test prediction file.
    """

    valid_prediction_path = save_predictions(
        pred_df=valid_pred_df,
        output_path=output_dir / f"predictions_valid_{model_name}.parquet",
    )

    test_prediction_path = save_predictions(
        pred_df=test_pred_df,
        output_path=output_dir / f"predictions_test_{model_name}.parquet",
    )

    legacy_prediction_path = save_predictions(
        pred_df=test_pred_df,
        output_path=output_dir / f"predictions_{model_name}.parquet",
    )

    return {
        "prediction_valid_path": str(valid_prediction_path),
        "prediction_test_path": str(test_prediction_path),
        "prediction_path": str(legacy_prediction_path),
    }


def _evaluate_and_save_split(
    pred_df,
    returns_df,
    model_name: str,
    split_name: str,
    config: ExperimentConfig,
    output_dir: Path,
    portfolio_config: PortfolioConfig,
    cost_config: TransactionCostConfig,
) -> dict[str, Any]:
    """
    Evaluate one split and save backtest outputs.
    """

    if pred_df is None or pred_df.empty:
        # Production 7/3 mode has an empty test split — nothing to evaluate.
        print(
            f"  [{model_name}] {split_name} split empty "
            f"(production no-test) — skipping evaluation",
            flush=True,
        )
        return {
            "metrics": {},
            "backtest_summary": {
                "n_periods": 0,
                "total_return": float("nan"),
                "annualized_return": float("nan"),
                "annualized_volatility": float("nan"),
                "sharpe_ratio": float("nan"),
                "max_drawdown": float("nan"),
                "hit_rate": float("nan"),
                "final_nav": float("nan"),
                "mean_turnover": float("nan"),
            },
            "paths": {},
        }

    eval_result = evaluate_prediction_split(
        pred_df=pred_df,
        returns_df=returns_df,
        config=config,
        portfolio_config=portfolio_config,
        cost_config=cost_config,
        split_name=split_name,
        pred_col="y_pred",
        y_true_col="y_true",
        min_obs=10,  # match training-side _compute_icir default
        top_frac=0.1,
    )

    backtest_result = eval_result["backtest_result"]

    paths = _save_backtest_outputs(
        backtest_result=backtest_result,
        model_name=model_name,
        split_name=split_name,
        output_dir=output_dir,
    )

    return {
        "metrics": eval_result["metrics"],
        "backtest_summary": backtest_result["summary"],
        "paths": paths,
    }


def _save_backtest_outputs(
    backtest_result: dict[str, Any],
    model_name: str,
    split_name: str,
    output_dir: Path,
) -> dict[str, str]:
    """
    Save split-specific backtest output files.

    For test split, also write legacy file names without the split prefix.
    """

    daily_returns_path = output_dir / f"daily_returns_{split_name}_{model_name}.csv"
    daily_nav_path = output_dir / f"daily_nav_{split_name}_{model_name}.csv"
    daily_weights_path = output_dir / f"daily_weights_{split_name}_{model_name}.csv"
    daily_turnover_path = output_dir / f"daily_turnover_{split_name}_{model_name}.csv"

    backtest_result["daily_returns"].to_csv(daily_returns_path, header=True)
    backtest_result["daily_nav"].to_csv(daily_nav_path, header=True)
    backtest_result["daily_weights"].to_csv(daily_weights_path)
    backtest_result["daily_turnover"].to_csv(daily_turnover_path, header=True)

    paths = {
        f"{split_name}_daily_returns_path": str(daily_returns_path),
        f"{split_name}_daily_nav_path": str(daily_nav_path),
        f"{split_name}_daily_weights_path": str(daily_weights_path),
        f"{split_name}_daily_turnover_path": str(daily_turnover_path),
    }

    if split_name == "test":
        legacy_returns_path = output_dir / f"daily_returns_{model_name}.csv"
        legacy_nav_path = output_dir / f"daily_nav_{model_name}.csv"
        legacy_weights_path = output_dir / f"daily_weights_{model_name}.csv"
        legacy_turnover_path = output_dir / f"daily_turnover_{model_name}.csv"

        backtest_result["daily_returns"].to_csv(legacy_returns_path, header=True)
        backtest_result["daily_nav"].to_csv(legacy_nav_path, header=True)
        backtest_result["daily_weights"].to_csv(legacy_weights_path)
        backtest_result["daily_turnover"].to_csv(legacy_turnover_path, header=True)

        paths.update(
            {
                "daily_returns_path": str(legacy_returns_path),
                "daily_nav_path": str(legacy_nav_path),
                "daily_weights_path": str(legacy_weights_path),
                "daily_turnover_path": str(legacy_turnover_path),
            }
        )

    return paths


def _build_model_result_record(
    model_family: str,
    train_summary: dict[str, Any],
    prediction_paths: dict[str, str],
    valid_eval: dict[str, Any],
    test_eval: dict[str, Any],
) -> dict[str, Any]:
    """
    Build the model_results record used by report.py and tuning.py.
    """

    return {
        "model_family": model_family,
        "train_summary": train_summary,

        "valid_metrics": valid_eval["metrics"],
        "test_metrics": test_eval["metrics"],

        "valid_backtest_summary": valid_eval["backtest_summary"],
        "test_backtest_summary": test_eval["backtest_summary"],

        # Backward compatibility: old code expects backtest_summary to be test.
        "backtest_summary": test_eval["backtest_summary"],

        **prediction_paths,
        **valid_eval["paths"],
        **test_eval["paths"],
    }
