"""Live predictor: per-tag scoring for the two production accounts.

Tags come from :data:`MODEL_SPECS`:

* ``cv_ridge``  -- linear Cv37 Ridge (``kind="ridge"``), weights + ordered
  features loaded from ``models/ridge/cv_ridge_weights.json`` and validated by
  :mod:`src.experiment.ridge_contract`.
* ``gdcn`` / ``dlin_new79`` / ``dlin_old79`` -- frozen torch checkpoints with
  their ``model_features_*.json`` and ``industry_mapping*.json``.
* ``lgbm_f0`` -- frozen LightGBM booster plus ``lightgbm_contract.json``.

``write_account_checkpoints`` publishes one ``live_selection_checkpoint_{account}``
per live account (Flash = cv_ridge + gdcn, Pro = new79 + old79 + gdcn + lgbm_f0).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config.strategy_config import LIVE_ACCOUNT_NAMES, load_live_strategy, load_strategy
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))



from src.portfolio.scoring import smooth_predictions
from src.data.dataset_builder import PanelDatasetBuilder
from src.experiment.data import preprocess_experiment_data
from src.experiment.runner import _apply_feature_signs
from src.predict.generate_predictions import (
    PredictionConfig,
    generate_predictions,
    save_predictions,
)
from scripts.experiment.run_experiment import build_config


SEQ_LEN = 20
PRED_CFG = PredictionConfig(batch_size=8192, device="cpu")

# tag -> spec.  checkpoint paths are relative to <exp_dir>/models/<kind>/.
MODEL_SPECS: dict[str, dict[str, object]] = {
    "dlin_new79": {
        "kind": "dlinear",
        "checkpoint": "DLinearPanelRegressor_best_composite.pt",
        "features": "new79",
        "industry_mapping": "industry_mapping.json",
    },
    "dlin_old79": {
        "kind": "dlinear",
        "checkpoint": "DLinearPanelRegressor_old79_best_composite.pt",
        "features": "old79",
        "industry_mapping": "industry_mapping_old79.json",
    },
    "gdcn": {
        "kind": "gdcn",
        "checkpoint": "GatedDWTcnRegressor_best_composite.pt",
        "features": "shared101",
        "industry_mapping": None,
    },
    # LGBM F0 (pre-F106-fix model, restored 2026-08-13): stable version used
    # by the four-model experiment variant.  Feature list + industry mapping
    # come from the contract (best_n=1500) under 888/models/lightgbm/.
    "lgbm_f0": {
        "kind": "lightgbm",
        "checkpoint": "LightGBMReturnRegressor_best1500.txt",
        "features": "lgbm_contract",
        "industry_mapping": "lightgbm_contract.json",
    },
    # Cv37 Ridge (closed form, 十年 train 窗).  Linear model: no sequence
    # window, no industry embedding -- prediction is a dot product of the
    # day's cross-sectional z-scores with the frozen coefficient vector.
    "cv_ridge": {
        "kind": "ridge",
        "weights": "cv_ridge_weights.json",
        "features": "ridge_manifest",
        "industry_mapping": None,
    },
    # JLQ-4.1 新增：语义分族 DLinear（价量52 / 微结构12）与调优后的新 LGBM。
    # 权重文件放在 models/dlinear/<subdir>/ 下，避免与 new79/old79 混淆。
    "dlin_price52": {
        "kind": "dlinear",
        "subdir": "price52",
        "checkpoint": "DLinearPanelRegressor_best_composite.pt",
        "features": "features_file",
        "industry_mapping": "industry_mapping.json",
    },
    "dlin_micro12": {
        "kind": "dlinear",
        "subdir": "micro12",
        "seq_len": 10,
        "checkpoint": "DLinearPanelRegressor_best_composite.pt",
        "features": "features_file",
        "industry_mapping": "industry_mapping.json",
    },
    "lgbm_new": {
        "kind": "lightgbm",
        "checkpoint": "LightGBMReturnRegressor_best300.txt",
        "features": "shared101",
        "industry_mapping": "lightgbm_contract_R4.json",
        "contract": "lightgbm_contract_R4.json",
    },
}


def _model_dir(exp_dir: Path, spec: dict[str, object]) -> Path:
    kind = str(spec["kind"])
    base = "gated_dwtcn" if kind == "gdcn" else kind
    sub = spec.get("subdir")
    path = exp_dir / "models" / base
    return path / str(sub) if sub else path


def resolve_features(exp_dir: Path, spec: dict[str, object]) -> tuple[str, ...]:
    source = str(spec["features"])
    cfg = build_config()
    if source == "new79":
        return tuple(cfg.model_feature_cols["dlinear"])
    if source == "old79":
        path = exp_dir / "models" / "dlinear" / "model_features_old79.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        return tuple(payload)
    if source == "shared101":
        return tuple(cfg.feature_cols)
    if source == "ridge_manifest":
        path = exp_dir / "models" / "ridge" / "cv_ridge_weights.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        return tuple(payload["features"])
    if source == "features_file":
        path = _model_dir(exp_dir, spec) / "model_features_dlinear.json"
        return tuple(json.loads(path.read_text(encoding="utf-8")))
    if source == "lgbm_contract":
        path = exp_dir / "models" / "lightgbm" / "lightgbm_contract.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        return tuple(payload["continuous_features"])
    raise ValueError(f"Unknown feature source: {source}")


def load_industry_mapping(
    exp_dir: Path, tag: str,
) -> tuple[int, int, dict[int, int]]:
    rel = MODEL_SPECS[tag]["industry_mapping"]
    if rel is None:
        return 0, 0, {}
    spec = MODEL_SPECS[tag]
    if str(spec["kind"]) == "lightgbm":
        path = _model_dir(exp_dir, spec) / str(rel)
        payload = json.loads(path.read_text(encoding="utf-8"))
        code_to_id = {
            int(code): int(i) for code, i in payload["industry_mapping"].items()
        }
        return len(code_to_id) + 1, 0, code_to_id
    path = _model_dir(exp_dir, spec) / str(rel)
    payload = json.loads(path.read_text(encoding="utf-8"))
    code_to_id = {int(code): int(i) for i, code in payload["id_to_code"].items()}
    return int(payload["n_industries"]), int(payload["ind_rank"]), code_to_id


def _build_model(exp_dir: Path, tag: str, n_features: int, n_industries: int,
                 ind_rank: int):
    spec = MODEL_SPECS[tag]
    seq_len = int(spec.get("seq_len", SEQ_LEN))
    kind = str(spec["kind"])
    if kind == "lightgbm":
        import lightgbm as lgb
        ckpt = _model_dir(exp_dir, spec) / str(spec["checkpoint"])
        if not ckpt.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
        return lgb.Booster(model_file=str(ckpt))
    model_dir = "gated_dwtcn" if kind == "gdcn" else kind
    if kind == "dlinear":
        from src.models.dlinear import DLinearConfig, build_dlinear_model
        model = build_dlinear_model(DLinearConfig(
            n_features=n_features, seq_len=seq_len,
            moving_avg_kernel=25, dropout=0.1,
            n_industries=n_industries, ind_rank=ind_rank,
        ))
    elif kind == "gdcn":
        from src.models.gated_dwtcn import GatedDWTcnConfig, build_gated_dwtcn
        model = build_gated_dwtcn(GatedDWTcnConfig(
            n_features=n_features, seq_len=seq_len, kernel_size=3,
            dilations=(1, 2, 4), hidden_dim=32, gate_rank=20, dropout=0.1,
        ))
    else:
        raise ValueError(f"Unknown model kind: {kind}")
    ckpt = _model_dir(exp_dir, spec) / str(spec["checkpoint"])
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    model.load_state_dict(
        torch.load(str(ckpt), map_location="cpu", weights_only=True)
    )
    model.eval()
    return model


def _predict_missing_dates(
    exp_dir: Path,
    tag: str,
    dates_needed: list[pd.Timestamp],
    hist: pd.DataFrame,
    cfg,
) -> pd.DataFrame:
    """Predict each missing date with frozen checkpoint; returns pred rows."""
    spec = MODEL_SPECS[tag]
    cols = resolve_features(exp_dir, spec)
    if str(spec["kind"]) == "ridge":
        from src.experiment.ridge_contract import validate_ridge_contract

        weights_path = exp_dir / "models" / "ridge" / str(spec["weights"])
        payload = json.loads(weights_path.read_text(encoding="utf-8"))
        validate_ridge_contract(
            weights_path,
            exp_dir / "models" / "ridge" / "cv_ridge_manifest.json",
            [c for c in hist.columns],
        )
        w = np.asarray(payload["coef"], dtype=np.float64)
        out: list[pd.DataFrame] = []
        for d in dates_needed:
            day = hist[hist[cfg.date_col] == d]
            if day.empty:
                continue
            vals = day[list(cols)].to_numpy(dtype=np.float64)
            mu = np.nanmean(vals, axis=0)
            sd = np.nanstd(vals, axis=0)
            sd[sd == 0] = np.nan
            z = np.nan_to_num((vals - mu) / sd)
            pred_df = day[[cfg.date_col, cfg.stock_col]].copy()
            pred_df["y_pred"] = z @ w
            out.append(pred_df)
        if not out:
            return pd.DataFrame()
        return pd.concat(out, ignore_index=True)
    n_ind, ind_rank, code_to_id = load_industry_mapping(exp_dir, tag)
    model = _build_model(exp_dir, tag, len(cols), n_ind, ind_rank)

    if str(spec["kind"]) == "lightgbm":
        import lightgbm as lgb
        contract_path = _model_dir(exp_dir, spec) / str(spec.get("contract", "lightgbm_contract.json"))
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        best_n = int(contract["best_n"])
        all_preds = []
        for d in dates_needed:
            day = hist[hist[cfg.date_col] == d].copy()
            if code_to_id and "industry_sw" in day.columns:
                day["industry_id"] = (
                    day["industry_sw"].fillna(-1).astype(int)
                    .map(code_to_id).fillna(0).astype("int64")
                )
            X_cont = day[list(cols)].to_numpy(dtype=np.float32)
            X_ind = day["industry_id"].to_numpy(dtype=np.int64).reshape(-1, 1)
            X = np.hstack([X_cont, X_ind]).astype(np.float32)
            pred_df = day[[cfg.date_col, cfg.stock_col]].copy()
            pred_df["y_pred"] = model.predict(X, num_iteration=best_n)
            all_preds.append(pred_df)
        if not all_preds:
            return pd.DataFrame()
        return pd.concat(all_preds, ignore_index=True)

    builder_meta = list(cfg.meta_cols)
    if n_ind > 0:
        builder_meta.append("industry_id")

    all_preds: list[pd.DataFrame] = []
    for d in dates_needed:
        hist_start = d - pd.Timedelta(days=60)
        hist_df = hist[(hist["time"] >= hist_start) & (hist["time"] <= d)].copy()
        hist_df["_is_target"] = hist_df["time"] == d
        seq_len = int(MODEL_SPECS[tag].get("seq_len", SEQ_LEN))
        hist_df = hist_df.groupby(cfg.stock_col, sort=False).tail(seq_len).copy()
        hist_df["_live_endpoint"] = hist_df["_is_target"]
        _apply_feature_signs(hist_df, tag, cfg)
        if code_to_id and "industry_sw" in hist_df.columns:
            hist_df["industry_id"] = (
                hist_df["industry_sw"].fillna(-1).astype(int)
                .map(code_to_id).fillna(0).astype("int64")
            )
        builder = PanelDatasetBuilder(
            feature_cols=list(cols),
            target_col=cfg.target_col,
            date_col=cfg.date_col,
            stock_col=cfg.stock_col,
            seq_len=seq_len,
            meta_cols=builder_meta,
        )
        live_data = builder.build_sequence_dataset(
            hist_df,
            end_filter_col="_live_endpoint",
            end_filter_value=True,
            require_target=False,
        )
        pred_df = generate_predictions(
            model, live_data, tag, PRED_CFG,
            required_meta_cols=(cfg.date_col, cfg.stock_col),
        )
        all_preds.append(pred_df)
    if not all_preds:
        return pd.DataFrame()
    return pd.concat(all_preds, ignore_index=True)


def _append_predictions(exp_dir: Path, tag: str, new: pd.DataFrame) -> None:
    out_path = exp_dir / f"predictions_live_{tag}.parquet"
    if out_path.exists():
        previous = pd.read_parquet(out_path)
        previous["time"] = pd.to_datetime(previous["time"])
        new = pd.concat([previous, new], ignore_index=True)
    new = new.sort_values(["time", "stock_id"]).drop_duplicates(
        ["time", "stock_id"], keep="last",
    ).reset_index(drop=True)
    tmp = out_path.with_name(f"{out_path.stem}.tmp{out_path.suffix}")
    save_predictions(new, output_path=tmp)
    tmp.replace(out_path)


def _existing_dates(exp_dir: Path, tag: str) -> set[pd.Timestamp]:
    path = exp_dir / f"predictions_live_{tag}.parquet"
    if not path.exists():
        return set()
    return set(pd.to_datetime(pd.read_parquet(path, columns=["time"])["time"]))


def generate_live_predictions_v2(
    exp_dir: str | Path,
    factor_df: pd.DataFrame,
    smooth_window: int = 10,
    top_n: int = 50,
    tags: tuple[str, ...] | None = None,
    predict_from: pd.Timestamp | None = None,
    skip_checkpoint: bool = False,
) -> Path:
    """Fill missing prediction dates, then publish the C-sm10 top-50 checkpoint.

    factor_df must contain the frozen-1500 factor rows covering all needed
    dates (existing store rows + the newly computed factor dates).
    predict_from: only dates >= this timestamp are prediction targets; earlier
    rows in factor_df are treated as warm-up history for sequence windows.
    """
    exp_dir = Path(exp_dir)
    active_tags = tags or tuple(MODEL_SPECS)
    cfg = build_config()

    full_raw = factor_df.copy()
    full_raw["time"] = pd.to_datetime(full_raw["time"]).dt.normalize()
    panel_dates = sorted(pd.Timestamp(v) for v in full_raw["time"].dropna().unique())
    if not panel_dates:
        raise ValueError("factor_df has no dates")

    active_factors = [c for c in cfg.feature_cols if c in full_raw.columns]
    hist, _ = preprocess_experiment_data(
        full_raw, cfg, active_factors, drop_missing_target=False,
    )
    hist = hist.sort_values([cfg.stock_col, cfg.date_col]).reset_index(drop=True)
    print(f"Preprocessed prediction history: {len(hist):,} rows, "
          f"{hist['time'].nunique()} dates", flush=True)

    for tag in active_tags:
        spec = MODEL_SPECS[tag]
        cols = resolve_features(exp_dir, spec)
        missing_cols = [
            c for c in cols
            if c not in full_raw.columns and c != "industry_id"
        ]
        if missing_cols:
            raise ValueError(
                f"{tag} feature manifest columns missing from factor panel: "
                f"{missing_cols[:10]}"
            )
        existing = _existing_dates(exp_dir, tag)
        candidates = (
            panel_dates if predict_from is None
            else [d for d in panel_dates if d >= pd.Timestamp(predict_from)]
        )
        needed = sorted(d for d in candidates if d not in existing)
        print(f"{tag:>12s}: {len(existing)} existing, {len(needed)} missing",
              flush=True)
        if needed:
            preds = _predict_missing_dates(exp_dir, tag, needed, hist, cfg)
            if preds.empty:
                raise RuntimeError(f"{tag}: no predictions produced")
            _append_predictions(exp_dir, tag, preds)
            print(f"  {tag}: appended {len(preds):,} rows / "
                  f"{preds['time'].nunique()} dates", flush=True)

    if skip_checkpoint:
        return Path(exp_dir) / "live_selection_checkpoint.parquet"
    return export_live_selection_checkpoint_v2(
        exp_dir=exp_dir,
        smooth_window=smooth_window,
        top_n=top_n,
        tags=active_tags,
    )


def export_live_selection_checkpoint_v2(
    exp_dir: str | Path,
    smooth_window: int = 10,
    top_n: int = 50,
    tags: tuple[str, ...] | None = None,
    label: str = "",
) -> Path:
    """Publish the latest top-N selection from the smoothed rank-average.

    ``label`` suffixes the artifacts so each live account keeps its own
    selection file (``live_selection_checkpoint_flash.parquet``).
    """
    exp_dir = Path(exp_dir)
    active_tags = tags or tuple(MODEL_SPECS)

    merged = None
    for tag in active_tags:
        path = exp_dir / f"predictions_live_{tag}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Cannot checkpoint without {path}")
        dates = sorted(pd.to_datetime(
            pd.read_parquet(path, columns=["time"])["time"]).unique())
        if len(dates) < smooth_window:
            raise ValueError(
                f"{tag}: only {len(dates)} prediction dates, need "
                f">= smooth_window={smooth_window}"
            )
        cutoff = dates[-smooth_window]
        part = pd.read_parquet(path, columns=["time", "stock_id", "y_pred"])
        part["time"] = pd.to_datetime(part["time"])
        part = part[part["time"] >= cutoff].copy()
        part["stock_id"] = part["stock_id"].astype(str).str.strip().str.zfill(6)
        part = part.rename(columns={"y_pred": tag})
        merged = part if merged is None else merged.merge(
            part, on=["time", "stock_id"], how="inner",
        )
    if merged is None or merged.empty:
        raise ValueError("No prediction rows available for checkpoint")
    if merged.duplicated(["time", "stock_id"]).any():
        raise ValueError("Duplicate (time, stock_id) in merged predictions")

    scored = smooth_predictions(merged, list(active_tags), smooth_window)
    for tag in active_tags:
        if scored[tag].isna().any():
            raise ValueError(f"{tag}: NaN predictions after smoothing")
        scored[f"{tag}_rank"] = scored.groupby("time")[tag].rank(pct=True)
    scored["ew_score"] = scored[[f"{tag}_rank" for tag in active_tags]].mean(axis=1)
    scored["rank"] = scored.groupby("time")["ew_score"].rank(
        method="first", ascending=False,
    )
    latest = pd.Timestamp(scored["time"].max())
    selection = scored[
        (scored["time"] == latest) & (scored["rank"] <= top_n)
    ].sort_values("rank").reset_index(drop=True)
    if len(selection) != top_n:
        raise ValueError(
            f"Checkpoint has {len(selection)} rows, expected {top_n}"
        )
    if selection["stock_id"].nunique() != top_n:
        raise ValueError("Checkpoint contains duplicate stock_id rows")

    stem = "live_selection_checkpoint" + (f"_{label}" if label else "")
    output = exp_dir / f"{stem}.parquet"
    tmp = output.with_name(f"{output.stem}.tmp{output.suffix}")
    selection.to_parquet(tmp, index=False)
    tmp.replace(output)
    meta = {
        "time": latest.date().isoformat(),
        "top_n": top_n,
        "smooth_window": smooth_window,
        "models": list(active_tags),
        "rows": len(selection),
    }
    meta_path = exp_dir / f"{stem}.json"
    tmp_meta = meta_path.with_suffix(".json.tmp")
    tmp_meta.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    tmp_meta.replace(meta_path)
    print(f"Checkpoint ready: {output} "
          f"(latest {latest.date()}, top {top_n})", flush=True)
    return output


_ACCOUNT_LABELS = {name.casefold(): alias for alias, name in LIVE_ACCOUNT_NAMES.items()}


def checkpoint_accounts() -> dict[str, tuple[str, ...]]:
    """Account label -> model tags, taken from the strategy config.

    The tags must not be hardcoded: when an account's legs change, a stale list
    keeps publishing a checkpoint whose inner join silently stops at an older
    date (the failure mode that made the Pro checkpoint lag one day).
    """
    cfg = load_strategy()
    resolved: dict[str, tuple[str, ...]] = {}
    for name, spec in cfg.get("accounts", {}).items():
        label = _ACCOUNT_LABELS.get(name.casefold(), name.lower().split("-")[-1])
        tags = tuple(spec.get("models", ()))
        if not tags:
            raise ValueError(f"account {name!r} has no models in the strategy config")
        unknown = [t for t in tags if t not in MODEL_SPECS]
        if unknown:
            raise KeyError(
                f"account {name!r} references models missing from MODEL_SPECS: {unknown}"
            )
        resolved[label] = tags
    if not resolved:
        raise ValueError("strategy config defines no accounts")
    return resolved


def write_account_checkpoints(
    exp_dir: Path,
    smooth_window: int = 10,
    top_n: int = 50,
) -> None:
    """Publish one top-N selection file per live account."""
    for label, tags in checkpoint_accounts().items():
        export_live_selection_checkpoint_v2(
            exp_dir=exp_dir,
            smooth_window=smooth_window,
            top_n=top_n,
            tags=tags,
            label=label,
        )


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp-dir", type=Path, default=None)
    parser.add_argument("--panel", type=Path, default=None,
                        help="factor panel parquet (frozen-1500 rows)")
    parser.add_argument("--smooth-window", type=int, default=None)
    parser.add_argument("--top-n", type=int, default=None)
    parser.add_argument("--predict-from", default=None,
                        help="YYYY-MM-DD; earlier rows are warm-up only")
    parser.add_argument("--tags", nargs="*", default=None,
                        help="subset of model tags to predict (default: all)")
    parser.add_argument("--checkpoint-only", action="store_true",
                        help="skip prediction; only publish per-account checkpoints")
    args = parser.parse_args()
    if not args.checkpoint_only and args.panel is None:
        parser.error("--panel is required unless --checkpoint-only is given")
    cfg = load_live_strategy()
    exp_dir = args.exp_dir or cfg.exp_dir
    smooth_window = cfg.smooth_window if args.smooth_window is None else args.smooth_window
    top_n = cfg.top_n if args.top_n is None else args.top_n
    if args.checkpoint_only:
        write_account_checkpoints(exp_dir, smooth_window, top_n)
        return
    factor_df = pd.read_parquet(args.panel)
    factor_df["time"] = pd.to_datetime(factor_df["time"]).dt.normalize()
    predict_from = (
        pd.Timestamp(args.predict_from) if args.predict_from else None)
    checkpoint = generate_live_predictions_v2(
        exp_dir=exp_dir,
        factor_df=factor_df,
        smooth_window=smooth_window,
        top_n=top_n,
        tags=tuple(args.tags) if args.tags else None,
        predict_from=predict_from,
    )
    print(f"Checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
