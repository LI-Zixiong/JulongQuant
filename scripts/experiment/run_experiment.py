"""
Run a multi-model end-to-end experiment.

Usage:
    python -m scripts.experiment.run_experiment                     # research (001)
    python -m scripts.experiment.run_experiment --mode production   # production (888)

Research: 6/2/2 split, end_date 2026-07-15, output experiment_001.
Production: 8y window (2018-07-17), 7/3 split (no test), end_date
2026-07-17, output experiment_888 — the frozen deployment configuration.
"""

import argparse
from dataclasses import replace


from pathlib import Path

from src.config.write_guard import guard_write
from src.experiment.config import ExperimentConfig
from src.experiment.runner import run_experiment

# Training panel: full rebuild 2026-11-24 (fresh statements + PIT revision fix).

from src.config.paths import CURRENT_PANEL_END, CURRENT_PANEL_PATH, PRODUCTION_EXP_DIR, PRODUCTION_PANEL_PATH, experiment_dir, experiment_report
PANEL_PATH = str(CURRENT_PANEL_PATH)
END_DATE = CURRENT_PANEL_END
# Frozen deployment panel: experiment_888 models were trained on this file, so
# production mode stays pinned to it until those models are retrained.
LEGACY_PANEL_PATH = str(PRODUCTION_PANEL_PATH)


def _apply_mode(config: ExperimentConfig, mode: str) -> ExperimentConfig:
    """Apply split/window/output overrides for the selected mode."""
    if mode == "production":
        return replace(
            config,
            output_dir=str(PRODUCTION_EXP_DIR),
            report_path=str(experiment_report("experiment_888")),
            data_path=LEGACY_PANEL_PATH,
            end_date="2026-07-17",
            date_boundaries=(
                "2018-07-17", "2024-02-22",         # train [start, end)
                "2024-02-22", "2026-07-18",         # valid [start, end)
                "2026-07-18", "2026-07-19",         # test empty (outside data)
            ),
        )
    return replace(
        config,
        output_dir=str(experiment_dir("experiment_001")),
        report_path=str(experiment_report("experiment_001")),
        end_date=END_DATE,
        date_boundaries=None,
        split_ratio=(0.6, 0.2, 0.2),
    )


def build_config() -> ExperimentConfig:
    """Shared base experiment configuration; mode overrides applied by _apply_mode."""
    return ExperimentConfig(
        # ──────────────────────────────────────────────────────────
        # Data paths & columns
        # ──────────────────────────────────────────────────────────
        data_path=PANEL_PATH,
        date_col="time",
        stock_col="stock_id",

        # ──────────────────────────────────────────────────────────
        # Target & backtest return
        # ──────────────────────────────────────────────────────────
        target_col="5d_next_raw",                # model learns this
        return_col="return_1d",                  # backtest PnL column
        backtest_return_mode="column",             # engine maps T signal → T+1 ret_daily
        backtest_return_source="ret_daily",

        # ──────────────────────────────────────────────────────────
        # Factors — 96f = 100f minus F020/F046/F047/F048 (limit factors)
        # ──────────────────────────────────────────────────────────
        feature_cols=(
            "F001SIZE", "F002SIZENL", "F003LIQUIDITY", "F004BETA", "F005RESVOL",
            "F006MOMENTUM", "F007LTREV", "F008STREV", "F009LEVERAGE", "F010VALUE",
            "F011EARNYLD", "F012GROWTH", "F013REV5", "F014MOM120_20", "F015VOLREV",
            "F016MAXRET", "F017IVOL", "F018AMIHUD", "F019COSTDEV", "F021CFP",
            "F022GPTA", "F023ACCRUAL", "F024ASSETGR", "F025GAP", "F026KLEN", "F027KUP",
            "F028KLOW", "F029KSFT", "F030RSV20", "F031RSV60", "F032RANGEZ20",
            "F033GAPREV5", "F034HIGHDEV20", "F035LOWDEV20", "F036VOLSHOCK5",
            "F037VOLSHOCK20", "F038TURNZ20", "F039VSTD20", "F040PVCORR20",
            "F041RETVOLCORR20", "F042AMTCORR20", "F043SLOPE20", "F044RSQR20",
            "F045RESI20", "F049ROE", "F050ROA", "F051GPM", "F052CFOA",
            "F053RD_INTENSITY", "F054RECEIVABLE_RATIO",
            "F056GAP_UP_FAIL", "F057INTRA1", "F058O2O_RET5", "F059GK_VOL20",
            "F060ON_INTRA_DIV5", "F061GAP_UP_HOLD", "F062GAP_DN_RECOVER",
            "F063RET5D_SKIP1", "F064RET_ACCEL20", "F065MAXDD20", "F066EFFICIENCY20",
            "F067TAIL_LOSS20", "F068SKEW20", "F069DNVOL20", "F070UP_DN_VOL",
            "F071VOL_OF_VOL", "F072CORR_60D", "F073KURT_60D", "F074BETA_20D",
            "F075VOLUME_RATIO", "F076SIGNED_AMT20", "F077AMP_VOL20", "F078TURN_SIZE",
            "F079TURN_ACCEL", "F080VWAP_DEV", "F081STRONG_CLOSE", "F082LOCKED_PCT",
            "F083TURN_FREE", "F084AMT_FREE20", "F085SP_TTM", "F086DIV_TTM",
            "F087LIST_AGE", "F088CF_SALES_Q", "F089CASH_PROFIT", "F090CRR",
            "F091CF_VOL", "F092EARN_STAB", "F093FCF_YIELD", "F094CAPEX_INT",
            "F095NET_FIN", "F096DILUTION", "F097INT_BURDEN", "F098DIV_PAYOUT",
            "F099AR_MINUS_REV", "F100INV_MINUS_REV",
            "F101FORECAST_EARN", "F102EXPRESS_REVISION", "F103HOLDER_CONC",
            "F104UNLOCK_PRESSURE_60", "F105GOODWILL_ASSET", "F106FIXED_ASSET_TURN",
        ),
        meta_cols=("industry_sw", "list_date", "ret_daily", "1d_next_raw", "limit_status"),

        # ──────────────────────────────────────────────────────────
        # Active models — full benchmark
        # ──────────────────────────────────────────────────────────
        model_names=("lightgbm", "dlinear", "gated_dwtcn"),

        model_feature_signs={},
        one_hot_features={},
        model_feature_cols={
            # DLinear: 79f = deltaSR>-0.02 audit (2026-08-10, 101f permutation,
            # n_repeats=2, baseline SR 1.752; 22 removed incl. F103HOLDER_CONC)
            "dlinear": (
                "F001SIZE", "F002SIZENL", "F003LIQUIDITY", "F005RESVOL", "F007LTREV", "F008STREV",
                "F009LEVERAGE", "F010VALUE", "F011EARNYLD", "F012GROWTH", "F013REV5", "F015VOLREV",
                "F016MAXRET", "F017IVOL", "F018AMIHUD", "F019COSTDEV", "F021CFP", "F022GPTA",
                "F023ACCRUAL", "F024ASSETGR", "F025GAP", "F027KUP", "F028KLOW", "F030RSV20",
                "F031RSV60", "F033GAPREV5", "F035LOWDEV20", "F036VOLSHOCK5", "F037VOLSHOCK20", "F041RETVOLCORR20",
                "F042AMTCORR20", "F043SLOPE20", "F044RSQR20", "F050ROA", "F051GPM", "F052CFOA",
                "F056GAP_UP_FAIL", "F057INTRA1", "F058O2O_RET5", "F059GK_VOL20", "F060ON_INTRA_DIV5", "F061GAP_UP_HOLD",
                "F062GAP_DN_RECOVER", "F063RET5D_SKIP1", "F065MAXDD20", "F066EFFICIENCY20", "F068SKEW20", "F070UP_DN_VOL",
                "F072CORR_60D", "F073KURT_60D", "F074BETA_20D", "F075VOLUME_RATIO", "F077AMP_VOL20", "F078TURN_SIZE",
                "F079TURN_ACCEL", "F080VWAP_DEV", "F081STRONG_CLOSE", "F082LOCKED_PCT", "F083TURN_FREE", "F084AMT_FREE20",
                "F085SP_TTM", "F086DIV_TTM", "F088CF_SALES_Q", "F089CASH_PROFIT", "F090CRR", "F091CF_VOL",
                "F092EARN_STAB", "F093FCF_YIELD", "F094CAPEX_INT", "F095NET_FIN", "F096DILUTION", "F097INT_BURDEN",
                "F099AR_MINUS_REV", "F100INV_MINUS_REV", "F101FORECAST_EARN", "F102EXPRESS_REVISION", "F104UNLOCK_PRESSURE_60", "F105GOODWILL_ASSET",
                "F106FIXED_ASSET_TURN",
            ),
            # LGBM: 95f (no F055IND) — industry_id added dynamically as categorical
            "lightgbm": (
                "F001SIZE","F002SIZENL","F003LIQUIDITY","F004BETA","F005RESVOL",
                "F006MOMENTUM","F007LTREV","F008STREV","F009LEVERAGE","F010VALUE",
                "F011EARNYLD","F012GROWTH","F013REV5","F014MOM120_20","F015VOLREV",
                "F016MAXRET","F017IVOL","F018AMIHUD","F019COSTDEV","F021CFP",
                "F022GPTA","F023ACCRUAL","F024ASSETGR","F025GAP","F026KLEN",
                "F027KUP","F028KLOW","F029KSFT","F030RSV20","F031RSV60",
                "F032RANGEZ20","F033GAPREV5","F034HIGHDEV20","F035LOWDEV20","F036VOLSHOCK5",
                "F037VOLSHOCK20","F038TURNZ20","F039VSTD20","F040PVCORR20","F041RETVOLCORR20",
                "F042AMTCORR20","F043SLOPE20","F044RSQR20","F045RESI20",
                "F049ROE","F050ROA","F051GPM","F052CFOA","F053RD_INTENSITY","F054RECEIVABLE_RATIO",
                "F056GAP_UP_FAIL","F057INTRA1","F058O2O_RET5","F059GK_VOL20","F060ON_INTRA_DIV5",
                "F061GAP_UP_HOLD","F062GAP_DN_RECOVER","F063RET5D_SKIP1","F064RET_ACCEL20",
                "F065MAXDD20","F066EFFICIENCY20","F067TAIL_LOSS20","F068SKEW20","F069DNVOL20",
                "F070UP_DN_VOL","F071VOL_OF_VOL","F072CORR_60D","F073KURT_60D","F074BETA_20D",
                "F075VOLUME_RATIO","F076SIGNED_AMT20","F077AMP_VOL20","F078TURN_SIZE",
                "F079TURN_ACCEL","F080VWAP_DEV","F081STRONG_CLOSE","F082LOCKED_PCT",
                "F083TURN_FREE","F084AMT_FREE20","F085SP_TTM","F086DIV_TTM","F087LIST_AGE",
                "F088CF_SALES_Q","F089CASH_PROFIT","F090CRR","F091CF_VOL","F092EARN_STAB",
                "F093FCF_YIELD","F094CAPEX_INT","F095NET_FIN","F096DILUTION","F097INT_BURDEN",
                "F098DIV_PAYOUT","F099AR_MINUS_REV","F100INV_MINUS_REV",
                "F101FORECAST_EARN", "F102EXPRESS_REVISION", "F103HOLDER_CONC",
                "F104UNLOCK_PRESSURE_60", "F105GOODWILL_ASSET", "F106FIXED_ASSET_TURN",
            ),
        },
        # ──────────────────────────────────────────────────────────
        # Split, portfolio, seed — overridden by --mode (see _apply_mode)
        # ──────────────────────────────────────────────────────────
        end_date=END_DATE,
        top_n=50,                               # top-N equal-weight portfolio
        periods_per_year=252,

        # ──────────────────────────────────────────────────────────
        # Torch training defaults (fallback for all torch models)
        # ──────────────────────────────────────────────────────────
        seq_len=20,                             # default lookback window
        torch_epochs=10,                        # default max epochs
        torch_patience=1,                       # default early-stopping patience
        torch_batch_size=4096,
        torch_learning_rate=7.5e-4,
        torch_weight_decay=0.0,
        torch_device="auto",                    # "auto" | "cpu" | "cuda"
        predict_batch_size=8192,

        # ──────────────────────────────────────────────────────────
        # Per-model parameters (overrides torch defaults + tree settings)
        # ──────────────────────────────────────────────────────────
        model_params={
            # ---- Tree models ----
            "lightgbm": {
                # F1 config (2026-08-12 P4 scan on the F106-fixed 106f panel):
                # ff 0.8->0.6 is the only hyperparam change vs F0; fine n_scan
                # (300..3000 step 100) finds best_n=700 (old 500-step grid
                # clipped at the endpoint).  valid NAV 1.472 / test NAV 1.471
                # vs F0-on-new-panel 1.385 / ~1.37-1.42.
                "n_estimators":          3000,
                "learning_rate":         0.05,
                "num_leaves":            255,
                "early_stopping_rounds": None,
                "feature_fraction":      0.6,
                "subsample":             0.8,
                "min_child_samples":     50,
                "reg_alpha":             0.0,
                "reg_lambda":            0.0,
                "cat_smooth":            10.0,
                "cat_l2":                10.0,
            },
            # ---- Torch models (override torch defaults above) ----
            "dlinear": {
                "seq_len":   20,
                "epochs":    80,
                "lr":        2e-4,
                "wd":        5e-5,
                "patience":  10,
                "ind_rank":  8,
            },
            "gated_dwtcn": {
                "seq_len":   20,
                "epochs":    35,
                "lr":        3e-4,
                "wd":        0.0,
                "patience":  10,
                "kernel_size": 3,
                "dilations": (1, 2, 4),
                "hidden_dim": 32,
                "gate_rank": 20,
            },
        },

        # ──────────────────────────────────────────────────────────
        # Output — overridden by --mode (see _apply_mode)
        # ──────────────────────────────────────────────────────────
        output_dir=str(experiment_dir("experiment_001")),
        report_path=str(experiment_report("experiment_001")),
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="JulongQuant experiment runner")
    parser.add_argument(
        "--mode", choices=("research", "production"), default="research",
        help="research = 001 (6/2/2, end 07-15); production = 888 (8y, 7/3, end 07-17)",
    )
    parser.add_argument(
        "--smoke-epochs", type=int, default=0,
        help="override torch_epochs for a quick smoke run",
    )
    parser.add_argument(
        "--models", nargs="*", default=None,
        help="restrict trained models (e.g. lightgbm dlinear gated_dwtcn)",
    )
    parser.add_argument(
        "--panel", default=None,
        help="override factor panel path",
    )
    parser.add_argument(
        "--out-suffix", default=None,
        help="output dir suffix: <base_dir>_<suffix>",
    )
    parser.add_argument(
        "--exp-name", default=None,
        help="override full output dir name, e.g. experiment_002",
    )
    args = parser.parse_args()
    cfg = _apply_mode(build_config(), args.mode)
    if args.exp_name:
        out_dir = str(experiment_dir(args.exp_name))
    elif args.out_suffix:
        out_dir = f"{cfg.output_dir}_{args.out_suffix}"
    else:
        out_dir = cfg.output_dir
    guard_write(Path(out_dir) / "run_manifest.json", purpose="run_experiment output")
    cfg = replace(
        cfg,
        output_dir=out_dir,
        report_path=str(experiment_report(Path(out_dir).name)),
    )
    if args.panel:
        cfg = replace(cfg, data_path=args.panel)
    if args.models:
        cfg = replace(cfg, model_names=tuple(args.models))
    if args.smoke_epochs:
        mp = dict(cfg.model_params or {})
        for m in ("dlinear", "gated_dwtcn", "itransformer", "tsmixer", "patchtst"):
            if m in mp:
                mp[m] = dict(mp[m])
                mp[m]["epochs"] = args.smoke_epochs
        cfg = replace(cfg, torch_epochs=args.smoke_epochs, model_params=mp)
    run_experiment(cfg)
