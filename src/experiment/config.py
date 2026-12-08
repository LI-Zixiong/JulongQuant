"""
Experiment configuration.

This module defines the public configuration object used by experiment runners,
ensemble scripts, scan scripts, and strategy evaluation scripts.

Design rules:
    1. config.py defines "what to run".
    2. It should not import models, trainers, data loaders, predictors, or backtest code.
    3. The first refactor should preserve the default behavior of scripts/run_experiment.py.
"""

from __future__ import annotations


from dataclasses import dataclass, field
from typing import Any, Sequence



from src.config.paths import CURRENT_PANEL_PATH, dynamic_ic_cache_dir, experiment_dir, experiment_report
DYNAMIC_IC_GATE_FORMS = ("shrink_only", "symmetric", "selfnormalized")
DYNAMIC_IC_IMPLEMENTED_GATE_FORMS = ("shrink_only",)
DYNAMIC_IC_SIGNAL_ASOF = ("after_close", "before_close")


@dataclass(frozen=True)
class DynamicICConfig:
    """Dynamic-IC factor gate (V3). ``enabled=False`` or ``None`` = no gate.

    Gate form A ("shrink_only") is the only implemented form.  The
    "symmetric" and "selfnormalized" names are recognised so a mis-specified
    config fails with an actionable message instead of silently doing nothing,
    but they are rejected until their builders exist.

    The ``c_*`` fields describe gate form C.  They are carried here because the
    cache key must cover them (design section 4.4), and every one of them is a
    *proposal* from the stage-0 amplitude scan — none follows from V2.  They are
    inert while ``gate_form == "shrink_only"``.
    """

    enabled: bool = False
    panel_path: str = str(CURRENT_PANEL_PATH)
    label: str = "1d_next_raw"
    label_horizon: int = 1
    signal_asof: str = "after_close"
    window: int = 252
    min_eff_frac: float = 0.8
    orientation_eps: float = 0.002
    gate_form: str = "shrink_only"

    g_min: float = 0.25
    q_off: float = -0.50
    q_ref: float = 0.0
    kappa_symmetric: float | None = None

    c_trailing: int = 504
    c_scale: float = 1.0
    c_kappa: float = 0.25
    c_min_history: int = 60
    c_include_current: bool = False
    c_g_max: float = 1.25

    candidates: tuple[str, ...] = (
        "F004BETA", "F010VALUE", "F013REV5", "F017IVOL", "F085SP_TTM",
    )
    allow_absent_candidates: tuple[str, ...] = ()

    cache_dir: str = str(dynamic_ic_cache_dir())

    def __post_init__(self) -> None:
        if self.gate_form not in DYNAMIC_IC_GATE_FORMS:
            raise ValueError(
                f"gate_form must be one of {DYNAMIC_IC_GATE_FORMS}, "
                f"got {self.gate_form!r}"
            )
        if self.gate_form not in DYNAMIC_IC_IMPLEMENTED_GATE_FORMS:
            raise ValueError(
                f"gate_form={self.gate_form!r} is recognised but not implemented; "
                f"implemented forms are {DYNAMIC_IC_IMPLEMENTED_GATE_FORMS}. "
                "Implement its builder before selecting it."
            )
        if self.window not in (126, 252):
            raise ValueError(f"window must be 126 or 252, got {self.window}")
        if self.gate_form == "symmetric" and self.kappa_symmetric is None:
            raise ValueError(
                "gate_form='symmetric' requires kappa_symmetric to be configured; "
                "it stays None while form B is unused."
            )
        if self.signal_asof not in DYNAMIC_IC_SIGNAL_ASOF:
            raise ValueError(
                f"signal_asof must be one of {DYNAMIC_IC_SIGNAL_ASOF}, "
                f"got {self.signal_asof!r}"
            )
        if self.label_horizon < 0:
            raise ValueError(f"label_horizon must be >= 0, got {self.label_horizon}")
        if not 0.0 <= self.min_eff_frac <= 1.0:
            raise ValueError(
                f"min_eff_frac must be in [0, 1], got {self.min_eff_frac}"
            )
        if not 0.0 <= self.orientation_eps <= 1.0:
            raise ValueError(
                f"orientation_eps must be in [0, 1], got {self.orientation_eps}"
            )
        if not 0.0 < self.g_min <= 1.0:
            raise ValueError(f"g_min must be in (0, 1], got {self.g_min}")
        if self.q_off >= 0.0:
            raise ValueError(f"q_off must be < 0, got {self.q_off}")
        if not 0.0 < self.c_kappa <= 1.0:
            raise ValueError(f"c_kappa must be in (0, 1], got {self.c_kappa}")
        if self.c_trailing <= 0:
            raise ValueError(f"c_trailing must be > 0, got {self.c_trailing}")
        if self.c_scale <= 0:
            raise ValueError(f"c_scale must be > 0, got {self.c_scale}")
        if not 0 < self.c_min_history <= max(self.c_trailing, 1):
            raise ValueError(
                "c_min_history must be in (0, c_trailing], got "
                f"{self.c_min_history} with c_trailing={self.c_trailing}"
            )
        if not isinstance(self.c_include_current, bool):
            raise ValueError(
                "c_include_current must be given explicitly as a bool, got "
                f"{self.c_include_current!r}"
            )
        if self.c_g_max < 1.0:
            raise ValueError(f"c_g_max must be >= 1.0, got {self.c_g_max}")
        if not self.candidates:
            raise ValueError("candidates must not be empty")
        duplicated = _find_duplicates(list(self.candidates))
        if duplicated:
            raise ValueError(f"Duplicated candidates: {duplicated}")
        unknown_absent = [c for c in self.allow_absent_candidates
                          if c not in self.candidates]
        if unknown_absent:
            raise ValueError(
                "allow_absent_candidates declares an absence for factor(s) that "
                f"are not registered candidates: {unknown_absent}. Registered "
                f"candidates={list(self.candidates)}."
            )

    @property
    def required_candidates(self) -> tuple[str, ...]:
        """Candidates that must be present in a model's feature set."""
        absent = set(self.allow_absent_candidates)
        return tuple(c for c in self.candidates if c not in absent)


@dataclass
class ExperimentConfig:
    """
    Configuration for one end-to-end experiment.

    Current project convention:
        - The full benchmark model pool contains five models:
          LightGBM, XGBoost, DLinear, iTransformer, TSMixer.
        - The current default run activates only LightGBM + DLinear
          for speed and stability.
        - PatchTST is implemented in the codebase but treated as experimental
          for now.

    This class intentionally keeps all default paths and column names aligned
    with the current experiment_001 setup.
    """

    # ------------------------------------------------------------------
    # Input data
    # ------------------------------------------------------------------
    data_path: str = str(CURRENT_PANEL_PATH)

    date_col: str = "time"
    stock_col: str = "stock_id"

    # Training target.
    # The model learns this column by default.
    target_col: str = "5d_next_raw"

    # Backtest return settings.
    #
    # backtest_return_mode:
    #   "column"      -> use an existing realized return column, e.g. ret_daily
    #   "next_target" -> map a next-period target, e.g. 1d_next_raw, to the next date
    #
    # Default target mapping: 1d_next_raw is close(t+1)/close(t)-1.
    return_col: str = "return_1d"
    backtest_return_mode: str = "next_target"
    backtest_return_source: str = "1d_next_raw"

    # ------------------------------------------------------------------
    # Features and metadata
    # ------------------------------------------------------------------
    # Current selected 12-factor set:
    #   4 old / Barra-style useful factors + 8 newer alpha factors.
    #
    # Note:
    #   Some negative-ICIR factors are already sign-flipped upstream,
    #   so the model can treat larger values as better signals.
    # Selected 12-factor set (F-format standard names).
    # Sign-flipped factors already have larger = better.
    # Full 54-factor V1 set (2026-06-01).
    # Use audit_factors.py to select subsets per model.
    # 87-factor set from audit_v2 (icir>=0.02, corr<=0.98, 2023-12-31 cutoff).
    # Audit kept 87/99 continuous factors.  Old factor names use padded format;
    # new F056GAP_UP_FAIL-F100INV_MINUS_REV use plain numeric format matching the factor panel columns.
    feature_cols: Sequence[str] = (
        "F046LIMITUP20",
        "F077AMP_VOL20",
        "F041RETVOLCORR20",
        "F016MAXRET",
        "F083TURN_FREE",
        "F039VSTD20",
        "F078TURN_SIZE",
        "F018AMIHUD",
        "F072CORR_60D",
        "F001SIZE",
        "F017IVOL",
        "F065MAXDD20",
        "F040PVCORR20",
        "F071VOL_OF_VOL",
        "F028KLOW",
        "F070UP_DN_VOL",
        "F059GK_VOL20",
        "F084AMT_FREE20",
        "F060ON_INTRA_DIV5",
        "F026KLEN",
        "F035LOWDEV20",
        "F008STREV",
        "F045RESI20",
        "F081STRONG_CLOSE",
        "F019COSTDEV",
        "F042AMTCORR20",
        "F025GAP",
        "F068SKEW20",
        "F005RESVOL",
        "F080VWAP_DEV",
        "F003LIQUIDITY",
        "F076SIGNED_AMT20",
        "F027KUP",
        "F031RSV60",
        "F090CRR",
        "F057INTRA1",
        "F086DIV_TTM",
        "F064RET_ACCEL20",
        "F033GAPREV5",
        "F062GAP_DN_RECOVER",
        "F029KSFT",
        "F010VALUE",
        "F021CFP",
        "F013REV5",
        "F085SP_TTM",
        "F007LTREV",
        "F069DNVOL20",
        "F038TURNZ20",
        "F011EARNYLD",
        "F037VOLSHOCK20",
        "F063RET5D_SKIP1",
        "F023ACCRUAL",
        "F061GAP_UP_HOLD",
        "F058O2O_RET5",
        "F048LIMITSTREAKUP",
        "F030RSV20",
        "F079TURN_ACCEL",
        "F015VOLREV",
        "F052CFOA",
        "F002SIZENL",
        "F082LOCKED_PCT",
        "F088CF_SALES_Q",
        "F004BETA",
        "F096DILUTION",
        "F047LIMITDN20",
        "F012GROWTH",
        "F066EFFICIENCY20",
        "F024ASSETGR",
        "F095NET_FIN",
        "F075VOLUME_RATIO",
        "F036VOLSHOCK5",
        "F099AR_MINUS_REV",
        "F032RANGEZ20",
        "F089CASH_PROFIT",
        "F055IND",
        "F087LIST_AGE",
        "F097INT_BURDEN",
        "F074BETA_20D",
        "F022GPTA",
        "F044RSQR20",
        "F054RECEIVABLE_RATIO",
        "F091CF_VOL",
        "F053RD_INTENSITY",
        "F006MOMENTUM",
        "F009LEVERAGE",
        "F050ROA",
        "F094CAPEX_INT",
    )

    meta_cols: Sequence[str] = (
        "industry_sw",
        "list_date",
        "ret_daily",
        "1d_next_raw",
    )

    # Per-model feature overrides. None = all models use feature_cols.
    # Example: {"lightgbm": ("F016MAXRET","F017IVOL",), "dlinear": ("F001SIZE",)}
    model_feature_cols: dict[str, tuple[str, ...]] | None = None

    # Per-model sign flips (applied before training). Does NOT modify factor panel.
    # Example: {"dlinear": {"F001SIZE": -1, "F003LIQUIDITY": -1}}
    model_feature_signs: dict[str, dict[str, int]] | None = None

    # Dynamic-IC factor gate (V3). None = the gate is not built at all, which is
    # the current production behaviour and keeps this code path zero-regression.
    dynamic_ic: DynamicICConfig | None = None

    # Stage-3 test opening for sealed-test runs.  When set, the model is loaded
    # from this artifact instead of being trained, and the *unchanged*
    # predict/evaluate code below runs.  Default None = train normally, so the
    # original (non-sealed) path is untouched.
    #
    # The artifact is family-specific, and it must be the one the sealed run
    # actually predicted with:
    #   torch : the selected state_dict (``*_best_composite.pt`` when present,
    #           else ``*_best_icir.pt``, else the bare ``<Class>.pt``)
    #   tree  : the truncated booster ``<Class>_best<n>.txt`` (best_n is encoded
    #           in the name, so the n-scan selection does not have to be replayed)
    open_test_from_checkpoint: str | None = None

    # Per-model one-hot expansion.  Column → dummies, fit on train, applied to
    # all splits.  Columns listed here MUST be present in the raw panel (they
    # are force-loaded via _active_column_set) but are removed from the feature
    # list and replaced by the dummy columns.
    # Example: {"dlinear": ["F055IND"]}
    one_hot_features: dict[str, list[str]] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Model pool
    # ------------------------------------------------------------------
    # Full model pool used by the main project benchmark.
    supported_model_names: Sequence[str] = (
        "lightgbm",
        "xgboost",
        "dlinear",
        "gated_dwtcn",
        "itransformer",
        "tsmixer",
    )

    # Implemented but not part of the current main five-model benchmark.
    experimental_model_names: Sequence[str] = (
        "patchtst",
    )

    # Models activated in the current run.
    #
    # Default:
    #   Only LightGBM + DLinear are active for speed, stability, and cleaner
    #   comparison while the data/factor pipeline is still being refined.
    #
    # To restore the full five-model benchmark, set:
    #   model_names = (
    #       "lightgbm", "xgboost", "dlinear", "itransformer", "tsmixer"
    #   )
    model_names: Sequence[str] = (
        "lightgbm",
        "dlinear",
    )

    # Explicit date boundaries (half-open [start,end)). Overrides split_ratio.
    # Format: (train_start, train_end, valid_start, valid_end, test_start, test_end)
    date_boundaries: tuple[str, str, str, str, str, str] | None = None
    purge_days: int = 6
    target_horizon_days: int = 5

    # These are filled by the date split function during the run.
    train_end: str = ""
    valid_end: str = ""

    # Tabular n_tree scan grid: candidates from n_scan_min to total trees,
    # stepping by n_scan_step.  Fine grid (300..N by 100) since 2026-08-12:
    # the old 500-step grid clipped the true peak at the lower endpoint
    # (best_n=1500 was a boundary artifact; fine scan found 550-700).
    n_scan_min: int = 300
    n_scan_step: int = 100
    # Optional cap on the scan grid's upper end.  None = the fitted booster's
    # total tree count, which is always appended to the grid, so the step alone
    # can never exclude it.  The cap is also DERIVED INTO lightgbm n_estimators by
    # the walk-forward driver and enforced by check_trees_within_span, so capping
    # the scan lowers the training cost instead of leaving trees trained and
    # unscored.  A peak above the cap is still unreachable, so a best_n landing
    # exactly on the cap is reported as a warning.
    n_scan_max: int | None = None
    # Tabular best_n selection metric: "total_return" (valid 1d Top50 net
    # return, legacy), "rank_ic5" / "ic5" / "rank_ic_ir5" (5d-label
    # statistics, consistent with the training target).
    tabular_scan_metric: str = "total_return"

    # Optional training-sample time weighting for tabular models.
    #   None                       -> no weighting (current behavior)
    #   "b1_2022_2024_0.3"         -> 2022-01-01 ~ 2024-02-22 weight 0.3, else 1.0
    #   "w2_exclude_2022_2024"     -> same window weight 0.0 (hard-exclude proxy)
    #   "b3_halflife_3y"           -> exponential decay w=2^(-age_years/3)
    # Weights are normalized to mean 1.0 before training.
    sample_weight_scheme: str | None = None

    # Physical drop of a training-date window [start, end) (half-open).
    # Applied to the training frame only after splitting; valid/test/returns
    # and ensemble inputs are unaffected.
    drop_train_window: tuple[str, str] | None = None

    # ------------------------------------------------------------------
    # General experiment settings
    # ------------------------------------------------------------------
    # Lock the dataset end-date for stable benchmarking.  When set, rows
    # after this date are dropped before splitting.  Empty string = use all data.
    end_date: str = ""

    # Lock the dataset start-date.  When set, rows before this date are
    # dropped before splitting, so a fixed calendar window (e.g. ten years)
    # can be evaluated without touching the panel file.
    start_date: str = ""

    # Date split ratio: (train, valid, test). Must sum to 1.0.
    split_ratio: Sequence[float] = (0.6, 0.2, 0.2)

    seed: int = 140503
    top_n: int = 50
    periods_per_year: int = 252

    # ------------------------------------------------------------------
    # Default torch training settings
    # ------------------------------------------------------------------
    # These are fallback defaults. Per-model overrides are stored in
    # model_params below.
    seq_len: int = 20
    torch_epochs: int = 10
    torch_patience: int = 1
    torch_batch_size: int = 4096
    # Sequence dataset construction: "lazy" keeps a shared 2D feature store and
    # cuts windows on demand (low memory); "eager" materializes the full
    # [N, seq, F] array (legacy, small tests only).
    sequence_build_mode: str = "lazy"
    torch_learning_rate: float = 7.5e-4
    torch_weight_decay: float = 0.0
    torch_device: str = "auto"

    # Per-model training overrides.
    #
    # Later, src/experiment/model_factory.py will provide:
    #   get_model_params(model_name, config)
    #
    # That function should merge:
    #   default torch settings + model-specific overrides.
    model_params: dict[str, dict[str, Any]] = field(default_factory=lambda: {
        # Tree model parameters (used by model_factory.build_experiment_model)
        "lightgbm": {
            "n_estimators": 500,
            "learning_rate": 0.01,
            "num_leaves": 31,
            "early_stopping_rounds": 50,
        },
        "xgboost": {
            "n_estimators": 500,
            "max_depth": 5,
            "learning_rate": 0.01,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
        # Torch model parameters (override torch defaults above)
        "dlinear": {
            "seq_len": 20,
            "epochs": 80,
            "lr": 2e-4,
            "wd": 5e-5,
            "patience": 10,
            "ind_rank": 8,
        },
        "gated_dwtcn": {
            "seq_len": 20,
            "epochs": 35,
            "lr": 3e-4,
            "wd": 0.0,
            "patience": 10,
            "kernel_size": 3,
            "dilations": (1, 2, 4),
            "hidden_dim": 32,
            "gate_rank": 20,
            "dropout": 0.1,
        },
        "itransformer": {
            "seq_len": 40,
            "epochs": 10,
            "lr": 1e-4,
            "wd": 0.0,
            "patience": 2,
        },
        "tsmixer": {
            "seq_len": 40,
            "epochs": 15,
            "lr": 4e-3,
            "wd": 0.0,
            "patience": 2,
        },
        "patchtst": {
            "seq_len": 40,
            "epochs": 10,
            "lr": 1e-4,
            "wd": 0.0,
            "patience": 2,
        },
    })

    predict_batch_size: int = 8192

    # ------------------------------------------------------------------
    # Outputs
    # ------------------------------------------------------------------
    output_dir: str = str(experiment_dir("experiment_001"))
    report_path: str = str(experiment_report("experiment_001"))

    # ------------------------------------------------------------------
    # Lightweight validation
    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        """Validate obvious configuration mistakes early."""

        allowed_models = set(self.supported_model_names) | set(self.experimental_model_names)
        unknown_models = [m for m in self.model_names if m not in allowed_models]
        if unknown_models:
            raise ValueError(
                "Unknown model name(s): "
                f"{unknown_models}. Allowed models are: {sorted(allowed_models)}"
            )

        duplicated_features = _find_duplicates(self.feature_cols)
        if duplicated_features:
            raise ValueError(f"Duplicated feature columns: {duplicated_features}")

        if self.top_n <= 0:
            raise ValueError(f"top_n must be positive, got {self.top_n}")

        if self.periods_per_year <= 0:
            raise ValueError(
                f"periods_per_year must be positive, got {self.periods_per_year}"
            )

        if self.seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {self.seq_len}")

        if self.torch_batch_size <= 0:
            raise ValueError(
                f"torch_batch_size must be positive, got {self.torch_batch_size}"
            )

        if self.predict_batch_size <= 0:
            raise ValueError(
                f"predict_batch_size must be positive, got {self.predict_batch_size}"
            )
        
        if self.backtest_return_mode not in {"column", "next_target"}:
            raise ValueError(
                "backtest_return_mode must be one of {'column', 'next_target'}, "
                f"got {self.backtest_return_mode}"
            )

        if self.sequence_build_mode not in {"lazy", "eager"}:
            raise ValueError(
                "sequence_build_mode must be one of {'lazy', 'eager'}, "
                f"got {self.sequence_build_mode}"
            )

        if self.open_test_from_checkpoint is not None:
            if not str(self.open_test_from_checkpoint).strip():
                raise ValueError(
                    "open_test_from_checkpoint must be a non-empty artifact path"
                )

        if len(self.split_ratio) != 3:
            raise ValueError(
                f"split_ratio must have three values: train, valid, test. "
                f"Got {self.split_ratio}"
            )

        if any(x <= 0 for x in self.split_ratio):
            raise ValueError(
                f"All split_ratio values must be positive. Got {self.split_ratio}"
            )

        ratio_sum = float(sum(self.split_ratio))
        if abs(ratio_sum - 1.0) > 1e-8:
            raise ValueError(
                f"split_ratio must sum to 1.0. Got {self.split_ratio}, sum={ratio_sum}"
            )

        if self.date_boundaries is not None:
            if len(self.date_boundaries) != 6:
                raise ValueError(
                    f"date_boundaries must have exactly 6 values, "
                    f"got {len(self.date_boundaries)}"
                )
        if self.purge_days < 0:
            raise ValueError(f"purge_days must be >= 0, got {self.purge_days}")
        if self.target_horizon_days < 0:
            raise ValueError(
                f"target_horizon_days must be >= 0, got {self.target_horizon_days}"
            )

        if self.dynamic_ic is not None and self.dynamic_ic.enabled:
            registered = set(self.dynamic_ic.candidates)
            global_features = set(self.feature_cols)
            for model_name, cols in (self.model_feature_cols or {}).items():
                if model_name not in set(self.model_names):
                    continue
                global_features |= set(cols)
            required = set(self.dynamic_ic.required_candidates)
            missing = sorted(required - global_features)
            if missing:
                raise ValueError(
                    f"DynamicICConfig.candidates {missing} are absent from every "
                    "configured feature set. Fix the spelling, or declare them in "
                    "allow_absent_candidates when the absence is intended "
                    f"(registered candidates={sorted(registered)})."
                )

    @property
    def active_model_set(self) -> set[str]:
        """Return active model names as a set."""

        return set(self.model_names)

    @property
    def tabular_model_names(self) -> tuple[str, ...]:
        """
        Return active tabular models.

        This helper is intentionally lightweight. The authoritative model-family
        logic will later live in src/experiment/model_factory.py.
        """

        return tuple(
            m for m in self.model_names
            if m in {"lightgbm", "xgboost"}
        )

    @property
    def torch_model_names(self) -> tuple[str, ...]:
        """
        Return active torch sequence models.

        This helper is intentionally lightweight. The authoritative model-family
        logic will later live in src/experiment/model_factory.py.
        """

        return tuple(
            m for m in self.model_names
            if m in {"dlinear", "gated_dwtcn", "itransformer", "tsmixer", "patchtst"}
        )


def _find_duplicates(values: Sequence[str]) -> list[str]:
    """Return duplicate strings while preserving first duplicate encounter order."""

    seen: set[str] = set()
    duplicates: list[str] = []

    for value in values:
        if value in seen and value not in duplicates:
            duplicates.append(value)
        seen.add(value)

    return duplicates

