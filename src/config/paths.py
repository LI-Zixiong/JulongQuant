"""
Central path configuration for the entire project.

Single source of truth for *where* artifacts live.  Experiment identity
(which panel tag, which experiment number, which rebuild) stays at the call
site or in a script-level constant; this module only maps logical names to
physical locations.

Usage
-----
    from src.config.paths import CURRENT_PANEL_PATH, experiment_dir

    pd.read_parquet(CURRENT_PANEL_PATH)
    out = experiment_dir("experiment_900_mb_lgbm")

All paths are relative to the repository root because every entrypoint is run
from there (``python -m scripts...`` / ``python -m src...``); keeping them
relative preserves the strings recorded in existing run manifests.
"""

from __future__ import annotations

from pathlib import Path

# ── Roots ────────────────────────────────────────────────────────────────
DATASET = Path("dataset")
INPUT = DATASET / "input"
INPUT_TUSHARE = INPUT / "tushare"
INPUT_ORIGINAL_DATA = INPUT / "original_data"
RAW = DATASET / "raw"
RAW_TUSHARE = RAW / "tushare"
RAW_TUSHARE_INDEX_WEIGHT = RAW_TUSHARE / "index_weight"
PROCESSED = DATASET / "processed"
V2 = PROCESSED / "v2"
CACHE = DATASET / "cache"
LIVE = CACHE / "live"
OUTPUT = DATASET / "output"
CHECKS = OUTPUT / "checks"
REPORTS = Path("reports")
PICS = REPORTS / "pics"
EVIDENCE = REPORTS / "strategy_v1" / "jlq4_flash"          # JLQ-4-Flash
EVIDENCE_PRO = REPORTS / "strategy_v1" / "jlq4_pro"      # JLQ-4-Pro
EVIDENCE_ELITE_RETIRED = REPORTS / "strategy_v1" / "evidence_s3"
MDS = Path("mds")
LOGS = Path("logs")

# ── Training panel (106 factors, current 1500 universe) ──────────────────
PANEL_STEM = "factor_panel_106f_cur1500_static"
CURRENT_PANEL_TAG = "20261124"
PRODUCTION_PANEL_TAG = "20260906"
CURRENT_PANEL_END = "20261120"
PRODUCTION_PANEL_END = "2026-07-17"


def factor_panel_path(tag: str = CURRENT_PANEL_TAG) -> Path:
    """106-factor panel parquet for ``tag`` (e.g. ``20261124``)."""
    return V2 / f"{PANEL_STEM}_{tag}.parquet"


def factor_panel_metadata_path(tag: str = CURRENT_PANEL_TAG) -> Path:
    return V2 / f"{PANEL_STEM}_{tag}_metadata.json"


CURRENT_PANEL_PATH = factor_panel_path()
PRODUCTION_PANEL_PATH = factor_panel_path(PRODUCTION_PANEL_TAG)


def rebuild_dir(tag: str) -> Path:
    """Base-panel rebuild directory produced by ``scripts.dataset.build_base_panel``."""
    return V2 / f"rebuild_{tag}"


def unified_daily_path(tag: str | None = None) -> Path:
    """Daily base panel; ``tag`` selects a rebuild directory, None = legacy root."""
    return (rebuild_dir(tag) if tag else PROCESSED) / "unified_daily_panel.parquet"


def financial_quarterly_path(tag: str | None = None) -> Path:
    return (rebuild_dir(tag) if tag else PROCESSED) / "financial_quarterly_panel.parquet"


def dynamic_ic_cache_dir() -> Path:
    return V2 / "dynamic_ic"


# ── Experiment outputs ───────────────────────────────────────────────────
def experiment_dir(name: str) -> Path:
    return OUTPUT / name


def experiment_report(name: str) -> Path:
    return REPORTS / f"{name}.md"


def tuning_dirs(model: str) -> tuple[Path, Path]:
    return OUTPUT / "tuning" / f"{model}_v1", REPORTS / "tuning" / f"{model}_v1.md"


def checks_dir(name: str) -> Path:
    return CHECKS / name


# ── Live store & prediction ──────────────────────────────────────────────
DEFAULT_LIVE_STORE = LIVE
LIVE_UNIVERSE_SNAPSHOT = LIVE / "universe_snapshot.json"
LIVE_PULL_STATE = LIVE / "pull_state.json"
PRODUCTION_EXP_DIR = OUTPUT / "experiment_888"

# ── Market regime ────────────────────────────────────────────────────────
MARKET_REGIME_CSV = INPUT / "market_regime.csv"
MARKET_REGIME_PLOT = PICS / "market_regime.png"

# ── Legacy V1 artifacts (kept so old scripts stop hardcoding strings) ─────
_LEGACY_UNIFIED_DAILY_CANDIDATES = (
    PROCESSED / "unified_daily_panel.parquet",
    PROCESSED / "v2" / "unified_daily_panel.parquet",
)
LEGACY_UNIFIED_DAILY = next(
    (path for path in _LEGACY_UNIFIED_DAILY_CANDIDATES if path.exists()),
    _LEGACY_UNIFIED_DAILY_CANDIDATES[0],
)
LEGACY_FINANCIAL_QUARTERLY = PROCESSED / "financial_quarterly_panel.parquet"
LEGACY_FACTOR_PANEL = PROCESSED / "factor_panel_54_ind.parquet"
LEGACY_FACTOR_PANEL_1500 = PROCESSED / "factor_panel_1500_54_ind.parquet"
LEGACY_FACTOR_PANEL_24 = PROCESSED / "factor_panel_24_ind.parquet"
LEGACY_FACTOR_PANEL_24_METADATA = PROCESSED / "factor_panel_24_metadata.json"
LEGACY_DAILY_RAW = INPUT_TUSHARE / "daily_raw_panel.parquet"
LEGACY_FINANCIAL_DIR = INPUT_TUSHARE / "financial"
LEGACY_ADJ_FACTOR = INPUT_TUSHARE / "adj_factor_panel.parquet"
LEGACY_DISCLOSURE_DATES = INPUT_TUSHARE / "disclosure_dates.parquet"
LEGACY_HS300_INDEX = INPUT_ORIGINAL_DATA / "TRD_Index.csv"
CSMAR_DATA_DIR = INPUT_ORIGINAL_DATA
INDUSTRY_MAP = INPUT / "Aindustry.xlsx"

# Strategy V1 research artifacts (frozen; ``scripts/strategy/strategy.py``).
STRATEGY_V1_DIR = REPORTS / "strategy_v1"
STRATEGY_BEST_RIDGE_SCORE = STRATEGY_V1_DIR / "best_ridge_score_test.parquet"
STRATEGY_ENSEMBLE_RESULTS = STRATEGY_V1_DIR / "ensemble_results.csv"

