"""Legacy imports for the live account ledger and scoring pipeline."""

from src.data.keys import normalize_keys
from src.pipeline.account_prices import OPTIONAL_PRICE_COLUMNS, load_prices
from src.portfolio.live_scores import MODELS, _combine_leg_score, apply_price_veto, load_live_predictions
from src.portfolio.scoring import smooth_predictions
from src.reporting import live_ledger as _implementation
from src.reporting.live_ledger import build_ledger


def __getattr__(name: str):
    return getattr(_implementation, name)
