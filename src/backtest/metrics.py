"""Backtest metrics. Compatibility imports retain the legacy module path."""
from src.utils.backtest_metrics import *  # noqa: F401,F403
from src.utils import backtest_metrics as _implementation


def __getattr__(name: str):
    return getattr(_implementation, name)
