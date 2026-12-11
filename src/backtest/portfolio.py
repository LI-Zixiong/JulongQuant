"""Portfolio construction. Compatibility imports retain the legacy module path."""
from src.portfolio.weights import *  # noqa: F401,F403
from src.portfolio import weights as _implementation


def __getattr__(name: str):
    return getattr(_implementation, name)
