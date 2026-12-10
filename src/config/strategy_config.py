"""Load the (git-ignored) strategy configuration.

The file holds model names, account leg composition, cost assumptions, veto and
timing switches. It is deliberately not committed: it encodes the live strategy.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

DEFAULT_PATH = Path("configs/strategy.json")
ENV_VAR = "JULONG_STRATEGY_CONFIG"


def config_path(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path)
    return Path(os.environ.get(ENV_VAR, DEFAULT_PATH))


def load_strategy(path: str | Path | None = None) -> dict[str, Any]:
    p = config_path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"strategy config not found: {p}. "
            f"Copy configs/strategy.example.json to configs/strategy.json (never commit it)."
        )
    return json.loads(p.read_text(encoding="utf-8"))


def account(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    accounts = cfg.get("accounts", {})
    for key, value in accounts.items():
        if key.lower() == name.lower():
            return {"name": key, **value}
    raise KeyError(f"account {name!r} not in strategy config (have: {list(accounts)})")
