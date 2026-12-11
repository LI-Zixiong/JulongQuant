"""Load the (git-ignored) strategy configuration.

The file holds model names, account leg composition, cost assumptions, veto and
timing switches. It is deliberately not committed: it encodes the live strategy.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "configs" / "strategy.json"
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
    try:
        values = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{p}: expected a JSON object; {exc}") from exc
    if not isinstance(values, dict):
        raise ValueError(f"{p}: expected a JSON object at the root")
    return values


def account(cfg: dict[str, Any], name: str) -> dict[str, Any]:
    accounts = cfg.get("accounts", {})
    for key, value in accounts.items():
        if key.lower() == name.lower():
            return {"name": key, **value}
    raise KeyError(f"account {name!r} not in strategy config (have: {list(accounts)})")


LIVE_ACCOUNT_NAMES = {"flash": "JLQ-4.1-Flash", "pro": "JLQ-4.1-Pro"}


@dataclass(frozen=True)
class AccountSettings:
    models: tuple[str, ...]
    output_dir: Path
    buffer_exit_n: int
    buffer_mode: str
    leg_weights: dict[str, float] | None
    tier1_only: bool
    timing_csv: Path | None


@dataclass(frozen=True)
class CostSettings:
    commission_rate: float
    min_commission: float
    stamp_tax_rate: float
    buy_slippage_bps: tuple[float, float, float]
    sell_slippage_bps: float
    cash_ratio: float


@dataclass(frozen=True)
class VetoSettings:
    enabled: bool
    path: Path | None
    quantile: float


@dataclass(frozen=True)
class TimingSettings:
    enabled: bool
    csv: Path | None
    generated_csv: Path


@dataclass(frozen=True)
class RegimeSettings:
    csv: Path
    defense_score: float | None
    danger_ratio: float
    recovery_steps: int


@dataclass(frozen=True)
class PredictionSettings:
    checkpoint_models: tuple[str, ...]
    extra_models: tuple[str, ...]
    track_start: date


@dataclass(frozen=True)
class OutputSettings:
    size_panel: Path
    ff5_panel: Path
    account_monitor: Path
    risk_snapshot: Path
    website_dir: Path
    regime_plot: Path


@dataclass(frozen=True)
class LiveStrategySettings:
    exp_dir: Path
    price_path: Path
    dividend_path: Path | None
    live_store_root: Path | None
    start: date
    capital: float
    top_n: int
    smooth_window: int
    accounts: dict[str, AccountSettings]
    costs: CostSettings
    veto: VetoSettings
    timing: TimingSettings
    regime: RegimeSettings
    prediction: PredictionSettings
    outputs: OutputSettings

    def account(self, alias: str) -> AccountSettings:
        return self.accounts[alias]


@dataclass(frozen=True)
class _Section:
    values: dict[str, Any]
    path: Path
    prefix: str = ""

    def error(self, key: str, expected: str, problem: str) -> ValueError:
        return ValueError(f"{self.path}: {self.prefix}{key}: expected {expected}; {problem}")

    def require(self, key: str, kind: type, *, nullable: bool = False) -> Any:
        expected = {"dict": "object", "list": "array", "float": "finite number"}.get(
            kind.__name__, kind.__name__,
        )
        if nullable:
            expected += " or null"
        if key not in self.values:
            raise self.error(key, expected, "missing key")
        value = self.values[key]
        if value is None and nullable:
            return None
        if kind is float:
            matches = type(value) in (int, float) and math.isfinite(value)
        else:
            matches = type(value) is kind
        if not matches or (kind is str and not value.strip()):
            raise self.error(key, expected, f"invalid value {value!r}")
        return value

    def section(self, key: str) -> _Section:
        return _Section(self.require(key, dict), self.path, f"{self.prefix}{key}.")

    def pathname(self, key: str, *, nullable: bool = False) -> Path | None:
        value = self.require(key, str, nullable=nullable)
        return None if value is None else Path(value)

    def day(self, key: str) -> date:
        value = self.require(key, str)
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise self.error(key, "ISO date (YYYY-MM-DD)", f"invalid value {value!r}") from exc

    def models(self, key: str, *, allow_empty: bool = False) -> tuple[str, ...]:
        values = self.require(key, list)
        if not all(type(tag) is str and tag.strip() for tag in values):
            raise self.error(key, "array of model tags (str)", "invalid model tag")
        if (not values and not allow_empty) or len(set(values)) != len(values):
            raise self.error(key, "nonempty array of unique model tags" if not allow_empty
                             else "array of unique model tags", "empty or repeated tags")
        return tuple(values)


def _account_settings(section: _Section) -> AccountSettings:
    models = section.models("models")
    weights = section.require("leg_weights", dict, nullable=True)
    if weights is not None:
        field = section.section("leg_weights")
        unknown = set(weights) - set(models)
        if unknown:
            raise section.error("leg_weights", "mapping of selected model tags to numbers",
                                f"unknown tags {sorted(unknown)}")
        weights = {tag: field.require(tag, float) for tag in models}
        if not any(weight > 0.0 for weight in weights.values()):
            raise section.error("leg_weights", "mapping with a positive effective weight",
                                "all effective weights are zero or negative")
    buffer_mode = section.require("buffer_mode", str)
    if buffer_mode not in {"fixed", "expand"}:
        raise section.error("buffer_mode", "'fixed' or 'expand' (str)", repr(buffer_mode))
    return AccountSettings(
        models=models, output_dir=section.pathname("output_dir"),
        buffer_exit_n=section.require("buffer_exit_n", int), buffer_mode=buffer_mode,
        leg_weights=weights, tier1_only=section.require("tier1_only", bool),
        timing_csv=section.pathname("timing_csv", nullable=True),
    )


def load_live_strategy(path: str | Path | None = None) -> LiveStrategySettings:
    """Validate a live replay config. Legacy callers may still load raw metadata."""
    path = config_path(path)
    root = _Section(load_strategy(path), path)
    schema = root.require("schema_version", int)
    if schema != 1:
        raise root.error("schema_version", "1 (int)", f"unsupported version {schema}")
    accounts = root.section("accounts")
    account_keys = {key.casefold(): key for key in accounts.values}
    account_settings = {
        alias: _account_settings(accounts.section(account_keys.get(name.casefold(), name)))
        for alias, name in LIVE_ACCOUNT_NAMES.items()
    }

    cost = root.section("costs")
    slip = cost.require("buy_slippage_bps", list)
    if len(slip) != 3 or any(type(item) not in (int, float) or not math.isfinite(item)
                             for item in slip):
        raise cost.error("buy_slippage_bps", "array of three finite numbers", repr(slip))
    costs = CostSettings(
        cost.require("commission_rate", float), cost.require("min_commission", float),
        cost.require("stamp_tax_rate", float), tuple(slip),
        cost.require("sell_slippage_bps", float), cost.require("cash_ratio", float),
    )
    veto = root.section("veto")
    veto_settings = VetoSettings(
        veto.require("enabled", bool), veto.pathname("path", nullable=True),
        veto.require("quantile", float),
    )
    if not 0.0 <= veto_settings.quantile <= 1.0:
        raise veto.error("quantile", "number in [0, 1]", repr(veto_settings.quantile))
    if veto_settings.enabled and veto_settings.quantile and veto_settings.path is None:
        raise veto.error("path", "prediction path (str)", "veto is enabled")
    timing = root.section("timing")
    timing_settings = TimingSettings(
        timing.require("enabled", bool), timing.pathname("csv", nullable=True),
        timing.pathname("generated_csv"),
    )
    if timing_settings.enabled and timing_settings.csv is None and any(
        spec.timing_csv is None for spec in account_settings.values()
    ):
        raise timing.error("csv", "schedule path (str)", "timing is enabled without a schedule")
    regime = root.section("regime")
    prediction = root.section("prediction")
    output = root.section("outputs")
    return LiveStrategySettings(
        exp_dir=root.pathname("exp_dir"), price_path=root.pathname("price_path"),
        dividend_path=root.pathname("dividend_path", nullable=True),
        live_store_root=root.pathname("live_store_root", nullable=True),
        start=root.day("start"), capital=root.require("capital", float),
        top_n=root.require("top_n", int), smooth_window=root.require("smooth_window", int),
        accounts=account_settings, costs=costs, veto=veto_settings, timing=timing_settings,
        regime=RegimeSettings(
            regime.pathname("csv"), regime.require("defense_score", float, nullable=True),
            regime.require("danger_ratio", float), regime.require("recovery_steps", int),
        ),
        prediction=PredictionSettings(
            prediction.models("checkpoint_models"),
            prediction.models("extra_models", allow_empty=True),
            prediction.day("track_start"),
        ),
        outputs=OutputSettings(
            output.pathname("size_panel"), output.pathname("ff5_panel"),
            output.pathname("account_monitor"), output.pathname("risk_snapshot"),
            output.pathname("website_dir"), output.pathname("regime_plot"),
        ),
    )
