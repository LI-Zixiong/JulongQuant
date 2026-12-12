"""
Backtest engine for converting predictions into portfolio returns.
"""

from dataclasses import dataclass
from typing import Any

import pandas as pd
import numpy as np

from src.utils.backtest_metrics import (
    cumulative_nav,
    summarize_backtest,
)
from src.portfolio.weights import PortfolioConfig, build_portfolio_weights


@dataclass
class TransactionCostConfig:
    buy_cost: float = 0.0003
    sell_cost: float = 0.0008

    def __post_init__(self) -> None:
        if not (0.0 <= self.buy_cost < 1.0):
            raise ValueError(f"buy_cost must be in [0, 1), got {self.buy_cost}")
        if not (0.0 <= self.sell_cost < 1.0):
            raise ValueError(f"sell_cost must be in [0, 1), got {self.sell_cost}")

def _validate_backtest_inputs(
    pred_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    portfolio_config: PortfolioConfig,
    return_col: str,
    date_col: str,
    stock_col: str,
) -> None:
    """
    Validate backtest input DataFrames.
    """
    if not isinstance(pred_df, pd.DataFrame):
        raise TypeError(f"pred_df must be a DataFrame, got {type(pred_df).__name__}")

    if not isinstance(returns_df, pd.DataFrame):
        raise TypeError(
            f"returns_df must be a DataFrame, got {type(returns_df).__name__}"
        )

    if pred_df.empty:
        raise ValueError("pred_df must not be empty")

    if returns_df.empty:
        raise ValueError("returns_df must not be empty")

    if portfolio_config.stock_col != stock_col:
        raise ValueError(
            "portfolio_config.stock_col must match stock_col. "
            f"Got {portfolio_config.stock_col} vs {stock_col}."
        )

    required_pred_cols = [date_col, stock_col]

    if portfolio_config.strategy == "top_n":
        required_pred_cols.append(portfolio_config.pred_col)

    missing_pred_cols = [col for col in required_pred_cols if col not in pred_df.columns]
    if missing_pred_cols:
        raise ValueError(f"pred_df missing required columns: {missing_pred_cols}")

    required_return_cols = [date_col, stock_col, return_col]
    missing_return_cols = [
        col for col in required_return_cols if col not in returns_df.columns
    ]
    if missing_return_cols:
        raise ValueError(f"returns_df missing required columns: {missing_return_cols}")

    if pred_df[[date_col, stock_col]].isna().any().any():
        raise ValueError(f"pred_df contains missing values in {date_col}/{stock_col}")

    if returns_df[[date_col, stock_col, return_col]].isna().any().any():
        raise ValueError(
            f"returns_df contains missing values in {date_col}/{stock_col}/{return_col}"
        )

    return_values = returns_df[return_col].to_numpy(dtype=float)
    if not np.isfinite(return_values).all():
        raise ValueError(f"{return_col} contains NaN or Inf values")

    if pred_df.duplicated(subset=[date_col, stock_col]).any():
        raise ValueError(f"pred_df contains duplicated {date_col}-{stock_col} rows")

    if returns_df.duplicated(subset=[date_col, stock_col]).any():
        raise ValueError(
            f"returns_df contains duplicated {date_col}-{stock_col} rows"
        )

    pred_dates = pd.DatetimeIndex(pred_df[date_col].unique()).sort_values()
    return_dates = pd.DatetimeIndex(returns_df[date_col].unique()).sort_values()

    if pred_dates.empty or return_dates.empty:
        raise ValueError("pred_df and returns_df must contain valid dates")

    if pred_dates.min() >= return_dates.max():
        raise ValueError(
            "No valid next-period return date exists. "
            "At least one prediction date must be earlier than the last return date."
        )
    
def _get_next_return_date(
    signal_date: pd.Timestamp,
    return_dates: pd.DatetimeIndex,
) -> pd.Timestamp | None:
    """
    Find the next available return date strictly after the signal date.
    """
    position = return_dates.searchsorted(signal_date, side="right")

    if position >= len(return_dates):
        return None

    return pd.Timestamp(return_dates[position])


def _locked_weights(
    previous_weights: pd.Series | None,
    quotes_on_date: pd.Series,
) -> pd.Series:
    """Held weights whose stock has no quote on the signal date.

    Trades fill at the signal-date close, so such holdings cannot be sold and
    must keep earning the next window's return instead of being reallocated.
    """
    if previous_weights is None or previous_weights.empty:
        return pd.Series(dtype=float)
    quoted = quotes_on_date.index
    locked = previous_weights[~previous_weights.index.isin(quoted)].astype(float)
    return locked


def _compute_period_return(
    weights: pd.Series,
    next_returns: pd.Series,
    signal_date: pd.Timestamp,
    return_date: pd.Timestamp,
) -> float:
    """
    Compute one-period portfolio return using selected weights and next returns.

    Stocks absent from *next_returns* are treated as suspended on the return
    date: they earn 0 (no quote, capital locked). Verified rare (~0.1% of
    stock-days in the 2015-2026 panel). Rows that exist but carry NaN are a
    data error and still raise.
    """
    if weights.empty:
        raise ValueError("weights must not be empty")

    missing_stocks = weights.index.difference(next_returns.index)
    present_stocks = weights.index.intersection(next_returns.index)
    present_returns = next_returns.reindex(present_stocks).astype(float)
    if present_returns.isna().any():
        bad = list(present_returns[present_returns.isna()].index[:10])
        raise ValueError(
            "NaN next-period returns for present stocks. "
            f"signal_date={signal_date}, return_date={return_date}, "
            f"stocks={bad}"
        )
    if len(missing_stocks) > 0:
        print(
            f"  [warn] T+1 suspension on {return_date.date()}: "
            f"{len(missing_stocks)} stock(s) earn 0: {list(missing_stocks[:5])}"
        )
    aligned_returns = next_returns.reindex(weights.index).fillna(0.0).astype(float)

    return float((weights * aligned_returns).sum())


def _rebalance_amounts(
    target_weights: pd.Series,
    pretrade_weights: pd.Series | None,
) -> tuple[float, float, float]:
    """Return buy, sell and reported one-way turnover fractions."""
    target = target_weights.astype(float)
    if pretrade_weights is None:
        buy = float(target.clip(lower=0.0).sum())
        return buy, 0.0, buy
    previous = pretrade_weights.astype(float)
    all_assets = target.index.union(previous.index)
    delta = (
        target.reindex(all_assets).fillna(0.0)
        - previous.reindex(all_assets).fillna(0.0)
    )
    buy = float(delta.clip(lower=0.0).sum())
    sell = float((-delta.clip(upper=0.0)).sum())
    return buy, sell, 0.5 * (buy + sell)


def _drift_weights(
    target_weights: pd.Series,
    next_returns: pd.Series,
    signal_date: pd.Timestamp,
    return_date: pd.Timestamp,
) -> pd.Series:
    """Mark target weights through the holding-period return."""
    present = target_weights.index.intersection(next_returns.index)
    present_returns = next_returns.reindex(present).astype(float)
    if present_returns.isna().any():
        stocks = list(present_returns[present_returns.isna()].index[:10])
        raise ValueError(
            "NaN next-period returns for present stocks. "
            f"signal_date={signal_date}, return_date={return_date}, stocks={stocks}"
        )
    # Suspended stocks (absent) earn 0, matching _compute_period_return.
    aligned = next_returns.reindex(target_weights.index).fillna(0.0).astype(float)
    marked = target_weights * (1.0 + aligned)
    value = float(marked.sum())
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"Invalid portfolio value on {return_date}: {value}")
    drifted = (marked / value).astype(float)
    drifted.name = return_date
    return drifted

def run_backtest(
    pred_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    portfolio_config: PortfolioConfig,
    return_col: str = "return_1d",
    date_col: str = "date",
    stock_col: str = "stock_id",
    periods_per_year: int = 252,
    cost_config: TransactionCostConfig | None = None,
) -> dict[str, Any]:
    """
    Run a simple next-period portfolio backtest.

    Assumption:
    - Predictions on signal_date are used to build a portfolio at that date.
    - The portfolio earns returns on the next available return_date.
    - If cost_config is provided, transaction costs are subtracted from daily returns
      and reflected in NAV, summary, and Sharpe ratio.
    """
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")

    pred_work = pred_df.copy()
    returns_work = returns_df.copy()

    pred_work[date_col] = pd.to_datetime(pred_work[date_col])
    returns_work[date_col] = pd.to_datetime(returns_work[date_col])

    pred_work[stock_col] = pred_work[stock_col].astype(str)
    returns_work[stock_col] = returns_work[stock_col].astype(str)

    _validate_backtest_inputs(
        pred_df=pred_work,
        returns_df=returns_work,
        portfolio_config=portfolio_config,
        return_col=return_col,
        date_col=date_col,
        stock_col=stock_col,
    )

    return_dates = pd.DatetimeIndex(returns_work[date_col].unique()).sort_values()

    return_lookup = {
        pd.Timestamp(date): group.set_index(stock_col)[return_col].astype(float)
        for date, group in returns_work.groupby(date_col, sort=False)
    }

    period_returns: dict[pd.Timestamp, float] = {}
    weights_records: list[pd.Series] = []
    weight_dates: list[pd.Timestamp] = []
    turnover_values: dict[pd.Timestamp, float] = {}
    cost_values: dict[pd.Timestamp, float] = {}
    signal_to_return: dict[pd.Timestamp, pd.Timestamp] = {}
    end_weights_records: list[pd.Series] = []

    previous_weights: pd.Series | None = None

    for signal_date, daily_pred in pred_work.groupby(date_col, sort=True):
        signal_date = pd.Timestamp(signal_date)

        return_date = _get_next_return_date(
            signal_date=signal_date,
            return_dates=return_dates,
        )

        if return_date is None:
            continue

        if return_date in period_returns:
            raise ValueError(
                f"Multiple signal dates map to the same return_date={return_date}. "
                "Please check prediction dates."
            )

        next_returns = return_lookup[return_date]

        weights = build_portfolio_weights(
            pred_df=daily_pred,
            config=portfolio_config,
            previous_weights=previous_weights,
        )

        # Trades happen at signal-date close: a holding without a quote on the
        # signal date cannot be sold and must earn the next window's return.
        signal_quotes = return_lookup.get(signal_date, pd.Series(dtype=float))
        locked = _locked_weights(previous_weights, signal_quotes)
        tradable = weights.drop(index=locked.index, errors="ignore").astype(float)
        free_weight = max(0.0, 1.0 - float(locked.sum()))
        if tradable.sum() > 0.0 and free_weight > 0.0:
            tradable = tradable / float(tradable.sum()) * free_weight
        else:
            tradable = pd.Series(dtype=float)
        if len(locked) > 0:
            print(
                f"  [warn] suspended holdings on {signal_date.date()}: "
                f"{len(locked)} stock(s) locked, {locked.sum():.2%} of capital"
            )
        weights = pd.concat([tradable, locked]).sort_index()

        period_return = _compute_period_return(
            weights=weights,
            next_returns=next_returns,
            signal_date=pd.Timestamp(signal_date),
            return_date=return_date,
        )

        buy_amount, sell_amount, turnover = _rebalance_amounts(
            target_weights=weights, pretrade_weights=previous_weights,
        )
        period_cost = (
            buy_amount * cost_config.buy_cost + sell_amount * cost_config.sell_cost
            if cost_config is not None else 0.0
        )
        end_weights = _drift_weights(
            weights, next_returns, signal_date, return_date,
        )

        period_returns[return_date] = period_return
        turnover_values[signal_date] = turnover
        cost_values[return_date] = period_cost
        signal_to_return[signal_date] = return_date

        weights.name = signal_date
        weights_records.append(weights)
        weight_dates.append(signal_date)
        end_weights_records.append(end_weights)

        previous_weights = end_weights

    if not period_returns:
        raise ValueError("No valid backtest periods were generated")

    daily_returns_raw = pd.Series(period_returns).sort_index()
    daily_returns_raw.name = "strategy_return"

    daily_turnover = pd.Series(turnover_values).sort_index()
    daily_turnover.name = "turnover"

    if cost_config is not None:
        cost_by_return = pd.Series(cost_values, dtype=float).sort_index()
        daily_returns = daily_returns_raw - cost_by_return
        daily_returns.name = "strategy_return_net"
        result = {
            "daily_returns": daily_returns,
            "daily_returns_raw": daily_returns_raw,
            "daily_costs": cost_by_return.rename("transaction_cost"),
        }
    else:
        daily_returns = daily_returns_raw
        result = {
            "daily_returns": daily_returns,
        }

    daily_nav = cumulative_nav(daily_returns)
    daily_nav.name = "nav"

    daily_weights = pd.DataFrame(weights_records, index=weight_dates).sort_index()
    daily_weights.index.name = date_col
    daily_end_weights = pd.DataFrame(
        end_weights_records,
        index=[signal_to_return[d] for d in weight_dates],
    ).sort_index()
    daily_end_weights.index.name = date_col

    summary = summarize_backtest(
        returns=daily_returns,
        periods_per_year=periods_per_year,
    )

    summary["mean_turnover"] = float(daily_turnover.mean())
    summary["total_turnover"] = float(daily_turnover.sum())

    result["summary"] = summary
    result["daily_nav"] = daily_nav
    result["daily_weights"] = daily_weights
    result["daily_end_weights"] = daily_end_weights
    result["daily_turnover"] = daily_turnover

    return result

if __name__ == "__main__":
    sample_pred = pd.DataFrame(
        {
            "date": [
                "2020-01-01",
                "2020-01-01",
                "2020-01-01",
                "2020-01-02",
                "2020-01-02",
                "2020-01-02",
            ],
            "stock_id": ["A", "B", "C", "A", "B", "C"],
            "y_pred": [0.03, 0.01, 0.02, 0.00, 0.04, 0.02],
        }
    )

    sample_returns = pd.DataFrame(
        {
            "date": [
                "2020-01-02",
                "2020-01-02",
                "2020-01-02",
                "2020-01-03",
                "2020-01-03",
                "2020-01-03",
            ],
            "stock_id": ["A", "B", "C", "A", "B", "C"],
            "return_1d": [0.01, -0.02, 0.03, -0.01, 0.04, 0.02],
        }
    )

    config = PortfolioConfig(
        strategy="top_n",
        top_n=2,
        pred_col="y_pred",
        stock_col="stock_id",
    )

    result = run_backtest(
        pred_df=sample_pred,
        returns_df=sample_returns,
        portfolio_config=config,
        return_col="return_1d",
        date_col="date",
        stock_col="stock_id",
    )

    print("Summary:")
    print(result["summary"])

    print("\nDaily returns:")
    print(result["daily_returns"])

    print("\nDaily NAV:")
    print(result["daily_nav"])

    print("\nDaily weights:")
    print(result["daily_weights"])

    print("\nDaily turnover:")
    print(result["daily_turnover"])
