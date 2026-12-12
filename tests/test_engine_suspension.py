import pandas as pd

from src.backtest.engine import TransactionCostConfig, run_backtest
from src.portfolio.weights import PortfolioConfig


def _top1():
    return PortfolioConfig(
        strategy="top_n", top_n=1, pred_col="y_pred", stock_col="stock_id"
    )


def _ret(date, stock, r):
    return {"date": date, "stock_id": stock, "return_1d": r}


def test_suspended_holding_cannot_rotate_capital():
    # Buy A on 01-01. On 01-02 A is suspended (no quote), so the switch to B
    # cannot happen; A must carry the 01-03 loss to 9.10.
    preds = pd.DataFrame(
        {
            "date": ["2020-01-01", "2020-01-02", "2020-01-03"],
            "stock_id": ["A", "B", "B"],
            "y_pred": [1.0, 1.0, 1.0],
        }
    )
    rets = pd.DataFrame(
        [
            _ret("2020-01-01", "A", 0.0),
            _ret("2020-01-01", "B", 0.0),
            _ret("2020-01-02", "B", 0.0),
            _ret("2020-01-03", "A", -0.09),
            _ret("2020-01-03", "B", 0.0),
        ]
    )
    out = run_backtest(
        preds,
        rets,
        _top1(),
        cost_config=TransactionCostConfig(buy_cost=0.0, sell_cost=0.0),
    )
    assert abs(out["daily_nav"].iloc[-1] - 0.91) < 1e-9
    held = out["daily_weights"].sum(axis=1)
    assert (held <= 1.0 + 1e-9).all()


def test_suspended_holding_does_not_buy_replacement():
    preds = pd.DataFrame(
        {
            "date": ["2020-01-01", "2020-01-02"],
            "stock_id": ["A", "B"],
            "y_pred": [1.0, 1.0],
        }
    )
    rets = pd.DataFrame(
        [
            _ret("2020-01-01", "A", 0.0),
            _ret("2020-01-01", "B", 0.0),
            _ret("2020-01-02", "B", 0.05),
            _ret("2020-01-03", "B", 0.0),
        ]
    )
    out = run_backtest(
        preds,
        rets,
        _top1(),
        cost_config=TransactionCostConfig(buy_cost=0.0, sell_cost=0.0),
    )
    # A is locked on 01-02, so 01-03 return is still A (0%); B's 5% is missed.
    assert abs(out["daily_returns_raw"].iloc[-1]) < 1e-12
