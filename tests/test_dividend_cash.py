"""Dividend cash flow: accrual at ex-date, receivable in NAV, cash on pay-date."""
import pandas as pd

from src.backtest.real_backtest import RealBacktestConfig, run_real_backtest

DAYS = pd.to_datetime(["2026-07-01", "2026-07-02", "2026-07-03", "2026-07-06"])


def _pred() -> pd.DataFrame:
    return pd.DataFrame({
        "time": DAYS,
        "stock_id": "000001",
        "y_pred": [1.0, 1.0, 1.0, 1.0],
        "rank_pct": [1.0, 1.0, 1.0, 1.0],
    })


def _prices() -> pd.DataFrame:
    return pd.DataFrame({
        "time": DAYS,
        "stock_id": "000001",
        "close": [10.0, 10.0, 10.0, 10.0],
        "pre_close": [10.0, 10.0, 10.0, 10.0],
    })


def _dividend() -> pd.DataFrame:
    return pd.DataFrame({
        "stock_id": ["000001"],
        "record_date": [pd.Timestamp("2026-07-02")],
        "ex_date": [pd.Timestamp("2026-07-03")],
        "pay_date": [pd.Timestamp("2026-07-06")],
        "cash_div_tax": [0.5],
        "stk_div": [0.0],
    })


def _config() -> RealBacktestConfig:
    return RealBacktestConfig(
        capital=100_000.0,
        max_stocks=1,
        pred_col="y_pred",
        position_sizing="budget",
        cash_ratio=0.98,
        commission_rate=0.0,
        min_commission=0.0,
        stamp_tax_rate=0.0,
        buy_slippage_bps={1: 0.0, 2: 0.0, 3: 0.0},
        sell_slippage_bps=0.0,
        buffer_exit_n=50,
        buffer_mode="fixed",
    )


def test_dividend_accrues_at_ex_date_and_pays_on_pay_date() -> None:
    base = run_real_backtest(_pred(), _prices(), config=_config())
    div = run_real_backtest(_pred(), _prices(), config=_config(), dividends=_dividend())

    shares = 9_800
    expected = shares * 0.5
    assert div["summary"]["dividend_events"] == 1
    assert abs(div["summary"]["dividend_cash_total"] - expected) < 1e-6
    assert abs(div["summary"]["dividend_receivable_end"]) < 1e-6

    equity = div["daily_equity"]
    base_equity = base["daily_equity"]
    ex_date = pd.Timestamp("2026-07-03")
    pay_date = pd.Timestamp("2026-07-06")
    assert abs((equity[ex_date] - base_equity[ex_date]) - expected) < 1e-6
    assert abs((equity[pay_date] - base_equity[pay_date]) - expected) < 1e-6
    # Cash is untouched on the ex-date; the receivable carries the value instead.
    assert div["daily_cash"][ex_date] == base["daily_cash"][ex_date]


def test_no_dividends_keeps_ledger_unchanged() -> None:
    base = run_real_backtest(_pred(), _prices(), config=_config())
    assert base["summary"]["dividend_events"] == 0
    assert base["summary"]["dividend_cash_total"] == 0.0


CROSS_DAYS = pd.to_datetime([
    "2026-10-27", "2026-10-28", "2026-10-29", "2026-10-30",
    "2026-11-05", "2026-11-06",
])


def _cross_pred() -> pd.DataFrame:
    return pd.DataFrame({
        "time": CROSS_DAYS,
        "stock_id": "000001",
        "y_pred": [1.0] * len(CROSS_DAYS),
        "rank_pct": [1.0] * len(CROSS_DAYS),
    })


def _cross_prices() -> pd.DataFrame:
    return pd.DataFrame({
        "time": CROSS_DAYS,
        "stock_id": "000001",
        "close": [10.0] * len(CROSS_DAYS),
        "pre_close": [10.0] * len(CROSS_DAYS),
    })


def test_cross_month_payout_lands_in_cash_in_next_month() -> None:
    dividend = pd.DataFrame({
        "stock_id": ["000001"],
        "record_date": [pd.Timestamp("2026-10-27")],
        "ex_date": [pd.Timestamp("2026-10-28")],
        "pay_date": [pd.Timestamp("2026-11-05")],
        "cash_div_tax": [0.135],
        "stk_div": [0.0],
    })
    base = run_real_backtest(_cross_pred(), _cross_prices(), config=_config())
    div = run_real_backtest(_cross_pred(), _cross_prices(), config=_config(),
                            dividends=dividend)

    expected = 9_800 * 0.135
    pay_date = pd.Timestamp("2026-11-05")
    ex_date = pd.Timestamp("2026-10-28")
    assert div["summary"]["dividend_events"] == 1
    assert abs(div["summary"]["dividend_cash_total"] - expected) < 1e-6
    assert abs(div["summary"]["dividend_receivable_end"]) < 1e-6

    # Before the ex-date nothing changes; afterwards the value sits in the
    # receivable (equity) rather than in cash until the pay-date.
    assert div["daily_equity"][CROSS_DAYS[0]] == base["daily_equity"][CROSS_DAYS[0]]
    for day in CROSS_DAYS[:4]:
        assert div["daily_cash"][day] == base["daily_cash"][day]
    for day in CROSS_DAYS[1:4]:
        assert abs((div["daily_equity"][day] - base["daily_equity"][day]) - expected) < 1e-6
    # The payout is credited in the following month.  Part of it may be
    # reinvested by the same-day rebalance, so the equity (not the cash line)
    # is the invariant: the dividend total is in the summary and the NAV gap
    # stays at `expected` from the ex-date onward.
    assert abs((div["daily_equity"][pay_date] - base["daily_equity"][pay_date]) - expected) < 1e-6
    assert abs((div["daily_equity"][ex_date] - base["daily_equity"][ex_date]) - expected) < 1e-6
    assert div["daily_cash"][pay_date] > div["daily_cash"][CROSS_DAYS[3]]


def test_buyer_after_record_date_is_not_entitled() -> None:
    dividend = pd.DataFrame({
        "stock_id": ["000001"],
        "record_date": [pd.Timestamp("2026-10-26")],
        "ex_date": [pd.Timestamp("2026-10-28")],
        "pay_date": [pd.Timestamp("2026-11-05")],
        "cash_div_tax": [0.135],
        "stk_div": [0.0],
    })
    div = run_real_backtest(_cross_pred(), _cross_prices(), config=_config(),
                            dividends=dividend)
    assert div["summary"]["dividend_events"] == 0
    assert div["summary"]["dividend_cash_total"] == 0.0


def test_unknown_stock_dividend_is_ignored() -> None:
    other = _dividend()
    other["stock_id"] = "600000"
    div = run_real_backtest(_pred(), _prices(), config=_config(), dividends=other)
    assert div["summary"]["dividend_events"] == 0
    assert div["summary"]["dividend_cash_total"] == 0.0
