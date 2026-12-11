"""Account execution and the historical replay entry point. Compatibility imports retain the legacy module path."""
from src.account.execution import *  # noqa: F401,F403
from src.account import execution as _implementation


def __getattr__(name: str):
    return getattr(_implementation, name)


if __name__ == "__main__":
    import sys

    from src.config.paths import EVIDENCE, LEGACY_UNIFIED_DAILY
    from pathlib import Path

    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src.data.keys import normalize_keys

    pred_path = EVIDENCE / "bayes_scores_test.parquet"
    if not pred_path.exists():
        print("No bayes scores found — run full_eval first")
        sys.exit(0)

    print("Loading data...")
    scores = pd.read_parquet(pred_path)
    scores = normalize_keys(scores)
    print(f"  scores: {len(scores):,} rows, {scores['time'].nunique()} dates")

    # Minimal columns for close-close execution.
    price_cols = ["time", "stock_id", "close", "pre_close"]
    panel_path = LEGACY_UNIFIED_DAILY
    prices = pd.read_parquet(panel_path, columns=price_cols)
    prices = normalize_keys(prices)
    prices["time"] = pd.to_datetime(prices["time"])
    print(f"  prices: {len(prices):,} rows, {prices['time'].nunique()} dates")

    config = RealBacktestConfig(
        capital=200_000,
        position_sizing="budget",
        cash_ratio=0.98,
        max_stocks=50,
        commission_rate=0.0003,
        stamp_tax_rate=0.0005,
        min_commission=0.0,
        buy_slippage_bps={1: 3, 2: 5, 3: 8},
        sell_slippage_bps=3,
    )
    result = run_real_backtest(scores, prices, config)
    s = result["summary"]

    print("\n=== Account Real Backtest (T signal → T close buy → T+1 close sell) ===")
    print(f"  Sharpe:             {s['sharpe_ratio']:.4f}")
    print(f"  NAV:                {s['final_nav']:.4f}")
    print(f"  Final equity:       {s['final_equity']:,.0f} CNY")
    print(f"  Total PnL:          {s['total_pnl']:,.0f} CNY")
    print(f"  MaxDD:              {s['max_drawdown']:.1%}")
    print(f"  AnnualRet:          {s['annualized_return']:.1%}")
    print(f"  Mean positions:     {s['mean_n_positions']:.1f}")
    print(f"  Max positions:      {s['max_n_positions']}")
    print(f"  Mean buys/day:      {s['mean_n_buys']:.1f}")
    print(f"  Mean sells/day:     {s['mean_n_sells']:.1f}")
    print(f"  Mean capital used:  {s['mean_capital_used']:,.0f} CNY ({s['mean_capital_used_pct']:.1%})")
    print(f"  Mean market value:  {s['mean_market_value']:,.0f} CNY ({s['mean_market_value_pct']:.1%})")
    print(f"  Mean cash:          {s['mean_cash']:,.0f} CNY ({s['mean_cash_pct']:.1%})")
    print(f"  Mean filtered buys: {s['mean_filtered']:.1f} stocks/day")
    print(f"  Blocked sells:      {s['total_blocked_sells']} total")
    print(f"  Open positions end: {s['open_positions_at_end']}")
