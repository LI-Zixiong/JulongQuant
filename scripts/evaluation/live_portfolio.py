"""Thin CLI wrapper — see :func:`src.backtest.live_account.build_ledger`.

Usage: python -m scripts.evaluation.live_portfolio
"""
from __future__ import annotations


import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


from src.reporting.live_ledger import build_ledger
from src.config.strategy_config import load_live_strategy


def _override(cli_value, config_value):
    return config_value if cli_value is None else cli_value


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay and save the live EW-rank-10d account")
    parser.add_argument("--start", default=None)
    parser.add_argument("--capital", type=float, default=None)
    parser.add_argument("--top-n", type=int, default=None)
    parser.add_argument("--smooth-window", type=int, default=None)
    parser.add_argument("--exp-dir", type=Path, default=None)
    parser.add_argument("--price-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="defaults to the account output_dir in configs/strategy.json")
    parser.add_argument("--commission-rate", type=float, default=None)
    parser.add_argument("--min-commission", type=float, default=None)
    parser.add_argument("--stamp-tax-rate", type=float, default=None)
    parser.add_argument("--buy-slippage-bps", type=float, nargs=3, metavar=("TIER1", "TIER2", "TIER3"),
                        default=None,
                        help="Three rank-tier buy slippages in bps")
    parser.add_argument("--sell-slippage-bps", type=float, default=None)
    parser.add_argument("--cash-ratio", type=float, default=None)
    parser.add_argument("--strategy", type=str, default="flash",
                        choices=("flash", "pro"),
                        help="select the flash or pro account from the strategy configuration")
    parser.add_argument("--buffer-exit-n", type=int, default=None)
    parser.add_argument("--buffer-mode", type=str, default=None)
    parser.add_argument("--tier1-only", action="store_true", default=None)
    parser.add_argument("--regime-csv", type=Path, default=None)
    parser.add_argument("--regime-defense-score", type=float, default=None)
    parser.add_argument("--regime-danger-ratio", type=float, default=None)
    parser.add_argument("--regime-recovery-steps", type=int, default=None)
    parser.add_argument("--timing-csv", type=Path, default=None,
                        help="optional per-day target equity ratio schedule "
                             "(src.backtest.timing); off by default")
    parser.add_argument("--dividend-path", type=Path, default=None,
                        help="Optional dividend events parquet (stock_id/record_date/ex_date/pay_date/cash_div_tax/stk_div)")
    parser.add_argument("--veto-quantile", type=float, default=None,
                        help="price-volume veto: assign the lowest score to the worst quantile")
    parser.add_argument("--models", type=str, default=None,
                        choices=("trio", "quad"),
                        help="legacy model alias; the selected account supplies the models")
    args = parser.parse_args()
    if args.models is not None:
        parser.error("--models is no longer supported: the account selected by --strategy "
                     "supplies its models in configs/strategy.json")

    cfg = load_live_strategy()
    acc = cfg.account(args.strategy)
    regime = cfg.regime
    costs = cfg.costs
    exp_dir = args.exp_dir or cfg.exp_dir
    defense_score = _override(args.regime_defense_score, regime.defense_score)
    veto_quantile = _override(args.veto_quantile, cfg.veto.quantile)
    veto_path = None
    if cfg.veto.enabled and veto_quantile and cfg.veto.path is not None:
        candidate = exp_dir / cfg.veto.path
        if candidate.exists():
            veto_path = candidate
        else:
            print(f"  [warn] configured veto prediction file missing: {candidate}", flush=True)

    timing_csv = args.timing_csv
    if timing_csv is None and cfg.timing.enabled:
        timing_csv = acc.timing_csv or cfg.timing.csv

    result = build_ledger(
        exp_dir, args.price_path or cfg.price_path, args.output_dir or acc.output_dir,
        pd.Timestamp(_override(args.start, cfg.start)),
        _override(args.capital, cfg.capital),
        _override(args.top_n, cfg.top_n),
        _override(args.smooth_window, cfg.smooth_window),
        _override(args.commission_rate, costs.commission_rate),
        _override(args.min_commission, costs.min_commission),
        _override(args.stamp_tax_rate, costs.stamp_tax_rate),
        tuple(_override(args.buy_slippage_bps, costs.buy_slippage_bps)),
        _override(args.sell_slippage_bps, costs.sell_slippage_bps),
        _override(args.cash_ratio, costs.cash_ratio),
        buffer_exit_n=_override(args.buffer_exit_n, acc.buffer_exit_n),
        buffer_mode=_override(args.buffer_mode, acc.buffer_mode),
        leg_weights=acc.leg_weights,
        tier1_only=_override(args.tier1_only, acc.tier1_only),
        regime_csv_path=str(args.regime_csv or regime.csv) if defense_score is not None else "",
        regime_defense_score=defense_score,
        regime_danger_ratio=_override(args.regime_danger_ratio, regime.danger_ratio),
        regime_recovery_steps=_override(args.regime_recovery_steps, regime.recovery_steps),
        models=acc.models,
        dividend_path=args.dividend_path or cfg.dividend_path,
        timing_csv=timing_csv,
        veto_path=veto_path,
        veto_quantile=veto_quantile,
        live_store_root=cfg.live_store_root,
    )
    latest = result["daily_account"].iloc[-1]
    print(f"Saved EW10d account through {result['daily_account'].index[-1].date()}: "
          f"NAV={latest['nav']:.6f}, equity={latest['equity']:,.2f}, "
          f"positions={int(latest['n_positions'])}, friction={result['summary']['total_friction_cost']:,.2f}")


if __name__ == "__main__":
    main()
