"""Thin CLI wrapper — see :func:`src.backtest.live_account.build_ledger`.

Usage: python -m scripts.evaluation.live_portfolio
"""
from __future__ import annotations


import argparse
import sys
from pathlib import Path

import pandas as pd

from src.config.paths import EVIDENCE, LEGACY_UNIFIED_DAILY, MARKET_REGIME_CSV, PRODUCTION_EXP_DIR
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


from src.backtest.live_account import build_ledger
from src.config.strategy_config import account as cfg_account, load_strategy


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay and save the live EW-rank-10d account")
    parser.add_argument("--start", default="2026-07-20")
    parser.add_argument("--capital", type=float, default=200_000.0)
    parser.add_argument("--top-n", type=int, default=50)
    parser.add_argument("--smooth-window", type=int, default=10)
    parser.add_argument("--exp-dir", type=Path, default=PRODUCTION_EXP_DIR)
    parser.add_argument("--price-path", type=Path, default=LEGACY_UNIFIED_DAILY)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="defaults to the account output_dir in configs/strategy.json")
    parser.add_argument("--commission-rate", type=float, default=0.0003)
    parser.add_argument("--min-commission", type=float, default=5.0)
    parser.add_argument("--stamp-tax-rate", type=float, default=0.0005)
    parser.add_argument("--buy-slippage-bps", type=float, nargs=3, metavar=("TIER1", "TIER2", "TIER3"),
                        default=(0.0, 0.0, 0.0),
                        help="Three rank-tier buy slippages in bps (default: 0 0 0, post-close trading)")
    parser.add_argument("--sell-slippage-bps", type=float, default=0.0)
    parser.add_argument("--cash-ratio", type=float, default=0.98)
    parser.add_argument("--strategy", type=str, default="flash",
                        choices=("flash", "pro"),
                        help="flash=JLQ-4-Flash (Cv37 Ridge + GDCN, buf50); "
                             "pro=JLQ-4-Pro (four models + buf120)")
    parser.add_argument("--buffer-exit-n", type=int, default=None)
    parser.add_argument("--buffer-mode", type=str, default=None)
    parser.add_argument("--tier1-only", action="store_true", default=None)
    parser.add_argument("--regime-csv", type=Path, default=MARKET_REGIME_CSV)
    parser.add_argument("--regime-defense-score", type=float, default=None)
    parser.add_argument("--regime-danger-ratio", type=float, default=None)
    parser.add_argument("--regime-recovery-steps", type=int, default=None)
    parser.add_argument("--timing-csv", type=Path, default=None,
                        help="optional per-day target equity ratio schedule "
                             "(src.backtest.timing); off by default")
    parser.add_argument("--dividend-path", type=Path, default=None,
                        help="Optional dividend events parquet (stock_id/record_date/ex_date/pay_date/cash_div_tax/stk_div)")
    parser.add_argument("--veto-quantile", type=float, default=0.10,
                        help="price-volume veto: drop the worst q of the ranking")
    parser.add_argument("--models", type=str, default=None,
                        choices=("trio", "quad"),
                        help="trio=Flash legs (Cv+GDCN); quad=Pro four models")
    args = parser.parse_args()

    # Strategy presets (fallback when configs/strategy.json is absent)
    # 2026-12-04: production trio swapped to Cv37 Ridge + GDCN (the old
    # new79/old79 DLinear pair is retired; it stays on disk for reference).
    # 2026-12-05: two live accounts only.
    #   JLQ-4-Flash = Cv37 Ridge + GDCN            (buf50)
    #   JLQ-4-Pro   = DLinear new79/old79 + GDCN + LGBM (buf120, four models)
    # 2026-12-09 (JLQ-4.1): new79/old79 retired from development.  Both
    # accounts now carry the same price-volume veto overlay (bottom 10% of
    # the price-volume ranking is excluded, refilled from ranks 51-200).
    FLASH = ("cv_ridge", "gdcn")
    PRO = ("lgbm_new", "dlin_micro12", "cv_ridge", "gdcn")
    VETO_PATH = args.exp_dir / "predictions_live_dlin_price52.parquet"
    cfg = load_strategy()
    acc = cfg_account(cfg, "JLQ-4.1-Pro" if args.strategy == "pro" else "JLQ-4.1-Flash")
    cfg_models = tuple(acc.get("models", ()))
    if cfg_models:
        FLASH = PRO = cfg_models
        if args.strategy == "pro":
            PRO = cfg_models
        else:
            FLASH = cfg_models
    cfg_veto = cfg.get("veto", {})
    cfg_timing = cfg.get("timing", {})
    if args.strategy == "pro":
        buffer_exit_n = args.buffer_exit_n or int(acc.get("buffer_exit_n", 120))
        buffer_mode = args.buffer_mode or "fixed"
        tier1_only = bool(args.tier1_only)
        defence_score = args.regime_defense_score  # None = disabled
        danger_ratio = args.regime_danger_ratio or 0.80
        recovery_steps = args.regime_recovery_steps or 3
        models = PRO
    else:  # flash
        buffer_exit_n = args.buffer_exit_n or int(acc.get("buffer_exit_n", 50))
        buffer_mode = args.buffer_mode or "fixed"
        tier1_only = bool(args.tier1_only)
        defence_score = args.regime_defense_score  # None = disabled
        danger_ratio = args.regime_danger_ratio or 0.80
        recovery_steps = args.regime_recovery_steps or 3
        models = FLASH
    if args.models == "trio":
        models = FLASH
    elif args.models == "quad":
        models = PRO

    out_dir = args.output_dir or Path(acc.get("output_dir", str(EVIDENCE)))
    leg_weights = {str(k): float(v) for k, v in (acc.get("leg_weights") or {}).items()}

    result = build_ledger(
        args.exp_dir, args.price_path, out_dir, pd.Timestamp(args.start),
        args.capital, args.top_n, args.smooth_window, args.commission_rate,
        args.min_commission, args.stamp_tax_rate,
        tuple(args.buy_slippage_bps), args.sell_slippage_bps, args.cash_ratio,
        buffer_exit_n=buffer_exit_n,
        buffer_mode=buffer_mode,
        leg_weights=leg_weights or None,
        tier1_only=tier1_only,
        regime_csv_path=str(args.regime_csv) if defence_score is not None else "",
        regime_defense_score=defence_score,
        regime_danger_ratio=danger_ratio,
        regime_recovery_steps=recovery_steps,
        models=models,
        dividend_path=args.dividend_path or cfg.get("dividend_path"),
        timing_csv=args.timing_csv or acc.get("timing_csv") or cfg_timing.get("csv"),
        veto_path=(VETO_PATH if VETO_PATH.exists() else None) if (args.veto_quantile and cfg_veto.get("enabled", True)) else None,
        veto_quantile=args.veto_quantile or float(cfg_veto.get("quantile", 0.10)),
    )
    latest = result["daily_account"].iloc[-1]
    print(f"Saved EW10d account through {result['daily_account'].index[-1].date()}: "
          f"NAV={latest['nav']:.6f}, equity={latest['equity']:,.2f}, "
          f"positions={int(latest['n_positions'])}, friction={result['summary']['total_friction_cost']:,.2f}")


if __name__ == "__main__":
    main()
