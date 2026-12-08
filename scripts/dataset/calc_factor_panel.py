"""Build factor panel on the STATIC current-1500 universe (full history).

Replicates the old panel's construction on v2 data: filter the v2 base to the
current ZZ500+ZZ1000 constituents (all their rows, full history), then run the
factor engine so z-scores/winsorize happen within that static cross-section.

Output: dataset/processed/v2/factor_panel_106f_cur1500_static.parquet

Usage:
    python -m scripts.dataset.calc_factor_panel

    # Full rebuild into new paths on an arbitrary base panel, with the
    # universe pinned to a stored manifest instead of the latest
    # index_weight snapshot (required when reusing a frozen universe):
    python -m scripts.dataset.calc_factor_panel \
        --base dataset/processed/v2/rebuild_20260906/unified_daily_panel.parquet \
        --financial dataset/processed/v2/rebuild_20260906/financial_quarterly_panel.parquet \
        --universe-json dataset/cache/live/universe_snapshot.json \
        --end-date 2026-09-06 \
        --out dataset/processed/v2/factor_panel_106f_cur1500_static_20260906.parquet \
        --metadata dataset/processed/v2/factor_panel_106f_cur1500_static_20260906_metadata.json
"""
from __future__ import annotations


import argparse
import json
import sys
from pathlib import Path

from src.config.paths import RAW_TUSHARE_INDEX_WEIGHT, V2 as V2_ROOT
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd



from src.pipeline.factor_panel import (
    DEFAULT_FACTOR_NAMES,
    FactorPanelConfig,
    compute_factor_panel_full,
)

V2 = V2_ROOT
BASE_PATH = V2 / "unified_daily_panel.parquet"
FIN_PATH = V2 / "financial_quarterly_panel.parquet"
OUT_PATH = V2 / "factor_panel_106f_cur1500_static.parquet"
META_PATH = V2 / "factor_panel_106f_cur1500_static_metadata.json"
TMP_BASE = V2 / "_tmp" / "base_cur1500_static.parquet"


def current_1500() -> set[str]:
    raw = RAW_TUSHARE_INDEX_WEIGHT
    iw = pd.concat(
        [pd.read_parquet(f) for f in sorted(raw.glob("*.parquet"))],
        ignore_index=True,
    )
    iw = iw[iw["index_code"].isin(("000905.SH", "000852.SH"))]
    iw["dt"] = pd.to_datetime(iw["trade_date"])
    latest = iw["dt"].max()
    return set(iw.loc[iw["dt"] == latest, "con_code"].str[:6].str.zfill(6))


def universe_from_manifest(path: Path) -> set[str]:
    """Frozen universe from a stashed universe_snapshot.json (sha-free plain list)."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {str(value).strip().zfill(6) for value in payload["stocks"]}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=None, help="base panel parquet")
    parser.add_argument("--financial", default=None,
                        help="financial quarterly panel parquet")
    parser.add_argument("--out", default=None, help="output factor panel parquet")
    parser.add_argument("--metadata", default=None, help="output metadata json")
    parser.add_argument("--tmp-base", default=None,
                        help="scratch base panel for the static universe")
    parser.add_argument("--universe-json", default=None,
                        help="universe_snapshot.json; default = latest "
                             "index_weight snapshot")
    parser.add_argument("--end-date", default=None,
                        help="inclusive end date YYYY-MM-DD (default: all data)")
    return parser


def main() -> None:
    args = _parser().parse_args()
    base_path = Path(args.base) if args.base else BASE_PATH
    fin_path = Path(args.financial) if args.financial else FIN_PATH
    out_path = Path(args.out) if args.out else OUT_PATH
    meta_path = Path(args.metadata) if args.metadata else META_PATH
    tmp_base = Path(args.tmp_base) if args.tmp_base else TMP_BASE

    if args.universe_json:
        cur = universe_from_manifest(Path(args.universe_json))
        source = f"manifest {args.universe_json}"
    else:
        cur = current_1500()
        source = "latest index_weight snapshot"
    print(f"universe: {len(cur)} stocks ({source})", flush=True)

    base = pd.read_parquet(base_path)
    print(f"v2 base rows: {len(base):,}", flush=True)
    if args.end_date:
        end_ts = pd.Timestamp(args.end_date)
        before = len(base)
        base = base[pd.to_datetime(base["time"]) <= end_ts]
        print(f"  end_date <= {args.end_date}: {before:,} -> {len(base):,} rows",
              flush=True)
    base = base[base["stock_id"].isin(cur)]
    if "universe_member" in base.columns:
        base = base.drop(columns=["universe_member"])
    print(f"static cur1500 base rows: {len(base):,} "
          f"stocks={base['stock_id'].nunique():,}", flush=True)
    tmp_base.parent.mkdir(parents=True, exist_ok=True)
    base.to_parquet(tmp_base, index=False)
    del base

    config = FactorPanelConfig(
        base_panel_path=str(tmp_base),
        financial_panel_path=str(fin_path),
        output_path=str(out_path),
        metadata_path=str(meta_path),
        model_start_date="2015-06-01",
        factor_names=DEFAULT_FACTOR_NAMES,
        target_names=("1d_next_raw", "5d_next_raw"),
        mode="research",
        beta_window=252,
        beta_min_periods=60,
        liquidity_window=63,
        liquidity_min_periods=20,
        incremental_window=800,
        resid_window=252,
        resid_min_periods=60,
        rev5_window=5,
        mom_long_window=120,
        mom_short_window=20,
        volrev_short_window=5,
        volrev_long_window=60,
        maxret_window=20,
        ivol_short_window=20,
        ivol_long_window=60,
        amihud_short_window=20,
        amihud_long_window=60,
        vwap_window=120,
        winsorize_lower=0.01,
        winsorize_upper=0.99,
        industry_col=None,
        neutralize_factors=(),
        save_raw_factors=False,
        save_winsorized_factors=False,
        factor_version="v2_106f_cur1500_static",
        seed=42,
        universe_paths=(),
        adj_factor_path="",
    )
    compute_factor_panel_full(config)
    print(f"Saved static cur1500 factor panel: {out_path}")


if __name__ == "__main__":
    main()
