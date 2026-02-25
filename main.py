"""
EAR Momentum — Main Orchestrator
==================================
CLI to run the full pipeline: download → build_factors → backtest → analyze.

Usage
-----
  python main.py                         # full S&P 500 run
  python main.py --tickers AAPL,MSFT     # quick test run
  python main.py --start 2015-01-01      # custom date range
  python main.py --refresh               # force re-download
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

import config
import data_loader
import factors
import backtest
import analysis


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EAR Momentum Backtest")
    p.add_argument(
        "--tickers", type=str, default=None,
        help="Comma-separated tickers for a quick test run (default: full S&P 500)",
    )
    p.add_argument("--start", type=str, default=config.START_DATE)
    p.add_argument("--end", type=str, default=config.END_DATE)
    p.add_argument("--groups", type=int, default=config.N_GROUPS,
                   help="Number of quantile groups (5 or 10)")
    p.add_argument("--refresh", action="store_true",
                   help="Force re-download of all data")
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()

    # ── Override config if needed ──────────────────────────────
    config.N_GROUPS = args.groups

    # ── 1. DATA ────────────────────────────────────────────────
    print("=" * 60)
    print("  STAGE 1: DATA ACQUISITION")
    print("=" * 60)

    if args.tickers:
        tickers = [t.strip() for t in args.tickers.split(",")]
    else:
        tickers = None  # will use full S&P 500

    data = data_loader.load_all(
        tickers=tickers,
        start=args.start,
        end=args.end,
        refresh=args.refresh,
    )

    prices    = data["prices"]
    earnings  = data["earnings"]
    benchmark = data["benchmark"]
    ff5       = data["ff5"]
    tickers   = data["tickers"]

    print(f"\nData loaded: {len(tickers)} tickers, "
          f"{len(prices)} trading days, "
          f"{len(earnings)} earnings events")

    # ── 2. FACTOR CONSTRUCTION ─────────────────────────────────
    print("\n" + "=" * 60)
    print("  STAGE 2: FACTOR CONSTRUCTION")
    print("=" * 60)

    factor_cache = Path(config.DATA_DIR) / "factor_panel.parquet"
    if factor_cache.exists() and not args.refresh:
        print("[main] Loading cached factor panel")
        factor_panel = pd.read_parquet(factor_cache)
    else:
        factor_panel = factors.build_factor_panel(prices, benchmark, earnings)
        factor_panel.to_parquet(factor_cache, index=False)
        print(f"[main] Factor panel saved: {factor_panel.shape}")

    # Drop rows with no factors at all
    factor_panel = factor_panel.dropna(
        subset=["EAR_12M", "Mom_12_1", "exEAR"], how="all"
    )
    print(f"[main] Factor panel: {len(factor_panel)} rows, "
          f"{factor_panel['ticker'].nunique()} tickers, "
          f"{factor_panel['date'].nunique()} dates")

    # factor coverage stats
    for col in ["EAR_12M", "Mom_12_1", "exEAR"]:
        pct = factor_panel[col].notna().mean()
        print(f"  {col}: {pct:.1%} non-null")

    # ── 3. BACKTEST ────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  STAGE 3: BACKTESTING")
    print("=" * 60)

    backtest_results = {}
    for factor_name in ["EAR_12M", "Mom_12_1", "exEAR"]:
        sub = factor_panel.dropna(subset=[factor_name])
        if len(sub) < 50:
            print(f"  ⚠ Skipping {factor_name}: insufficient data ({len(sub)} rows)")
            continue
        backtest_results[factor_name] = backtest.run_backtest(
            sub, prices, factor_name, n_groups=args.groups
        )

    if not backtest_results:
        print("\n❌ No backtest results produced. Check data quality.")
        sys.exit(1)

    # ── 4. ANALYSIS ────────────────────────────────────────────
    analysis_results = analysis.run_analysis(
        factor_panel, backtest_results, ff5
    )

    # ── 5. DONE ────────────────────────────────────────────────
    elapsed = time.time() - t0
    print("\n" + "=" * 60)
    print(f"  COMPLETE — {elapsed:.0f}s elapsed")
    print(f"  Output saved to: {Path(config.OUTPUT_DIR).resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
