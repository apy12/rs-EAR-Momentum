"""
EAR Momentum — Factor Construction
====================================
Computes EAR_12M, traditional 12-1 momentum, and ex-EAR momentum.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from tqdm import tqdm

import config


# ────────────────────────────────────────────────────────────────────
# helpers
# ────────────────────────────────────────────────────────────────────
def _trading_days_index(prices: pd.DataFrame) -> pd.DatetimeIndex:
    """Return sorted trading-day index from the price panel."""
    return prices.index.sort_values()


def _get_window_dates(
    trading_days: pd.DatetimeIndex,
    announcement_date: pd.Timestamp,
    before: int = config.EAR_WINDOW_BEFORE,
    after: int = config.EAR_WINDOW_AFTER,
) -> pd.DatetimeIndex | None:
    """
    Find the EAR window trading days around *announcement_date*.

    t=0 is the first trading day ON or AFTER the announcement date
    (handles pre-/post-market announcements uniformly).
    Window = [t - before, t + after].
    """
    # t0 = first trading day >= announcement_date
    mask = trading_days >= announcement_date
    if not mask.any():
        return None
    t0_pos = mask.argmax()  # position in trading_days array

    start_pos = max(t0_pos - before, 0)
    end_pos = min(t0_pos + after, len(trading_days) - 1)
    return trading_days[start_pos : end_pos + 1]


# ────────────────────────────────────────────────────────────────────
# 1. Single EAR
# ────────────────────────────────────────────────────────────────────
def compute_single_ear(
    stock_prices: pd.Series,
    benchmark_returns: pd.Series,
    announcement_date: pd.Timestamp,
    trading_days: pd.DatetimeIndex,
) -> float | None:
    """
    Market-adjusted cumulative return for one earnings window.

    Returns
    -------
    float  – the EAR (stock cum ret − benchmark cum ret) or None if
             insufficient data.
    """
    window = _get_window_dates(trading_days, announcement_date)
    if window is None or len(window) < 2:
        return None

    # Stock daily returns in window
    stock_in_window = stock_prices.reindex(window).dropna()
    if len(stock_in_window) < 2:
        return None
    stock_ret = stock_in_window.pct_change().dropna()
    stock_cum = (1 + stock_ret).prod() - 1

    # Benchmark cumulative return in same window
    bench_in_window = benchmark_returns.reindex(stock_ret.index).fillna(0)
    bench_cum = (1 + bench_in_window).prod() - 1

    return stock_cum - bench_cum


# ────────────────────────────────────────────────────────────────────
# 2. EAR_12M  (sum of ~4 quarterly EARs over trailing 12 months)
# ────────────────────────────────────────────────────────────────────
def compute_ear_12m(
    stock_prices: pd.Series,
    benchmark_returns: pd.Series,
    earnings_dates: list[pd.Timestamp],
    as_of_date: pd.Timestamp,
    trading_days: pd.DatetimeIndex,
    lookback_months: int = config.MOM_LOOKBACK_MONTHS,
) -> float | None:
    """
    Sum of market-adjusted EARs over the past `lookback_months`.
    """
    start = as_of_date - pd.DateOffset(months=lookback_months)
    # Filter announcements in [start, as_of_date)
    relevant = [d for d in earnings_dates if start <= d < as_of_date]

    if len(relevant) < config.MIN_EARNINGS_PER_YEAR:
        return None

    total = 0.0
    count = 0
    for ann_date in relevant:
        ear = compute_single_ear(
            stock_prices, benchmark_returns, ann_date, trading_days
        )
        if ear is not None:
            total += ear
            count += 1

    if count < config.MIN_EARNINGS_PER_YEAR:
        return None
    return total


# ────────────────────────────────────────────────────────────────────
# 3. Traditional 12-1 momentum
# ────────────────────────────────────────────────────────────────────
def compute_traditional_momentum(
    stock_prices: pd.Series,
    as_of_date: pd.Timestamp,
    lookback_months: int = config.MOM_LOOKBACK_MONTHS,
    skip_months: int = config.MOM_SKIP_MONTHS,
) -> float | None:
    """
    Traditional price momentum: cumulative return from
    (as_of_date − lookback) to (as_of_date − skip).
    """
    end_date = as_of_date - pd.DateOffset(months=skip_months)
    start_date = as_of_date - pd.DateOffset(months=lookback_months)

    sub = stock_prices[(stock_prices.index >= start_date) &
                       (stock_prices.index <= end_date)].dropna()
    if len(sub) < 20:  # require at least ~1 month of data
        return None

    return sub.iloc[-1] / sub.iloc[0] - 1


# ────────────────────────────────────────────────────────────────────
# 4. ex-EAR momentum
# ────────────────────────────────────────────────────────────────────
def compute_ex_ear_momentum(
    stock_prices: pd.Series,
    benchmark_returns: pd.Series,
    earnings_dates: list[pd.Timestamp],
    as_of_date: pd.Timestamp,
    trading_days: pd.DatetimeIndex,
    lookback_months: int = config.MOM_LOOKBACK_MONTHS,
) -> float | None:
    """
    Total 12-month return minus all EAR-window returns.
    """
    start_date = as_of_date - pd.DateOffset(months=lookback_months)
    sub = stock_prices[(stock_prices.index >= start_date) &
                       (stock_prices.index < as_of_date)].dropna()
    if len(sub) < 20:
        return None

    total_ret = sub.iloc[-1] / sub.iloc[0] - 1

    # Subtract EAR windows
    ear_12m = compute_ear_12m(
        stock_prices, benchmark_returns, earnings_dates,
        as_of_date, trading_days, lookback_months,
    )
    if ear_12m is None:
        return None

    return total_ret - ear_12m


# ────────────────────────────────────────────────────────────────────
# 5. Build full factor panel
# ────────────────────────────────────────────────────────────────────
def build_factor_panel(
    prices: pd.DataFrame,
    benchmark: pd.Series,
    earnings: pd.DataFrame,
    rebalance_dates: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """
    Compute factor scores for every (date, ticker) pair.

    Parameters
    ----------
    prices : DataFrame – daily adjusted close, columns = tickers
    benchmark : Series – daily benchmark returns
    earnings : DataFrame – columns [ticker, announcement_date]

    Returns
    -------
    DataFrame with columns [date, ticker, EAR_12M, Mom_12_1, exEAR]
    """
    trading_days = _trading_days_index(prices)

    # Group earnings by ticker for fast lookup
    earnings_by_ticker: dict[str, list[pd.Timestamp]] = {}
    for ticker, grp in earnings.groupby("ticker"):
        earnings_by_ticker[ticker] = sorted(grp["announcement_date"].tolist())

    # Default rebalance dates: month-ends within data range
    if rebalance_dates is None:
        # Need at least 12 months of lookback
        earliest = prices.index.min() + pd.DateOffset(months=config.MOM_LOOKBACK_MONTHS + 1)
        rebalance_dates = pd.date_range(
            start=earliest, end=prices.index.max(), freq=config.REBAL_FREQ
        )

    tickers = prices.columns.tolist()
    records = []

    for rdate in tqdm(rebalance_dates, desc="Factor panel"):
        for ticker in tickers:
            if ticker not in prices.columns:
                continue
            s = prices[ticker]

            ann_dates = earnings_by_ticker.get(ticker, [])

            ear = compute_ear_12m(
                s, benchmark, ann_dates, rdate, trading_days
            )
            mom = compute_traditional_momentum(s, rdate)
            ex_ear = compute_ex_ear_momentum(
                s, benchmark, ann_dates, rdate, trading_days
            )

            records.append({
                "date":    rdate,
                "ticker":  ticker,
                "EAR_12M": ear,
                "Mom_12_1": mom,
                "exEAR":   ex_ear,
            })

    panel = pd.DataFrame.from_records(records)
    return panel
