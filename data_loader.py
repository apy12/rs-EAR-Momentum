"""
EAR Momentum — Data Acquisition & Caching
==========================================
Downloads prices, earnings dates, benchmark, and Fama-French factors.
All results are cached as parquet files under `data/`.
"""

from __future__ import annotations

import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup
from tqdm import tqdm

import config

warnings.filterwarnings("ignore", category=FutureWarning)

DATA = Path(config.DATA_DIR)
DATA.mkdir(exist_ok=True)


# ────────────────────────────────────────────────────────────────────
# 1. S&P 500 ticker list
# ────────────────────────────────────────────────────────────────────
def get_sp500_tickers(refresh: bool = False) -> list[str]:
    """Scrape current S&P 500 constituents from Wikipedia."""
    cache = DATA / "sp500_tickers.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache)["ticker"].tolist()

    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    resp = requests.get(url, timeout=30)
    soup = BeautifulSoup(resp.text, "lxml")
    table = soup.find("table", {"id": "constituents"})
    rows = table.find_all("tr")[1:]
    tickers = []
    for row in rows:
        cols = row.find_all("td")
        if cols:
            ticker = cols[0].text.strip().replace(".", "-")
            tickers.append(ticker)
    pd.DataFrame({"ticker": tickers}).to_csv(cache, index=False)
    print(f"[data_loader] Saved {len(tickers)} S&P 500 tickers")
    return tickers


# ────────────────────────────────────────────────────────────────────
# 2. Price data
# ────────────────────────────────────────────────────────────────────
def download_price_data(
    tickers: list[str],
    start: str = config.START_DATE,
    end: str = config.END_DATE,
    refresh: bool = False,
) -> pd.DataFrame:
    """
    Download daily adjusted close prices for all tickers.
    Returns a DataFrame with DatetimeIndex and one column per ticker.
    """
    cache = DATA / "prices.parquet"
    if cache.exists() and not refresh:
        print("[data_loader] Loading cached prices")
        return pd.read_parquet(cache)

    print(f"[data_loader] Downloading prices for {len(tickers)} tickers …")
    # Download in batches to avoid API issues
    batch_size = 50
    all_data = {}
    for i in tqdm(range(0, len(tickers), batch_size), desc="Price batches"):
        batch = tickers[i : i + batch_size]
        try:
            df = yf.download(
                batch,
                start=start,
                end=end,
                auto_adjust=True,
                progress=False,
                threads=True,
            )
            if isinstance(df.columns, pd.MultiIndex):
                close = df["Close"]
            else:
                close = df[["Close"]]
                close.columns = batch[:1]
            for col in close.columns:
                all_data[col] = close[col]
        except Exception as e:
            print(f"  ⚠ Batch starting {batch[0]} failed: {e}")
        time.sleep(0.5)

    prices = pd.DataFrame(all_data)
    prices.index = pd.to_datetime(prices.index)
    prices.sort_index(inplace=True)
    prices.to_parquet(cache)
    print(f"[data_loader] Saved prices: {prices.shape}")
    return prices


# ────────────────────────────────────────────────────────────────────
# 3. Earnings announcement dates
# ────────────────────────────────────────────────────────────────────
def _fetch_earnings_for_ticker(ticker: str) -> pd.DataFrame | None:
    """Fetch earnings announcement dates for a single ticker."""
    try:
        t = yf.Ticker(ticker)
        # get_earnings_dates returns a DataFrame with date index
        ed = t.get_earnings_dates(limit=60)  # ~15 years × 4 quarters
        if ed is None or ed.empty:
            return None
        # Keep only past dates (future dates are estimates)
        ed = ed[ed.index <= pd.Timestamp.now(tz=ed.index.tz)]
        if ed.empty:
            return None
        result = pd.DataFrame({
            "ticker": ticker,
            "announcement_date": ed.index.tz_localize(None),
        })
        return result
    except Exception:
        return None


def download_earnings_dates(
    tickers: list[str], refresh: bool = False
) -> pd.DataFrame:
    """
    Download earnings announcement dates for all tickers.
    Returns DataFrame with columns: [ticker, announcement_date].
    """
    cache = DATA / "earnings_dates.parquet"
    if cache.exists() and not refresh:
        print("[data_loader] Loading cached earnings dates")
        return pd.read_parquet(cache)

    print(f"[data_loader] Downloading earnings dates for {len(tickers)} tickers …")
    frames = []
    for ticker in tqdm(tickers, desc="Earnings dates"):
        result = _fetch_earnings_for_ticker(ticker)
        if result is not None:
            frames.append(result)
        time.sleep(0.3)  # rate limiting

    earnings = pd.concat(frames, ignore_index=True)
    earnings["announcement_date"] = pd.to_datetime(earnings["announcement_date"])
    earnings.sort_values(["ticker", "announcement_date"], inplace=True)
    earnings.reset_index(drop=True, inplace=True)
    earnings.to_parquet(cache)
    print(f"[data_loader] Saved earnings dates: {earnings.shape}")
    return earnings


# ────────────────────────────────────────────────────────────────────
# 4. Benchmark (SPY)
# ────────────────────────────────────────────────────────────────────
def download_benchmark(
    start: str = config.START_DATE,
    end: str = config.END_DATE,
    refresh: bool = False,
) -> pd.Series:
    """Download SPY daily returns."""
    cache = DATA / "benchmark.parquet"
    if cache.exists() and not refresh:
        print("[data_loader] Loading cached benchmark")
        df = pd.read_parquet(cache)
        return df["return"]

    print(f"[data_loader] Downloading benchmark ({config.BENCHMARK_TICKER}) …")
    df = yf.download(
        config.BENCHMARK_TICKER,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
    )
    ret = df["Close"].pct_change().dropna()
    ret.name = "return"
    ret.to_frame().to_parquet(cache)
    print(f"[data_loader] Saved benchmark returns: {len(ret)} days")
    return ret


# ────────────────────────────────────────────────────────────────────
# 5. Fama-French 5 factors
# ────────────────────────────────────────────────────────────────────
def download_ff5_factors(
    start: str = config.START_DATE,
    end: str = config.END_DATE,
    refresh: bool = False,
) -> pd.DataFrame:
    """
    Download Fama-French 5 factors + RF daily data.
    Returns DataFrame with columns: [Mkt-RF, SMB, HML, RMW, CMA, RF].
    """
    cache = DATA / "ff5.parquet"
    if cache.exists() and not refresh:
        print("[data_loader] Loading cached FF5 factors")
        return pd.read_parquet(cache)

    print("[data_loader] Downloading Fama-French 5 factors …")
    try:
        import pandas_datareader.data as web
        ff = web.DataReader(
            "F-F_Research_Data_5_Factors_2x3_daily",
            "famafrench",
            start=start,
            end=end,
        )
        df = ff[0]  # first table
        df.index = pd.to_datetime(df.index.astype(str))
        # Data is in percent, convert to decimal
        df = df / 100.0
    except Exception as e:
        print(f"  ⚠ pandas_datareader failed ({e}), using fallback …")
        # Fallback: download from Ken French website directly
        url = ("https://mba.tuck.dartmouth.edu/pages/faculty/"
               "ken.french/ftp/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip")
        df = pd.read_csv(
            url,
            skiprows=3,
            index_col=0,
            parse_dates=True,
        )
        df.index = pd.to_datetime(df.index.astype(str))
        df = df[df.index >= start]
        df = df[df.index <= end]
        df = df / 100.0

    df.to_parquet(cache)
    print(f"[data_loader] Saved FF5 factors: {df.shape}")
    return df


# ────────────────────────────────────────────────────────────────────
# 6. Convenience: load everything
# ────────────────────────────────────────────────────────────────────
def load_all(
    tickers: list[str] | None = None,
    start: str = config.START_DATE,
    end: str = config.END_DATE,
    refresh: bool = False,
) -> dict:
    """
    Download / load all datasets and return as a dict.
    Keys: 'prices', 'earnings', 'benchmark', 'ff5', 'tickers'.
    """
    if tickers is None:
        tickers = get_sp500_tickers(refresh=refresh)

    prices    = download_price_data(tickers, start, end, refresh=refresh)
    earnings  = download_earnings_dates(tickers, refresh=refresh)
    benchmark = download_benchmark(start, end, refresh=refresh)
    ff5       = download_ff5_factors(start, end, refresh=refresh)

    return {
        "tickers":   tickers,
        "prices":    prices,
        "earnings":  earnings,
        "benchmark": benchmark,
        "ff5":       ff5,
    }
