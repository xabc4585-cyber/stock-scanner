"""
Fetches basic fundamental ratios for a stock using yfinance's .info data.
These don't change day to day, so we cache them and only refresh periodically
(the training/scanning scripts control how often via a cache file).
"""
import yfinance as yf
import pandas as pd
import numpy as np


def get_fundamentals(ticker):
    """
    Returns a dict of basic fundamental ratios for one stock.
    Any missing/unavailable field is filled with NaN rather than crashing -
    some smaller stocks don't report every ratio.
    """
    try:
        info = yf.Ticker(ticker).info
        return {
            "Ticker": ticker,
            "Sector": info.get("sector", "Unknown"),
            "PE_ratio": info.get("trailingPE", np.nan),
            "PB_ratio": info.get("priceToBook", np.nan),
            "ROE": info.get("returnOnEquity", np.nan),
            "Debt_to_Equity": info.get("debtToEquity", np.nan),
            "Profit_Margin": info.get("profitMargins", np.nan),
            "Revenue_Growth": info.get("revenueGrowth", np.nan),
            "Market_Cap": info.get("marketCap", np.nan),
        }
    except Exception:
        return {
            "Ticker": ticker, "Sector": "Unknown", "PE_ratio": np.nan, "PB_ratio": np.nan,
            "ROE": np.nan, "Debt_to_Equity": np.nan, "Profit_Margin": np.nan,
            "Revenue_Growth": np.nan, "Market_Cap": np.nan,
        }


def get_fundamentals_bulk(tickers, cache_path=None, max_age_days=7):
    """
    Fetches fundamentals for a list of tickers, with optional file caching
    so we don't re-hit the API for data that barely changes week to week.
    """
    import os
    from datetime import datetime, timedelta

    if cache_path and os.path.exists(cache_path):
        cached = pd.read_csv(cache_path)
        if "Fetched_Date" in cached.columns:
            fetched_date = pd.to_datetime(cached["Fetched_Date"].iloc[0])
            if datetime.now() - fetched_date < timedelta(days=max_age_days):
                print(f"Using cached fundamentals (age < {max_age_days} days)")
                return cached

    print(f"Fetching fresh fundamentals for {len(tickers)} stocks (this takes a few minutes)...")
    rows = []
    for i, t in enumerate(tickers):
        rows.append(get_fundamentals(t))
        if (i + 1) % 25 == 0:
            print(f"  ...{i + 1}/{len(tickers)} done")

    result = pd.DataFrame(rows)
    result["Fetched_Date"] = datetime.now().strftime("%Y-%m-%d")

    if cache_path:
        result.to_csv(cache_path, index=False)

    return result
