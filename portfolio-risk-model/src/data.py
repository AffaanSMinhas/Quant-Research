"""
data.py — the data pipeline.

Responsibilities:
  * download multi-asset price history (and cache it, so analysis is repeatable),
  * clean it (align dates, handle missing values explicitly),
  * convert prices to returns.

Design notes
------------
* Prices are *adjusted* closes (yfinance ``auto_adjust=True``), so dividends and
  splits do not appear as fake returns.
* Any date on which *any* asset is missing a price is dropped, so every row is a day
  on which all assets traded. This keeps the covariance matrix well defined.
* Two kinds of return, used for different jobs:
    - **simple** returns ``p(t)/p(t-1) - 1`` aggregate *across assets*: a
      portfolio's return is exactly the weighted sum of its assets' simple returns.
      All portfolio maths (risk, optimisation, validation) uses these.
    - **log** returns ``ln p(t) - ln p(t-1)`` aggregate *over time* (they add up),
      which is why the explainer site introduces them. A weighted sum of log
      returns is only an approximation of a portfolio's log return.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Deliberately diverse so that correlations vary: tech, energy, healthcare,
# consumer staples, financials, gold, long-term treasuries and the broad market.
DEFAULT_TICKERS = [
    "AAPL", "MSFT",   # tech
    "XOM", "CVX",     # energy
    "JNJ", "PFE",     # healthcare
    "PG", "KO",       # consumer staples
    "JPM",            # financials
    "GLD",            # gold
    "TLT",            # long-term treasuries
    "SPY",            # broad market
]
DEFAULT_START = "2015-01-01"
DEFAULT_END = "2025-01-01"


def download_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download adjusted close prices from Yahoo Finance.

    yfinance is imported here, not at module level, so the rest of the pipeline and
    the tests run without a network connection or the dependency.
    """
    import yfinance as yf

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if raw.empty:
        raise RuntimeError("yfinance returned no data; check the tickers, dates and connection")
    if isinstance(raw.columns, pd.MultiIndex):   # several tickers: ("Close", ticker)
        prices = raw["Close"].copy()
    else:                                         # one ticker: flat columns
        prices = raw[["Close"]].copy()
        prices.columns = tickers
    return prices[tickers]


def load_prices(
    tickers: list[str],
    start: str,
    end: str,
    cache: Path | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """Prices from the CSV cache if present (and matching), otherwise downloaded and cached."""
    if cache is not None and cache.exists() and not refresh:
        cached = pd.read_csv(cache, index_col=0, parse_dates=True)
        if list(cached.columns) == list(tickers):
            log.info("using cached prices from %s", cache)
            return cached
        log.info("cache %s has different tickers; downloading again", cache)
    prices = download_prices(tickers, start, end)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        prices.to_csv(cache)
        log.info("cached prices to %s", cache)
    return prices


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Sort by date and drop rows where any asset is missing a price."""
    before = len(prices)
    prices = prices.sort_index().dropna(how="any")
    if len(prices) < before:
        log.info("clean_prices: dropped %d rows with missing values (%d remain)",
                 before - len(prices), len(prices))
    return prices


def to_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Log returns ``ln p(t) - ln p(t-1)``; the first row (no prior price) is dropped."""
    return np.log(prices).diff().dropna(how="any")


def to_simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple returns ``p(t) / p(t-1) - 1``; the first row is dropped."""
    return prices.pct_change().dropna(how="any")


def returns_from_prices(prices: pd.DataFrame, kind: str = "simple") -> pd.DataFrame:
    """Clean a price frame and convert it to ``kind`` returns ("simple" or "log")."""
    converters = {"simple": to_simple_returns, "log": to_log_returns}
    if kind not in converters:
        raise ValueError(f"kind must be one of {sorted(converters)}, not {kind!r}")
    return converters[kind](clean_prices(prices))
