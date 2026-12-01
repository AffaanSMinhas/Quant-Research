"""
data.py — download (once) and cache daily adjusted closes for a pair of tickers.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

Y_TICKER, X_TICKER = "KO", "PEP"      # y is regressed on x: KO = α + β·PEP
DEFAULT_START, DEFAULT_END = "2000-01-01", "2025-01-01"


def download_pair(y: str, x: str, start: str, end: str) -> pd.DataFrame:
    """Adjusted close prices from Yahoo Finance (yfinance is imported lazily so the
    tests run offline)."""
    import yfinance as yf

    raw = yf.download([y, x], start=start, end=end, auto_adjust=True, progress=False)
    if raw.empty:
        raise RuntimeError("yfinance returned no data; check the tickers, dates and connection")
    return raw["Close"][[y, x]].dropna()


def load_pair(y: str = Y_TICKER, x: str = X_TICKER, start: str = DEFAULT_START,
              end: str = DEFAULT_END, cache: Path | None = None, refresh: bool = False) -> pd.DataFrame:
    """Prices from the CSV cache if it holds this pair, otherwise downloaded and cached."""
    if cache is not None and cache.exists() and not refresh:
        cached = pd.read_csv(cache, index_col=0, parse_dates=True)
        if list(cached.columns) == [y, x]:
            log.info("using cached prices from %s", cache)
            return cached
    prices = download_pair(y, x, start, end)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        prices.to_csv(cache)
        log.info("cached prices to %s", cache)
    return prices
