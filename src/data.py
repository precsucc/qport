"""Data loading and caching from Yahoo Finance."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CACHE_PATH, TICKERS, TRADING_DAYS


def load_price_data(
    tickers: list[str] | None = None,
    start: str = "2014-01-01",
    end: str = "2024-01-01",
    cache_path: str | None = None,
) -> pd.DataFrame:
    """Load daily price data, using a CSV cache when possible.

    If the cache exists and contains all requested tickers, load from CSV.
    Otherwise attempt a download via yfinance and save to cache.
    """
    tickers = tickers or TICKERS
    cache_path = str(cache_path) if cache_path else str(CACHE_PATH)

    # Try cache first
    try:
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        if all(t in df.columns for t in tickers):
            return df[tickers]
    except (FileNotFoundError, OSError):
        pass

    # Download from yfinance
    try:
        import yfinance as yf

        raw = yf.download(tickers, start=start, end=end, auto_adjust=True)
    except Exception as exc:  # pragma: no cover - network/yfinance failures
        raise RuntimeError(
            f"Could not load price data from cache or yfinance: {exc}"
        ) from exc

    # Handle MultiIndex columns (newer yfinance versions)
    if isinstance(raw.columns, pd.MultiIndex):
        # Prefer 'Close' price level
        if "Close" in raw.columns.get_level_values(0):
            df = raw["Close"]
        else:
            df = raw.iloc[:, : len(tickers)]
            df.columns = tickers
    else:
        df = raw

    df = df[tickers].dropna()
    df.to_csv(cache_path)
    return df


def compute_returns_stats(
    df: pd.DataFrame,
) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """Compute daily returns and annualized statistics.

    Returns
    -------
    returns : pd.Series   -- not used, but daily pct-change of the equal-weight
                              portfolio (kept for convenience)
    mu : pd.Series        -- annualized mean daily returns (×252)
    cov : pd.DataFrame    -- annualized covariance matrix (×252)
    """
    daily_returns = df.pct_change().dropna()
    mu = daily_returns.mean() * TRADING_DAYS
    cov = daily_returns.cov() * TRADING_DAYS
    eq_weight = np.ones(len(daily_returns.columns)) / len(daily_returns.columns)
    portfolio_returns = daily_returns @ eq_weight
    return portfolio_returns, mu, cov
