"""
Data Loader Module
Downloads historical price data from Yahoo Finance and performs data cleaning.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from typing import List, Tuple, Optional


def download_data(
    tickers: List[str],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    years: int = 10
) -> pd.DataFrame:
    """
    Download historical adjusted close prices from Yahoo Finance.

    Args:
        tickers: List of ticker symbols
        start_date: Start date in 'YYYY-MM-DD' format (optional)
        end_date: End date in 'YYYY-MM-DD' format (optional)
        years: Number of years of historical data if dates not specified

    Returns:
        DataFrame with adjusted close prices for each ticker
    """
    if end_date is None:
        end_date = datetime.now().strftime('%Y-%m-%d')

    if start_date is None:
        start_dt = datetime.strptime(end_date, '%Y-%m-%d') - timedelta(days=years * 365)
        start_date = start_dt.strftime('%Y-%m-%d')

    print(f"Downloading data from {start_date} to {end_date}...")

    data = yf.download(tickers, start=start_date, end=end_date, progress=False)

    # Extract adjusted close prices
    if 'Adj Close' in data.columns.get_level_values(0):
        prices = data['Adj Close']
    elif 'Close' in data.columns.get_level_values(0):
        prices = data['Close']
    else:
        prices = data

    # Ensure we have a DataFrame even for single ticker
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    print(f"Downloaded {len(prices)} rows of data for {len(prices.columns)} tickers")
    return prices


def remove_missing_data(
    prices: pd.DataFrame,
    max_missing_pct: float = 0.1
) -> pd.DataFrame:
    """
    Remove tickers with too many missing values and forward-fill remaining NAs.

    Args:
        prices: DataFrame of prices
        max_missing_pct: Maximum percentage of missing values allowed per ticker

    Returns:
        Cleaned DataFrame
    """
    initial_tickers = prices.columns.tolist()

    # Calculate missing percentage per ticker
    missing_pct = prices.isnull().sum() / len(prices)

    # Remove tickers with too many missing values
    valid_tickers = missing_pct[missing_pct <= max_missing_pct].index.tolist()
    removed_tickers = set(initial_tickers) - set(valid_tickers)

    if removed_tickers:
        print(f"Removed tickers with >{max_missing_pct*100}% missing data: {removed_tickers}")

    prices = prices[valid_tickers]

    # Forward fill remaining NAs
    prices = prices.ffill()

    # Drop any remaining rows with NAs (at the beginning)
    prices = prices.dropna()

    print(f"After cleaning: {len(prices)} rows, {len(prices.columns)} tickers")
    return prices


def remove_outliers(
    returns: pd.DataFrame,
    n_std: float = 5.0
) -> pd.DataFrame:
    """
    Remove outliers from returns data using z-score method.
    Outliers are replaced with NaN and then forward-filled.

    Args:
        returns: DataFrame of returns
        n_std: Number of standard deviations for outlier threshold

    Returns:
        DataFrame with outliers removed
    """
    # Calculate z-scores
    mean = returns.mean()
    std = returns.std()
    z_scores = (returns - mean) / std

    # Identify outliers
    outliers = np.abs(z_scores) > n_std
    n_outliers = outliers.sum().sum()

    if n_outliers > 0:
        print(f"Found {n_outliers} outliers (>{n_std} std), replacing with forward-fill")
        returns = returns.mask(outliers)
        returns = returns.ffill().bfill()

    return returns


def calculate_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate daily log returns from prices.

    Args:
        prices: DataFrame of prices

    Returns:
        DataFrame of log returns
    """
    returns = np.log(prices / prices.shift(1))
    returns = returns.dropna()
    return returns


def load_and_clean_data(
    tickers: List[str],
    years: int = 10,
    max_missing_pct: float = 0.1,
    outlier_std: float = 5.0
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Main function to load and clean data.

    Args:
        tickers: List of ticker symbols
        years: Number of years of historical data
        max_missing_pct: Maximum percentage of missing values allowed
        outlier_std: Number of standard deviations for outlier detection

    Returns:
        Tuple of (prices DataFrame, returns DataFrame)
    """
    # Download data
    prices = download_data(tickers, years=years)

    # Clean missing data
    prices = remove_missing_data(prices, max_missing_pct)

    # Calculate returns
    returns = calculate_returns(prices)

    # Remove outliers from returns
    returns = remove_outliers(returns, outlier_std)

    # Align prices with returns (drop first row)
    prices = prices.loc[returns.index]

    return prices, returns


if __name__ == "__main__":
    # Test with sample tickers
    tickers = [
        # Thai Export
        'DELTA.BK', 'HANA.BK', 'STA.BK', 'IVL.BK', 'PTTGC.BK',
        # Thai Domestic
        'CPALL.BK', 'AOT.BK', 'BDMS.BK', 'SCB.BK', 'CPN.BK', 'MINT.BK',
        # Global
        'WDC', 'THD',
        # Fixed Income
        'LEMB', 'VWOB', 'EMLC',
        # FX
        'THB=X'
    ]

    prices, returns = load_and_clean_data(tickers, years=10)
    print(f"\nFinal data shape: {prices.shape}")
    print(f"Date range: {prices.index[0]} to {prices.index[-1]}")
    print(f"Available tickers: {prices.columns.tolist()}")
