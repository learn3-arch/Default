"""
Portfolio Optimization Module
Mean-variance optimization using scipy with no short-selling constraint.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from typing import Tuple, Optional, Dict, Any


def calculate_portfolio_stats(
    weights: np.ndarray,
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    trading_days: int = 252
) -> Tuple[float, float]:
    """
    Calculate annualized portfolio return and volatility.

    Args:
        weights: Portfolio weights
        mean_returns: Mean daily returns
        cov_matrix: Covariance matrix of returns
        trading_days: Number of trading days per year

    Returns:
        Tuple of (annualized return, annualized volatility)
    """
    portfolio_return = np.sum(mean_returns * weights) * trading_days
    portfolio_std = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))) * np.sqrt(trading_days)
    return portfolio_return, portfolio_std


def negative_sharpe_ratio(
    weights: np.ndarray,
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    risk_free_rate: float = 0.02,
    trading_days: int = 252
) -> float:
    """
    Calculate negative Sharpe ratio for minimization.

    Args:
        weights: Portfolio weights
        mean_returns: Mean daily returns
        cov_matrix: Covariance matrix of returns
        risk_free_rate: Annual risk-free rate
        trading_days: Number of trading days per year

    Returns:
        Negative Sharpe ratio
    """
    p_return, p_std = calculate_portfolio_stats(weights, mean_returns, cov_matrix, trading_days)
    sharpe = (p_return - risk_free_rate) / p_std
    return -sharpe


def portfolio_volatility(
    weights: np.ndarray,
    cov_matrix: np.ndarray,
    trading_days: int = 252
) -> float:
    """
    Calculate annualized portfolio volatility.

    Args:
        weights: Portfolio weights
        cov_matrix: Covariance matrix of returns
        trading_days: Number of trading days per year

    Returns:
        Annualized volatility
    """
    return np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))) * np.sqrt(trading_days)


def optimize_max_sharpe(
    returns: pd.DataFrame,
    risk_free_rate: float = 0.02,
    trading_days: int = 252
) -> Dict[str, Any]:
    """
    Find portfolio weights that maximize Sharpe ratio.
    Constraint: No short-selling (weights >= 0).

    Args:
        returns: DataFrame of daily returns
        risk_free_rate: Annual risk-free rate
        trading_days: Number of trading days per year

    Returns:
        Dictionary with optimal weights and portfolio statistics
    """
    n_assets = len(returns.columns)
    mean_returns = returns.mean().values
    cov_matrix = returns.cov().values

    # Initial guess: equal weights
    init_weights = np.ones(n_assets) / n_assets

    # Constraints
    constraints = [
        {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}  # Weights sum to 1
    ]

    # Bounds: No short-selling (0 <= weight <= 1)
    bounds = tuple((0, 1) for _ in range(n_assets))

    # Optimize
    result = minimize(
        negative_sharpe_ratio,
        init_weights,
        args=(mean_returns, cov_matrix, risk_free_rate, trading_days),
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000, 'ftol': 1e-10}
    )

    optimal_weights = result.x
    p_return, p_std = calculate_portfolio_stats(optimal_weights, mean_returns, cov_matrix, trading_days)
    sharpe = (p_return - risk_free_rate) / p_std

    return {
        'weights': dict(zip(returns.columns, optimal_weights)),
        'expected_return': p_return,
        'volatility': p_std,
        'sharpe_ratio': sharpe,
        'success': result.success
    }


def optimize_min_variance(
    returns: pd.DataFrame,
    trading_days: int = 252
) -> Dict[str, Any]:
    """
    Find minimum variance portfolio weights.
    Constraint: No short-selling (weights >= 0).

    Args:
        returns: DataFrame of daily returns
        trading_days: Number of trading days per year

    Returns:
        Dictionary with optimal weights and portfolio statistics
    """
    n_assets = len(returns.columns)
    mean_returns = returns.mean().values
    cov_matrix = returns.cov().values

    # Initial guess: equal weights
    init_weights = np.ones(n_assets) / n_assets

    # Constraints
    constraints = [
        {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}  # Weights sum to 1
    ]

    # Bounds: No short-selling (0 <= weight <= 1)
    bounds = tuple((0, 1) for _ in range(n_assets))

    # Optimize
    result = minimize(
        portfolio_volatility,
        init_weights,
        args=(cov_matrix, trading_days),
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000, 'ftol': 1e-10}
    )

    optimal_weights = result.x
    p_return, p_std = calculate_portfolio_stats(optimal_weights, mean_returns, cov_matrix, trading_days)

    return {
        'weights': dict(zip(returns.columns, optimal_weights)),
        'expected_return': p_return,
        'volatility': p_std,
        'success': result.success
    }


def optimize_target_return(
    returns: pd.DataFrame,
    target_return: float,
    trading_days: int = 252
) -> Dict[str, Any]:
    """
    Find minimum variance portfolio for a target return.
    Constraint: No short-selling (weights >= 0).

    Args:
        returns: DataFrame of daily returns
        target_return: Target annual return
        trading_days: Number of trading days per year

    Returns:
        Dictionary with optimal weights and portfolio statistics
    """
    n_assets = len(returns.columns)
    mean_returns = returns.mean().values
    cov_matrix = returns.cov().values

    # Initial guess: equal weights
    init_weights = np.ones(n_assets) / n_assets

    # Constraints
    constraints = [
        {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},  # Weights sum to 1
        {'type': 'eq', 'fun': lambda x: np.sum(mean_returns * x) * trading_days - target_return}  # Target return
    ]

    # Bounds: No short-selling (0 <= weight <= 1)
    bounds = tuple((0, 1) for _ in range(n_assets))

    # Optimize
    result = minimize(
        portfolio_volatility,
        init_weights,
        args=(cov_matrix, trading_days),
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000, 'ftol': 1e-10}
    )

    optimal_weights = result.x
    p_return, p_std = calculate_portfolio_stats(optimal_weights, mean_returns, cov_matrix, trading_days)

    return {
        'weights': dict(zip(returns.columns, optimal_weights)),
        'expected_return': p_return,
        'volatility': p_std,
        'success': result.success
    }


def backtest_portfolio(
    prices: pd.DataFrame,
    weights: Dict[str, float],
    initial_value: float = 100.0
) -> pd.DataFrame:
    """
    Backtest portfolio with given weights (buy and hold strategy).

    Args:
        prices: DataFrame of prices
        weights: Dictionary of ticker -> weight
        initial_value: Initial portfolio value

    Returns:
        DataFrame with portfolio values and returns
    """
    # Filter and align weights with available tickers
    available_tickers = [t for t in weights.keys() if t in prices.columns]
    weight_arr = np.array([weights[t] for t in available_tickers])

    # Normalize weights
    weight_arr = weight_arr / weight_arr.sum()

    # Get prices for available tickers
    prices_subset = prices[available_tickers]

    # Calculate daily returns
    daily_returns = prices_subset.pct_change().dropna()

    # Calculate portfolio returns
    portfolio_returns = (daily_returns * weight_arr).sum(axis=1)

    # Calculate cumulative portfolio value
    portfolio_value = initial_value * (1 + portfolio_returns).cumprod()

    # Create result DataFrame
    result = pd.DataFrame({
        'portfolio_value': portfolio_value,
        'daily_return': portfolio_returns,
        'cumulative_return': portfolio_value / initial_value - 1
    })

    return result


def calculate_backtest_metrics(backtest_result: pd.DataFrame) -> Dict[str, float]:
    """
    Calculate performance metrics from backtest results.

    Args:
        backtest_result: DataFrame from backtest_portfolio

    Returns:
        Dictionary of performance metrics
    """
    daily_returns = backtest_result['daily_return']

    total_return = backtest_result['cumulative_return'].iloc[-1]
    n_days = len(daily_returns)
    n_years = n_days / 252

    annualized_return = (1 + total_return) ** (1 / n_years) - 1
    annualized_volatility = daily_returns.std() * np.sqrt(252)
    sharpe_ratio = annualized_return / annualized_volatility if annualized_volatility > 0 else 0

    # Maximum drawdown
    cumulative = (1 + daily_returns).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min()

    return {
        'total_return': total_return,
        'annualized_return': annualized_return,
        'annualized_volatility': annualized_volatility,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown,
        'n_days': n_days
    }


if __name__ == "__main__":
    from data_loader import load_and_clean_data

    # Test with sample tickers
    tickers = [
        'DELTA.BK', 'HANA.BK', 'STA.BK', 'IVL.BK', 'PTTGC.BK',
        'CPALL.BK', 'AOT.BK', 'BDMS.BK', 'SCB.BK', 'CPN.BK', 'MINT.BK',
        'WDC', 'THD', 'LEMB', 'VWOB', 'EMLC', 'THB=X'
    ]

    prices, returns = load_and_clean_data(tickers, years=10)

    # Optimize for max Sharpe ratio
    result = optimize_max_sharpe(returns)

    print("\n=== Maximum Sharpe Ratio Portfolio ===")
    print(f"Expected Annual Return: {result['expected_return']:.2%}")
    print(f"Annual Volatility: {result['volatility']:.2%}")
    print(f"Sharpe Ratio: {result['sharpe_ratio']:.3f}")
    print("\nOptimal Weights:")
    for ticker, weight in sorted(result['weights'].items(), key=lambda x: -x[1]):
        if weight > 0.001:
            print(f"  {ticker}: {weight:.2%}")

    # Backtest
    backtest = backtest_portfolio(prices, result['weights'])
    metrics = calculate_backtest_metrics(backtest)

    print("\n=== Backtest Results ===")
    print(f"Total Return: {metrics['total_return']:.2%}")
    print(f"Annualized Return: {metrics['annualized_return']:.2%}")
    print(f"Annualized Volatility: {metrics['annualized_volatility']:.2%}")
    print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.3f}")
    print(f"Max Drawdown: {metrics['max_drawdown']:.2%}")
