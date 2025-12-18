"""
Scenario Modeling Module
Stress scenario simulation using Geometric Brownian Motion (GBM).
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta


@dataclass
class StressScenarioConfig:
    """
    Configuration for stress scenario simulation.

    Attributes:
        name: Name of the scenario
        start_date: When the stress scenario begins
        duration_days: Duration of the stress scenario in trading days
        affected_assets: List of tickers affected by the scenario
        expected_drop_mean: Expected mean drop in affected assets (e.g., -0.10 for -10%)
        expected_drop_std: Standard deviation of the drop (e.g., 0.02 for +-2%)
        volatility_increase: Multiplicative factor for volatility increase (e.g., 1.10 for +10%)
        correlation_increase: Optional increase in correlation among affected assets
    """
    name: str
    start_date: Optional[str] = None  # 'YYYY-MM-DD', defaults to end of historical data
    duration_days: int = 252  # 1 year of trading days
    affected_assets: List[str] = field(default_factory=list)
    expected_drop_mean: float = -0.10  # -10%
    expected_drop_std: float = 0.02  # +-2%
    volatility_increase: float = 1.10  # +10%
    correlation_increase: float = 0.0  # No correlation increase by default


def create_trump_tariff_scenario(
    thai_assets: List[str],
    start_date: Optional[str] = None,
    duration_days: int = 252
) -> StressScenarioConfig:
    """
    Create a Trump tariffs stress scenario configuration.
    Baseline: Thai assets drop by 10% +/- 2%, volatility increases by 10%.

    Args:
        thai_assets: List of Thai-related asset tickers
        start_date: When the scenario starts
        duration_days: Duration in trading days

    Returns:
        StressScenarioConfig for Trump tariffs scenario
    """
    return StressScenarioConfig(
        name="Trump Tariffs",
        start_date=start_date,
        duration_days=duration_days,
        affected_assets=thai_assets,
        expected_drop_mean=-0.10,
        expected_drop_std=0.02,
        volatility_increase=1.10
    )


def simulate_gbm(
    initial_price: float,
    mu: float,
    sigma: float,
    n_days: int,
    n_simulations: int = 1000,
    dt: float = 1/252
) -> np.ndarray:
    """
    Simulate price paths using Geometric Brownian Motion.

    dS = mu * S * dt + sigma * S * dW

    Args:
        initial_price: Starting price
        mu: Drift (annualized)
        sigma: Volatility (annualized)
        n_days: Number of days to simulate
        n_simulations: Number of simulation paths
        dt: Time step (default: 1 trading day)

    Returns:
        Array of shape (n_simulations, n_days + 1) with price paths
    """
    # Generate random shocks
    np.random.seed(None)  # Ensure randomness
    dW = np.random.standard_normal((n_simulations, n_days))

    # Initialize price array
    prices = np.zeros((n_simulations, n_days + 1))
    prices[:, 0] = initial_price

    # Simulate paths
    for t in range(1, n_days + 1):
        prices[:, t] = prices[:, t-1] * np.exp(
            (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * dW[:, t-1]
        )

    return prices


def simulate_correlated_gbm(
    initial_prices: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    correlation_matrix: np.ndarray,
    n_days: int,
    n_simulations: int = 1000,
    dt: float = 1/252
) -> np.ndarray:
    """
    Simulate correlated price paths using Geometric Brownian Motion.

    Args:
        initial_prices: Array of starting prices for each asset
        mu: Array of drifts (annualized) for each asset
        sigma: Array of volatilities (annualized) for each asset
        correlation_matrix: Correlation matrix of returns
        n_days: Number of days to simulate
        n_simulations: Number of simulation paths
        dt: Time step (default: 1 trading day)

    Returns:
        Array of shape (n_simulations, n_assets, n_days + 1) with price paths
    """
    n_assets = len(initial_prices)

    # Cholesky decomposition for correlated random variables
    L = np.linalg.cholesky(correlation_matrix)

    # Initialize price array
    prices = np.zeros((n_simulations, n_assets, n_days + 1))
    prices[:, :, 0] = initial_prices

    # Simulate paths
    for t in range(1, n_days + 1):
        # Generate independent standard normal random variables
        Z = np.random.standard_normal((n_simulations, n_assets))

        # Correlate them using Cholesky decomposition
        correlated_Z = Z @ L.T

        # Update prices
        for i in range(n_assets):
            prices[:, i, t] = prices[:, i, t-1] * np.exp(
                (mu[i] - 0.5 * sigma[i]**2) * dt + sigma[i] * np.sqrt(dt) * correlated_Z[:, i]
            )

    return prices


def apply_stress_scenario(
    returns: pd.DataFrame,
    prices: pd.DataFrame,
    scenario: StressScenarioConfig,
    n_simulations: int = 1000
) -> Dict:
    """
    Apply stress scenario to simulate future price paths.

    Args:
        returns: Historical returns DataFrame
        prices: Historical prices DataFrame
        scenario: Stress scenario configuration
        n_simulations: Number of Monte Carlo simulations

    Returns:
        Dictionary with simulation results
    """
    tickers = returns.columns.tolist()
    n_assets = len(tickers)

    # Calculate historical statistics
    hist_mean_returns = returns.mean().values * 252  # Annualized
    hist_volatility = returns.std().values * np.sqrt(252)  # Annualized
    hist_correlation = returns.corr().values

    # Get last prices as starting point
    last_prices = prices.iloc[-1].values

    # Identify affected assets
    affected_indices = [i for i, t in enumerate(tickers) if t in scenario.affected_assets]
    unaffected_indices = [i for i, t in enumerate(tickers) if t not in scenario.affected_assets]

    # Adjust parameters for affected assets
    adjusted_mu = hist_mean_returns.copy()
    adjusted_sigma = hist_volatility.copy()
    adjusted_correlation = hist_correlation.copy()

    # Apply stress to affected assets
    for idx in affected_indices:
        # Apply expected drop (as adjustment to drift)
        # The drop is modeled as a shock that occurs over the stress period
        drop = np.random.normal(scenario.expected_drop_mean, scenario.expected_drop_std)
        # Convert drop to annualized drift adjustment
        adjusted_mu[idx] = (drop / (scenario.duration_days / 252)) + hist_mean_returns[idx]

        # Increase volatility
        adjusted_sigma[idx] = hist_volatility[idx] * scenario.volatility_increase

    # Optionally increase correlation among affected assets
    if scenario.correlation_increase > 0 and len(affected_indices) > 1:
        for i in affected_indices:
            for j in affected_indices:
                if i != j:
                    adjusted_correlation[i, j] = min(
                        adjusted_correlation[i, j] + scenario.correlation_increase,
                        0.99
                    )

    # Ensure correlation matrix is positive definite
    min_eigenvalue = np.min(np.linalg.eigvalsh(adjusted_correlation))
    if min_eigenvalue < 0:
        adjusted_correlation += np.eye(n_assets) * (-min_eigenvalue + 0.01)
        # Renormalize to correlation matrix
        D = np.sqrt(np.diag(adjusted_correlation))
        adjusted_correlation = adjusted_correlation / np.outer(D, D)

    # Run simulation
    simulated_prices = simulate_correlated_gbm(
        initial_prices=last_prices,
        mu=adjusted_mu,
        sigma=adjusted_sigma,
        correlation_matrix=adjusted_correlation,
        n_days=scenario.duration_days,
        n_simulations=n_simulations
    )

    # Calculate simulation statistics
    final_prices = simulated_prices[:, :, -1]
    simulation_returns = (final_prices - last_prices) / last_prices

    return {
        'scenario_name': scenario.name,
        'duration_days': scenario.duration_days,
        'affected_assets': scenario.affected_assets,
        'tickers': tickers,
        'initial_prices': dict(zip(tickers, last_prices)),
        'simulated_prices': simulated_prices,  # Shape: (n_simulations, n_assets, n_days+1)
        'adjusted_drift': dict(zip(tickers, adjusted_mu)),
        'adjusted_volatility': dict(zip(tickers, adjusted_sigma)),
        'simulation_returns_mean': dict(zip(tickers, simulation_returns.mean(axis=0))),
        'simulation_returns_std': dict(zip(tickers, simulation_returns.std(axis=0))),
        'simulation_returns_5pct': dict(zip(tickers, np.percentile(simulation_returns, 5, axis=0))),
        'simulation_returns_95pct': dict(zip(tickers, np.percentile(simulation_returns, 95, axis=0)))
    }


def calculate_portfolio_stress_returns(
    stress_result: Dict,
    weights: Dict[str, float],
    n_simulations: int = None
) -> Dict:
    """
    Calculate portfolio returns under stress scenario.

    Args:
        stress_result: Result from apply_stress_scenario
        weights: Dictionary of ticker -> weight
        n_simulations: Number of simulations (inferred from stress_result if None)

    Returns:
        Dictionary with portfolio stress test results
    """
    tickers = stress_result['tickers']
    simulated_prices = stress_result['simulated_prices']

    if n_simulations is None:
        n_simulations = simulated_prices.shape[0]

    # Align weights with available tickers
    weight_arr = np.array([weights.get(t, 0) for t in tickers])
    weight_arr = weight_arr / weight_arr.sum()  # Normalize

    # Calculate portfolio values for each simulation
    # Shape: (n_simulations, n_days+1)
    portfolio_values = np.sum(simulated_prices * weight_arr.reshape(1, -1, 1), axis=1)

    # Normalize to start at 100
    initial_portfolio_value = portfolio_values[:, 0].mean()
    portfolio_values = portfolio_values / initial_portfolio_value * 100

    # Calculate portfolio returns
    portfolio_final_returns = (portfolio_values[:, -1] - 100) / 100

    # Calculate daily returns for each path
    portfolio_daily_returns = np.diff(portfolio_values, axis=1) / portfolio_values[:, :-1]

    # Calculate statistics
    return {
        'scenario_name': stress_result['scenario_name'],
        'duration_days': stress_result['duration_days'],
        'portfolio_values': portfolio_values,  # Shape: (n_simulations, n_days+1)
        'portfolio_daily_returns': portfolio_daily_returns,
        'mean_final_return': float(portfolio_final_returns.mean()),
        'std_final_return': float(portfolio_final_returns.std()),
        'var_5pct': float(np.percentile(portfolio_final_returns, 5)),
        'var_1pct': float(np.percentile(portfolio_final_returns, 1)),
        'cvar_5pct': float(portfolio_final_returns[portfolio_final_returns <= np.percentile(portfolio_final_returns, 5)].mean()),
        'median_final_return': float(np.percentile(portfolio_final_returns, 50)),
        'percentile_5': float(np.percentile(portfolio_final_returns, 5)),
        'percentile_25': float(np.percentile(portfolio_final_returns, 25)),
        'percentile_75': float(np.percentile(portfolio_final_returns, 75)),
        'percentile_95': float(np.percentile(portfolio_final_returns, 95)),
        'prob_negative': float((portfolio_final_returns < 0).mean()),
        'prob_loss_10pct': float((portfolio_final_returns < -0.10).mean()),
        'prob_loss_20pct': float((portfolio_final_returns < -0.20).mean())
    }


def generate_stress_paths_summary(
    stress_result: Dict,
    weights: Dict[str, float]
) -> pd.DataFrame:
    """
    Generate summary DataFrame of stress scenario simulation paths.

    Args:
        stress_result: Result from apply_stress_scenario
        weights: Portfolio weights

    Returns:
        DataFrame with percentile paths over time
    """
    portfolio_stress = calculate_portfolio_stress_returns(stress_result, weights)
    portfolio_values = portfolio_stress['portfolio_values']

    # Calculate percentiles at each time step
    percentiles = [5, 25, 50, 75, 95]
    summary_data = {}

    for p in percentiles:
        summary_data[f'p{p}'] = np.percentile(portfolio_values, p, axis=0)

    summary_data['mean'] = portfolio_values.mean(axis=0)

    df = pd.DataFrame(summary_data)
    df.index.name = 'day'

    return df


if __name__ == "__main__":
    from data_loader import load_and_clean_data
    from portfolio_optimization import optimize_max_sharpe

    # Define tickers
    tickers = [
        'DELTA.BK', 'HANA.BK', 'STA.BK', 'IVL.BK', 'PTTGC.BK',
        'CPALL.BK', 'AOT.BK', 'BDMS.BK', 'SCB.BK', 'CPN.BK', 'MINT.BK',
        'WDC', 'THD', 'LEMB', 'VWOB', 'EMLC', 'THB=X'
    ]

    # Thai-related assets for stress scenario
    thai_assets = [
        'DELTA.BK', 'HANA.BK', 'STA.BK', 'IVL.BK', 'PTTGC.BK',
        'CPALL.BK', 'AOT.BK', 'BDMS.BK', 'SCB.BK', 'CPN.BK', 'MINT.BK',
        'THD', 'THB=X'
    ]

    # Load data
    prices, returns = load_and_clean_data(tickers, years=10)

    # Optimize portfolio
    opt_result = optimize_max_sharpe(returns)
    weights = opt_result['weights']

    # Create stress scenario
    scenario = create_trump_tariff_scenario(
        thai_assets=thai_assets,
        duration_days=252
    )

    # Apply stress scenario
    stress_result = apply_stress_scenario(
        returns=returns,
        prices=prices,
        scenario=scenario,
        n_simulations=1000
    )

    # Calculate portfolio stress returns
    portfolio_stress = calculate_portfolio_stress_returns(stress_result, weights)

    print("\n=== Stress Scenario Results ===")
    print(f"Scenario: {portfolio_stress['scenario_name']}")
    print(f"Duration: {portfolio_stress['duration_days']} trading days")
    print(f"\nPortfolio Return Distribution:")
    print(f"  Mean: {portfolio_stress['mean_final_return']:.2%}")
    print(f"  Median: {portfolio_stress['median_final_return']:.2%}")
    print(f"  Std Dev: {portfolio_stress['std_final_return']:.2%}")
    print(f"  5th percentile: {portfolio_stress['percentile_5']:.2%}")
    print(f"  95th percentile: {portfolio_stress['percentile_95']:.2%}")
    print(f"\nRisk Metrics:")
    print(f"  VaR (5%): {portfolio_stress['var_5pct']:.2%}")
    print(f"  CVaR (5%): {portfolio_stress['cvar_5pct']:.2%}")
    print(f"  P(Loss): {portfolio_stress['prob_negative']:.2%}")
    print(f"  P(Loss > 10%): {portfolio_stress['prob_loss_10pct']:.2%}")
    print(f"  P(Loss > 20%): {portfolio_stress['prob_loss_20pct']:.2%}")
