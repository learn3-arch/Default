"""
Main Module
Orchestrates portfolio optimization, backtesting, and stress scenario simulation.
Outputs results in JSON format.
"""

import json
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional, Any

from data_loader import load_and_clean_data
from portfolio_optimization import (
    optimize_max_sharpe,
    optimize_min_variance,
    backtest_portfolio,
    calculate_backtest_metrics
)
from scenario_modeling import (
    StressScenarioConfig,
    create_trump_tariff_scenario,
    apply_stress_scenario,
    calculate_portfolio_stress_returns,
    generate_stress_paths_summary
)


def run_portfolio_analysis(
    tickers: List[str],
    thai_assets: List[str],
    historical_years: int = 10,
    forward_days: int = 252,
    stress_scenario_config: Optional[StressScenarioConfig] = None,
    n_simulations: int = 1000,
    risk_free_rate: float = 0.02,
    output_file: Optional[str] = None
) -> Dict[str, Any]:
    """
    Run complete portfolio analysis including optimization, backtesting, and stress testing.

    Args:
        tickers: List of all ticker symbols
        thai_assets: List of Thai-related assets for stress scenario
        historical_years: Years of historical data
        forward_days: Number of forward-looking simulation days
        stress_scenario_config: Custom stress scenario configuration (or use default Trump tariffs)
        n_simulations: Number of Monte Carlo simulations
        risk_free_rate: Annual risk-free rate for Sharpe ratio calculation
        output_file: Path to save JSON output (optional)

    Returns:
        Dictionary with complete analysis results
    """
    print("=" * 60)
    print("PORTFOLIO OPTIMIZATION WITH STRESS TESTING")
    print("=" * 60)

    # Step 1: Load and clean data
    print("\n[1/5] Loading and cleaning data...")
    prices, returns = load_and_clean_data(tickers, years=historical_years)

    available_tickers = prices.columns.tolist()
    print(f"Available tickers after cleaning: {available_tickers}")

    # Update thai_assets to only include available ones
    thai_assets_available = [t for t in thai_assets if t in available_tickers]

    # Step 2: Portfolio optimization
    print("\n[2/5] Running portfolio optimization...")
    opt_result = optimize_max_sharpe(returns, risk_free_rate=risk_free_rate)
    min_var_result = optimize_min_variance(returns)

    print(f"Max Sharpe Portfolio:")
    print(f"  Expected Return: {opt_result['expected_return']:.2%}")
    print(f"  Volatility: {opt_result['volatility']:.2%}")
    print(f"  Sharpe Ratio: {opt_result['sharpe_ratio']:.3f}")

    # Step 3: Historical backtest
    print("\n[3/5] Running historical backtest...")
    backtest_result = backtest_portfolio(prices, opt_result['weights'])
    backtest_metrics = calculate_backtest_metrics(backtest_result)

    print(f"Backtest Results ({backtest_metrics['n_days']} days):")
    print(f"  Total Return: {backtest_metrics['total_return']:.2%}")
    print(f"  Annualized Return: {backtest_metrics['annualized_return']:.2%}")
    print(f"  Max Drawdown: {backtest_metrics['max_drawdown']:.2%}")

    # Step 4: Stress scenario simulation
    print("\n[4/5] Running stress scenario simulation...")

    if stress_scenario_config is None:
        stress_scenario_config = create_trump_tariff_scenario(
            thai_assets=thai_assets_available,
            duration_days=forward_days
        )

    stress_result = apply_stress_scenario(
        returns=returns,
        prices=prices,
        scenario=stress_scenario_config,
        n_simulations=n_simulations
    )

    portfolio_stress = calculate_portfolio_stress_returns(
        stress_result,
        opt_result['weights']
    )

    stress_paths = generate_stress_paths_summary(stress_result, opt_result['weights'])

    print(f"Stress Scenario: {stress_scenario_config.name}")
    print(f"  Duration: {stress_scenario_config.duration_days} trading days")
    print(f"  Affected Assets: {len(stress_scenario_config.affected_assets)}")
    print(f"  Mean Return: {portfolio_stress['mean_final_return']:.2%}")
    print(f"  VaR (5%): {portfolio_stress['var_5pct']:.2%}")

    # Step 5: Compile results
    print("\n[5/5] Compiling results...")

    # Convert numpy types to Python native types for JSON serialization
    def convert_to_native(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, dict):
            return {k: convert_to_native(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_native(v) for v in obj]
        elif isinstance(obj, pd.DataFrame):
            return obj.to_dict(orient='list')
        elif isinstance(obj, pd.Series):
            return obj.to_dict()
        return obj

    # Prepare backtest returns as list
    backtest_returns_data = {
        'dates': backtest_result.index.strftime('%Y-%m-%d').tolist(),
        'portfolio_value': backtest_result['portfolio_value'].tolist(),
        'daily_return': backtest_result['daily_return'].tolist(),
        'cumulative_return': backtest_result['cumulative_return'].tolist()
    }

    # Prepare stress simulation returns
    # Sample paths for output (mean and percentiles)
    stress_simulation_data = {
        'days': list(range(stress_scenario_config.duration_days + 1)),
        'mean_path': stress_paths['mean'].tolist(),
        'percentile_5': stress_paths['p5'].tolist(),
        'percentile_25': stress_paths['p25'].tolist(),
        'percentile_50': stress_paths['p50'].tolist(),
        'percentile_75': stress_paths['p75'].tolist(),
        'percentile_95': stress_paths['p95'].tolist()
    }

    results = {
        'metadata': {
            'run_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'historical_years': historical_years,
            'forward_days': forward_days,
            'n_simulations': n_simulations,
            'risk_free_rate': risk_free_rate,
            'available_tickers': available_tickers,
            'data_start_date': prices.index[0].strftime('%Y-%m-%d'),
            'data_end_date': prices.index[-1].strftime('%Y-%m-%d')
        },
        'optimal_weights': convert_to_native(opt_result['weights']),
        'optimization_stats': {
            'expected_return': convert_to_native(opt_result['expected_return']),
            'volatility': convert_to_native(opt_result['volatility']),
            'sharpe_ratio': convert_to_native(opt_result['sharpe_ratio']),
            'optimization_success': opt_result['success']
        },
        'minimum_variance_weights': convert_to_native(min_var_result['weights']),
        'minimum_variance_stats': {
            'expected_return': convert_to_native(min_var_result['expected_return']),
            'volatility': convert_to_native(min_var_result['volatility']),
            'optimization_success': min_var_result['success']
        },
        'backtest_metrics': convert_to_native(backtest_metrics),
        'backtest_returns': backtest_returns_data,
        'stress_scenario': {
            'name': stress_scenario_config.name,
            'duration_days': stress_scenario_config.duration_days,
            'affected_assets': stress_scenario_config.affected_assets,
            'expected_drop_mean': stress_scenario_config.expected_drop_mean,
            'expected_drop_std': stress_scenario_config.expected_drop_std,
            'volatility_increase': stress_scenario_config.volatility_increase
        },
        'stress_portfolio_metrics': {
            'mean_final_return': portfolio_stress['mean_final_return'],
            'std_final_return': portfolio_stress['std_final_return'],
            'median_final_return': portfolio_stress['median_final_return'],
            'var_5pct': portfolio_stress['var_5pct'],
            'var_1pct': portfolio_stress['var_1pct'],
            'cvar_5pct': portfolio_stress['cvar_5pct'],
            'percentile_5': portfolio_stress['percentile_5'],
            'percentile_25': portfolio_stress['percentile_25'],
            'percentile_75': portfolio_stress['percentile_75'],
            'percentile_95': portfolio_stress['percentile_95'],
            'prob_negative': portfolio_stress['prob_negative'],
            'prob_loss_10pct': portfolio_stress['prob_loss_10pct'],
            'prob_loss_20pct': portfolio_stress['prob_loss_20pct']
        },
        'stress_simulation_returns': stress_simulation_data,
        'asset_stress_impacts': {
            'adjusted_drift': convert_to_native(stress_result['adjusted_drift']),
            'adjusted_volatility': convert_to_native(stress_result['adjusted_volatility']),
            'simulation_returns_mean': convert_to_native(stress_result['simulation_returns_mean']),
            'simulation_returns_std': convert_to_native(stress_result['simulation_returns_std']),
            'simulation_returns_5pct': convert_to_native(stress_result['simulation_returns_5pct']),
            'simulation_returns_95pct': convert_to_native(stress_result['simulation_returns_95pct'])
        }
    }

    # Save to file if specified
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_file}")

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)

    return results


def main():
    """Main entry point."""

    # Define ticker universe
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

    # Thai-related assets (affected by Trump tariffs)
    thai_assets = [
        # Thai Export (most affected)
        'DELTA.BK', 'HANA.BK', 'STA.BK', 'IVL.BK', 'PTTGC.BK',
        # Thai Domestic (moderately affected)
        'CPALL.BK', 'AOT.BK', 'BDMS.BK', 'SCB.BK', 'CPN.BK', 'MINT.BK',
        # Thai ETF and FX
        'THD', 'THB=X'
    ]

    # Run analysis
    results = run_portfolio_analysis(
        tickers=tickers,
        thai_assets=thai_assets,
        historical_years=10,
        forward_days=252,  # 1 year forward looking
        n_simulations=1000,
        risk_free_rate=0.02,
        output_file='portfolio_analysis_results.json'
    )

    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    print("\n--- Optimal Portfolio Weights (Non-zero) ---")
    weights = results['optimal_weights']
    for ticker, weight in sorted(weights.items(), key=lambda x: -x[1]):
        if weight > 0.001:
            print(f"  {ticker}: {weight:.2%}")

    print("\n--- Historical Backtest Performance ---")
    metrics = results['backtest_metrics']
    print(f"  Total Return: {metrics['total_return']:.2%}")
    print(f"  Annualized Return: {metrics['annualized_return']:.2%}")
    print(f"  Annualized Volatility: {metrics['annualized_volatility']:.2%}")
    print(f"  Sharpe Ratio: {metrics['sharpe_ratio']:.3f}")
    print(f"  Max Drawdown: {metrics['max_drawdown']:.2%}")

    print("\n--- Stress Scenario Forward Returns ---")
    stress_metrics = results['stress_portfolio_metrics']
    print(f"  Scenario: {results['stress_scenario']['name']}")
    print(f"  Mean Return: {stress_metrics['mean_final_return']:.2%}")
    print(f"  Median Return: {stress_metrics['median_final_return']:.2%}")
    print(f"  5th Percentile: {stress_metrics['percentile_5']:.2%}")
    print(f"  95th Percentile: {stress_metrics['percentile_95']:.2%}")
    print(f"  VaR (5%): {stress_metrics['var_5pct']:.2%}")
    print(f"  CVaR (5%): {stress_metrics['cvar_5pct']:.2%}")
    print(f"  P(Loss): {stress_metrics['prob_negative']:.2%}")
    print(f"  P(Loss > 10%): {stress_metrics['prob_loss_10pct']:.2%}")

    return results


if __name__ == "__main__":
    main()
