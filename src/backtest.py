"""Walk-forward backtest engine for portfolio strategies."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from .config import RISK_FREE_RATE, TRADING_DAYS


SolverFunc = Callable[[np.ndarray, np.ndarray, float], np.ndarray]


@dataclass
class WindowResult:
    """Results for a single walk-forward window."""
    start: str
    end: str
    mu_target: float
    weights: np.ndarray
    returns: np.ndarray
    cumulative_returns: np.ndarray
    equity_curve: np.ndarray
    total_return: float
    volatility: float
    sharpe: float
    max_drawdown: float


def compute_portfolio_metrics(
    returns: np.ndarray,
    weights: np.ndarray,
    risk_free_rate: float = RISK_FREE_RATE,
    initial_equity: float = 1.0,
) -> dict:
    """Compute performance metrics for a portfolio over a return series.

    Parameters
    ----------
    returns : (T, n_assets) daily returns during the test period
    weights : (n_assets,) portfolio weights
    risk_free_rate : annualized risk-free rate
    initial_equity : starting equity for the equity curve

    Returns dict with keys:
    ``return, vol, sharpe, max_drawdown, equity_curve, cumulative_returns``
    """
    returns = np.asarray(returns, dtype=float)
    weights = np.asarray(weights, dtype=float).ravel()
    port_returns = returns @ weights

    cumulative = np.cumprod(1.0 + port_returns)
    equity_curve = initial_equity * cumulative
    total_return = float(cumulative[-1] - 1.0)

    ann_vol = float(np.std(port_returns, ddof=1) * np.sqrt(TRADING_DAYS))
    ann_return = float(np.mean(port_returns) * TRADING_DAYS)
    sharpe = (
        (ann_return - risk_free_rate) / ann_vol if ann_vol > 0 else 0.0
    )

    # Max drawdown
    running_max = np.maximum.accumulate(equity_curve)
    drawdowns = (equity_curve - running_max) / running_max
    max_drawdown = float(drawdowns.min())

    return {
        "return": total_return,
        "vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "equity_curve": equity_curve,
        "cumulative_returns": cumulative,
        "port_returns": port_returns,
    }


def _date_offsets(months: int) -> pd.DateOffset:
    return pd.DateOffset(months=months)


def run_walk_forward(
    df: pd.DataFrame,
    train_years: int,
    test_months: int,
    step_months: int,
    solvers: dict[str, SolverFunc],
    risk_free_rate: float = RISK_FREE_RATE,
) -> dict[str, list[WindowResult]]:
    """Run a walk-forward backtest across multiple solvers.

    Parameters
    ----------
    df : daily price DataFrame (index = dates, columns = tickers)
    train_years : training window length in years
    test_months : test window length in months
    step_months : step size between consecutive windows
    solvers : {name: function(mu, cov, mu_target) -> weights}
    """
    prices = df.dropna()
    dates = prices.index

    train_offset = _date_offsets(train_years * 12)
    test_offset = _date_offsets(test_months)
    step_offset = _date_offsets(step_months)

    results: dict[str, list[WindowResult]] = {name: [] for name in solvers}

    # Track the last equity value per solver for stitching
    last_equity: dict[str, float] = {name: 1.0 for name in solvers}

    start = dates[0]
    window_idx = 0

    while True:
        train_start = start
        train_end = train_start + train_offset
        test_start = train_end
        test_end = test_start + test_offset

        # Need at least some test data
        if test_start >= dates[-1]:
            break

        # Clamp test_end to available data
        test_end = min(test_end, dates[-1])

        train_mask = (dates >= train_start) & (dates < train_end)
        test_mask = (dates >= test_start) & (dates <= test_end)

        train_prices = prices.loc[train_mask]
        test_prices = prices.loc[test_mask]

        if len(train_prices) < 50 or len(test_prices) < 5:
            start += step_offset
            continue

        # Compute statistics from training data
        train_returns = train_prices.pct_change().dropna()
        mu = train_returns.mean().values * TRADING_DAYS
        cov = train_returns.cov().values * TRADING_DAYS
        mu_target = float(np.mean(mu))

        # Test-period returns
        test_returns = test_prices.pct_change().dropna().values

        for name, solver in solvers.items():
            try:
                w = solver(mu, cov, mu_target)
            except Exception:
                # Fallback to equal weights on solver failure
                w = np.ones(len(mu)) / len(mu)

            init_eq = last_equity[name]
            metrics = compute_portfolio_metrics(
                test_returns, w, risk_free_rate, initial_equity=init_eq
            )
            last_equity[name] = float(metrics["equity_curve"][-1])

            wr = WindowResult(
                start=str(test_start.date()),
                end=str(test_end.date()),
                mu_target=mu_target,
                weights=w,
                returns=metrics["port_returns"],
                cumulative_returns=metrics["cumulative_returns"],
                equity_curve=metrics["equity_curve"],
                total_return=metrics["return"],
                volatility=metrics["vol"],
                sharpe=metrics["sharpe"],
                max_drawdown=metrics["max_drawdown"],
            )
            results[name].append(wr)

        window_idx += 1
        start += step_offset

    return results


def print_summary(results: dict[str, list[WindowResult]]) -> None:
    """Print a summary table of walk-forward results."""
    print("\n" + "=" * 80)
    print("WALK-FORWARD BACKTEST SUMMARY")
    print("=" * 80)
    header = f"{'Method':<15} {'Avg Return':>12} {'Avg Vol':>10} {'Avg Sharpe':>12} {'Avg MaxDD':>12}"
    print(header)
    print("-" * 80)
    for name, windows in results.items():
        if not windows:
            continue
        avg_ret = np.mean([w.total_return for w in windows])
        avg_vol = np.mean([w.volatility for w in windows])
        avg_sharpe = np.mean([w.sharpe for w in windows])
        avg_dd = np.mean([w.max_drawdown for w in windows])
        print(
            f"{name:<15} {avg_ret:>12.4f} {avg_vol:>10.4f} "
            f"{avg_sharpe:>12.4f} {avg_dd:>12.4f}"
        )
    print("=" * 80)
