"""Classical baseline solver for mean-variance portfolio optimization."""

from __future__ import annotations

import numpy as np

from .kkt import build_kkt_matrix, extract_portfolio_weights


def solve_classical(
    mu: np.ndarray,
    cov: np.ndarray,
    mu_target: float,
) -> np.ndarray:
    """Solve the KKT system classically and return portfolio weights.

    Solves K z = b via ``np.linalg.solve``, then extracts / normalizes weights.
    """
    mu = np.asarray(mu, dtype=float).ravel()
    cov = np.asarray(cov, dtype=float)
    K, b = build_kkt_matrix(mu, cov, mu_target)
    z = np.linalg.solve(K, b)
    return extract_portfolio_weights(z, len(mu))


def compute_efficient_frontier_classical(
    mu: np.ndarray,
    cov: np.ndarray,
    mu_targets: np.ndarray,
    risk_free_rate: float = 0.02,
) -> list[dict]:
    """Scan over target returns and compute the efficient frontier.

    Returns a list of dicts with keys:
    ``mu_target, sigma, weights, sharpe, return``.
    """
    mu = np.asarray(mu, dtype=float).ravel()
    cov = np.asarray(cov, dtype=float)
    results: list[dict] = []
    for mt in mu_targets:
        w = solve_classical(mu, cov, mt)
        port_return = float(w @ mu)
        port_vol = float(np.sqrt(w @ cov @ w))
        sharpe = (
            (port_return - risk_free_rate) / port_vol if port_vol > 0 else 0.0
        )
        results.append(
            {
                "mu_target": float(mt),
                "return": port_return,
                "sigma": port_vol,
                "weights": w,
                "sharpe": sharpe,
            }
        )
    return results
