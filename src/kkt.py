"""KKT system construction and normal-equations reformulation for HHL."""

from __future__ import annotations

import numpy as np


def build_kkt_matrix(
    mu: np.ndarray,
    cov: np.ndarray,
    mu_target: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the KKT linear system K z = b for mean-variance optimization.

    The system is::

        K = [ 0    0    μ^T ]        b = [ μ₀ ]
            [ 0    0    1^T ]            [ 1  ]
            [ μ    1    Σ   ]            [ 0  ]

    where z = (γ₁, γ₂, w)^T.

    Parameters
    ----------
    mu : (n,) expected returns
    cov : (n, n) covariance matrix
    mu_target : target portfolio return

    Returns
    -------
    K : (n+2, n+2) KKT matrix
    b : (n+2,) right-hand side
    """
    mu = np.asarray(mu, dtype=float).ravel()
    cov = np.asarray(cov, dtype=float)
    n = len(mu)

    N = n + 2
    K = np.zeros((N, N))
    # Top-left 2x2 block is zero
    # Top-right: [μ^T; 1^T]
    K[0, 2:] = mu
    K[1, 2:] = 1.0
    # Bottom-left: [μ, 1]
    K[2:, 0] = mu
    K[2:, 1] = 1.0
    # Bottom-right: Σ
    K[2:, 2:] = cov

    b = np.zeros(N)
    b[0] = mu_target
    b[1] = 1.0

    return K, b


def build_normal_equations(
    mu: np.ndarray,
    cov: np.ndarray,
    mu_target: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the normal-equations system A z = c where A = K^T K, c = K^T b.

    A is symmetric positive semi-definite (SPD when K has full column rank),
    making it suitable for HHL.
    """
    K, b = build_kkt_matrix(mu, cov, mu_target)
    A = K.T @ K
    c = K.T @ b
    # Regularise tiny negative eigenvalues from floating-point error
    A = (A + A.T) / 2.0
    return A, c


def enlarge_to_power_of_two(
    A: np.ndarray,
    b: np.ndarray,
    n_qubits: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pad A and b with zeros to size 2^n_qubits.

    Parameters
    ----------
    A : (m, m) matrix
    b : (m,) vector
    n_qubits : target dimension is 2^n_qubits

    Returns
    -------
    A_pad : (N, N) where N = 2^n_qubits
    b_pad : (N,)
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).ravel()
    m = A.shape[0]
    N = 2 ** n_qubits
    if N < m:
        raise ValueError(
            f"2^{n_qubits}={N} is smaller than matrix dimension {m}"
        )
    A_pad = np.zeros((N, N))
    A_pad[:m, :m] = A
    b_pad = np.zeros(N)
    b_pad[:m] = b
    return A_pad, b_pad


def extract_portfolio_weights(z_full: np.ndarray, n_assets: int) -> np.ndarray:
    """Extract portfolio weights from the full KKT solution vector.

    z = (γ₁, γ₂, w)^T  →  weights are z[2 : 2+n_assets].

    Weights are clipped to be non-negative and normalized to sum to 1.
    """
    z_full = np.asarray(z_full, dtype=float).ravel()
    w = z_full[2 : 2 + n_assets]
    w = np.clip(w, 0.0, None)
    s = w.sum()
    if s > 0:
        w = w / s
    else:
        w = np.ones(n_assets) / n_assets
    return w
