"""VQE solver for discretized portfolio optimization via QUBO.

Weights are discretized as  w_i = Σ_j 2^{-(j+1)} x_{ij}  with x_{ij} ∈ {0,1}.
The continuous mean-variance objective plus constraint penalties is expanded
into a QUBO form  x^T Q x + c^T x  and minimized with a variational ansatz.

Qubit ordering: qubit index  q = i * n_bits + j  corresponds to asset i,
bit j.  Qiskit little-endian convention is used throughout.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import Statevector

from . import config


# --------------------------------------------------------------------------- #
# QUBO construction
# --------------------------------------------------------------------------- #
def _discretize_weights(x: np.ndarray, n_assets: int, n_bits: int) -> np.ndarray:
    """Map binary vector x → continuous weight vector w."""
    x = np.asarray(x, dtype=float).ravel()
    w = np.zeros(n_assets)
    for i in range(n_assets):
        for j in range(n_bits):
            w[i] += 2.0 ** (-(j + 1)) * x[i * n_bits + j]
    return w


def build_qubo(
    mu: np.ndarray,
    cov: np.ndarray,
    mu_target: float,
    n_bits: int | None = None,
    penalty: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the QUBO matrices (Q, c) for the discretized portfolio problem.

    Objective:
        H = w^T Σ w
          + penalty · (w^T μ − μ₀)²
          + penalty · (w^T 1 − 1)²

    where w = D x  (D is the linear discretization map).

    Expanding  H = x^T Q x + c^T x  (constant term dropped).
    """
    n_bits = n_bits if n_bits is not None else config.QUBO_N_BITS
    penalty = penalty if penalty is not None else config.QUBO_PENALTY

    mu = np.asarray(mu, dtype=float).ravel()
    cov = np.asarray(cov, dtype=float)
    n_assets = len(mu)
    n_qubits = n_assets * n_bits

    # Discretization matrix D: w = D x   (n_assets × n_qubits)
    D = np.zeros((n_assets, n_qubits))
    for i in range(n_assets):
        for j in range(n_bits):
            D[i, i * n_bits + j] = 2.0 ** (-(j + 1))

    # w^T Σ w = x^T (D^T Σ D) x
    Sigma_D = D.T @ cov @ D

    # Constraint 1: (w^T μ − μ₀)² = (μ^T D x − μ₀)²
    a = D.T @ mu  # (n_qubits,)
    # Constraint 2: (w^T 1 − 1)² = (1^T D x − 1)²
    b = D.T @ np.ones(n_assets)  # (n_qubits,)

    # Expand (a^T x − μ₀)² = x^T (a a^T) x − 2 μ₀ a^T x + μ₀²
    # Expand (b^T x − 1)²  = x^T (b b^T) x − 2 b^T x + 1
    Q = Sigma_D + penalty * (np.outer(a, a) + np.outer(b, b))
    c_lin = -2.0 * penalty * (mu_target * a + b)

    return Q, c_lin


# --------------------------------------------------------------------------- #
# Ansatz & energy
# --------------------------------------------------------------------------- #
def vqe_ansatz(n_qubits: int, params: np.ndarray, n_layers: int = 3) -> QuantumCircuit:
    """Hardware-efficient Ry–Rz + CNOT ansatz."""
    qc = QuantumCircuit(n_qubits)
    idx = 0
    for layer in range(n_layers):
        for q in range(n_qubits):
            qc.ry(params[idx], q)
            idx += 1
        for q in range(n_qubits):
            qc.rz(params[idx], q)
            idx += 1
        for q in range(n_qubits - 1):
            qc.cx(q, q + 1)
        if n_qubits > 1:
            qc.cx(n_qubits - 1, 0)  # ring entanglement
    return qc


def vqe_energy(
    params: np.ndarray,
    n_qubits: int,
    Q: np.ndarray,
    c: np.ndarray,
    n_layers: int = 3,
) -> float:
    """Compute ⟨x^T Q x + c^T x⟩ for the ansatz state via statevector."""
    qc = vqe_ansatz(n_qubits, params, n_layers)
    sv = Statevector.from_instruction(qc)
    probs = np.real(sv.probabilities())

    # Precompute x vectors for all basis states
    dim = 2 ** n_qubits
    # Build the matrix of all basis states (dim × n_qubits) in batch
    bits = ((np.arange(dim)[:, None] >> np.arange(n_qubits)[None, :]) & 1).astype(float)

    # x^T Q x for each basis state:  diag(bits @ Q @ bits.T)
    xQx = np.einsum("ij,jk,ik->i", bits, Q, bits)
    # c^T x for each basis state
    cx = bits @ c

    energy = np.dot(probs, xQx + cx)
    return float(energy)


# --------------------------------------------------------------------------- #
# Solver
# --------------------------------------------------------------------------- #
def solve_vqe(
    mu: np.ndarray,
    cov: np.ndarray,
    mu_target: float,
    n_bits: int | None = None,
    penalty: float | None = None,
    n_layers: int | None = None,
    maxiter: int = 500,
) -> tuple[np.ndarray, list[float]]:
    """Run VQE and return (weights, convergence_history).

    Weights are extracted from the most-probable basis state of the final
    ansatz.
    """
    n_bits = n_bits if n_bits is not None else config.QUBO_N_BITS
    penalty = penalty if penalty is not None else config.QUBO_PENALTY
    n_layers = n_layers if n_layers is not None else config.VQE_LAYERS

    mu = np.asarray(mu, dtype=float).ravel()
    cov = np.asarray(cov, dtype=float)
    n_assets = len(mu)
    n_qubits = n_assets * n_bits

    Q, c = build_qubo(mu, cov, mu_target, n_bits, penalty)

    n_params = n_layers * 2 * n_qubits
    x0 = np.random.uniform(0, 2 * np.pi, n_params)

    history: list[float] = []

    def callback(xk):
        history.append(vqe_energy(xk, n_qubits, Q, c, n_layers))

    result = minimize(
        vqe_energy,
        x0,
        args=(n_qubits, Q, c, n_layers),
        method="COBYLA",
        options={"maxiter": maxiter, "disp": False},
        callback=callback,
    )

    # Extract best solution from the final ansatz
    qc = vqe_ansatz(n_qubits, result.x, n_layers)
    sv = Statevector.from_instruction(qc)
    probs = np.real(sv.probabilities())
    best_idx = int(np.argmax(probs))

    # Decode best_idx into binary vector
    x_bin = np.array(
        [(best_idx >> q) & 1 for q in range(n_qubits)], dtype=float
    )
    w = _discretize_weights(x_bin, n_assets, n_bits)
    # Normalize weights to sum to 1 (handles budget-constraint slack)
    s = w.sum()
    if s > 0:
        w = w / s
    else:
        w = np.ones(n_assets) / n_assets

    return w, history
