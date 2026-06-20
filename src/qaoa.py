"""QAOA solver for discretized portfolio optimization via QUBO.

Uses the same QUBO formulation as VQE but with the standard QAOA ansatz
of alternating cost (diagonal phase) and mixer (RX) unitaries.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from . import config
from .vqe import build_qubo, _discretize_weights


def qaoa_cost_unitary(
    qc: QuantumCircuit,
    gamma: float,
    Q: np.ndarray,
    c: np.ndarray,
) -> None:
    """Apply the cost unitary  U_C = exp(−i γ H_C)  where H_C = x^T Q x + c^T x.

    Since H_C is diagonal in the computational basis (it is a function of
    Z-operators only), we implement it as a sequence of phase rotations.

    For a single variable:  c_i x_i  →  c_i (1−Z_i)/2  →  RZ(γ c_i) (up to global phase)
    For a pair:  Q_{ij} x_i x_j  →  Q_{ij} (1−Z_i)(1−Z_j)/4  →  RZZ(γ Q_{ij}/2)
    """
    n_qubits = Q.shape[0]

    # Linear terms: c_i x_i = c_i (1 − Z_i)/2  →  phase contribution from c_i/2
    for i in range(n_qubits):
        angle = gamma * (c[i] / 2.0)
        if abs(angle) > 1e-12:
            qc.rz(angle, i)

    # Quadratic terms: Q_{ij} x_i x_j = Q_{ij} (1−Z_i)(1−Z_j)/4
    # The cross part gives −Q_{ij} Z_i Z_j / 4  →  RZZ(γ Q_{ij}/2)
    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            if abs(Q[i, j]) > 1e-12:
                angle = gamma * (Q[i, j] / 2.0)
                qc.rzz(angle, i, j)

    # Diagonal terms Q_{ii} x_i = Q_{ii}(1−Z_i)/2 → RZ(γ Q_{ii}/2)
    for i in range(n_qubits):
        if abs(Q[i, i]) > 1e-12:
            angle = gamma * (Q[i, i] / 2.0)
            qc.rz(angle, i)


def qaoa_mixer_unitary(qc: QuantumCircuit, beta: float) -> None:
    """Apply the mixer unitary  U_M = ∏_i RX(2β)."""
    for q in range(qc.num_qubits):
        qc.rx(2.0 * beta, q)


def qaoa_energy(
    params: np.ndarray,
    n_qubits: int,
    Q: np.ndarray,
    c: np.ndarray,
    p: int,
) -> float:
    """Compute the expected QUBO energy for a given parameter vector."""
    qc = QuantumCircuit(n_qubits)
    # Initial state: uniform superposition
    for q in range(n_qubits):
        qc.h(q)
    gammas = params[:p]
    betas = params[p:]
    for layer in range(p):
        qaoa_cost_unitary(qc, gammas[layer], Q, c)
        qaoa_mixer_unitary(qc, betas[layer])

    sv = Statevector.from_instruction(qc)
    probs = np.real(sv.probabilities())
    dim = 2 ** n_qubits
    bits = (
        (np.arange(dim)[:, None] >> np.arange(n_qubits)[None, :]) & 1
    ).astype(float)
    xQx = np.einsum("ij,jk,ik->i", bits, Q, bits)
    cx = bits @ c
    return float(np.dot(probs, xQx + cx))


def solve_qaoa(
    mu: np.ndarray,
    cov: np.ndarray,
    mu_target: float,
    n_bits: int | None = None,
    penalty: float | None = None,
    p: int | None = None,
    maxiter: int = 500,
) -> tuple[np.ndarray, list[float]]:
    """Run QAOA and return (weights, convergence_history)."""
    n_bits = n_bits if n_bits is not None else config.QUBO_N_BITS
    penalty = penalty if penalty is not None else config.QUBO_PENALTY
    p = p if p is not None else config.QAOA_P

    mu = np.asarray(mu, dtype=float).ravel()
    cov = np.asarray(cov, dtype=float)
    n_assets = len(mu)
    n_qubits = n_assets * n_bits

    Q, c = build_qubo(mu, cov, mu_target, n_bits, penalty)

    x0 = np.concatenate([
        np.random.uniform(0, 2 * np.pi, p),
        np.random.uniform(0, np.pi, p),
    ])

    history: list[float] = []

    def callback(xk):
        history.append(qaoa_energy(xk, n_qubits, Q, c, p))

    result = minimize(
        qaoa_energy,
        x0,
        args=(n_qubits, Q, c, p),
        method="COBYLA",
        options={"maxiter": maxiter, "disp": False},
        callback=callback,
    )

    # Build final circuit and sample best state
    qc = QuantumCircuit(n_qubits)
    for q in range(n_qubits):
        qc.h(q)
    gammas = result.x[:p]
    betas = result.x[p:]
    for layer in range(p):
        qaoa_cost_unitary(qc, gammas[layer], Q, c)
        qaoa_mixer_unitary(qc, betas[layer])

    sv = Statevector.from_instruction(qc)
    probs = np.real(sv.probabilities())
    best_idx = int(np.argmax(probs))

    x_bin = np.array(
        [(best_idx >> q) & 1 for q in range(n_qubits)], dtype=float
    )
    w = _discretize_weights(x_bin, n_assets, n_bits)
    s = w.sum()
    if s > 0:
        w = w / s
    else:
        w = np.ones(n_assets) / n_assets

    return w, history
