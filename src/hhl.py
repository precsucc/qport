"""HHL solver for the (normal-equations) portfolio KKT system.

The HHL algorithm solves  A x = b  where A is Hermitian / SPD.
For portfolio optimization we use the normal-equations reformulation
A = K^T K (SPD) so that phase estimation works without aliasing issues.

Register layout (Qiskit little-endian, qubit 0 = LSB):
    [0 .. n_s-1]          state register   (n_s qubits, dimension 2^n_s)
    [n_s .. n_s+n_c-1]    clock register   (n_c qubits)
    [n_s+n_c]             ancilla qubit

Global index for basis state |s⟩|j⟩|a⟩ is:
    index = a * 2^(n_s+n_c) + j * 2^n_s + s
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Statevector

from . import config
from .kkt import build_normal_equations, enlarge_to_power_of_two, extract_portfolio_weights


# --------------------------------------------------------------------------- #
# Low-level circuit primitives
# --------------------------------------------------------------------------- #
def _qpe_circuit(
    qc: QuantumCircuit,
    A: np.ndarray,
    state_qubits: list[int],
    clock_qubits: list[int],
    t: float,
) -> None:
    """Append Quantum Phase Estimation for U = exp(i A t) onto *qc*.

    Forward QPE only (caller is responsible for the inverse if needed).
    """
    U = expm(1j * A * t)
    n_c = len(clock_qubits)
    # Hadamard on clock register
    for q in clock_qubits:
        qc.h(q)
    # Controlled-U^{2^k}
    for k in range(n_c):
        U_power = np.linalg.matrix_power(U, 2 ** k)
        gate = UnitaryGate(U_power, label=f"U^{2**k}")
        cgate = gate.control(1, annotated=False)
        # Control is clock_qubits[k], targets are state_qubits
        qc.append(
            cgate,
            [clock_qubits[k]] + state_qubits,
        )


def _inverse_qpe_circuit(
    qc: QuantumCircuit,
    A: np.ndarray,
    state_qubits: list[int],
    clock_qubits: list[int],
    t: float,
) -> None:
    """Append the inverse of the full QPE.

    The forward QPE sequence is: H → controlled-U^{2^k} → inverse-QFT.
    The uncomputation reverses this: forward-QFT → inverse controlled-U^{2^k}
    (in reverse k order) → H.
    """
    from qiskit.circuit.library import QFTGate

    U = expm(1j * A * t)
    n_c = len(clock_qubits)
    # 1. Forward QFT (undoes the inverse-QFT applied last in forward QPE)
    qft = QFTGate(n_c)
    qc.append(qft, clock_qubits)
    # 2. Inverse controlled-U^{2^k} in reverse order
    for k in range(n_c - 1, -1, -1):
        U_power = np.linalg.matrix_power(U, 2 ** k)
        gate = UnitaryGate(U_power, label=f"U^{2**k}")
        cgate_inv = gate.inverse().control(1, annotated=False)
        qc.append(
            cgate_inv,
            [clock_qubits[k]] + state_qubits,
        )
    # 3. Hadamards (undo the initial H layer)
    for q in clock_qubits:
        qc.h(q)


def _qpe_inverse_qft(
    qc: QuantumCircuit,
    clock_qubits: list[int],
) -> None:
    """Append the inverse QFT on the clock register (the QPE readout step).

    In standard QPE, after the Hadamard + controlled-U^{2^k} sequence, the
    clock register is in the Fourier basis.  The *inverse* QFT converts it
    to the computational basis so that the eigenvalue is encoded as a binary
    integer in the clock register.
    """
    from qiskit.circuit.library import QFTGate

    iqft = QFTGate(len(clock_qubits)).inverse()
    qc.append(iqft, clock_qubits)


def _ancilla_rotation(
    qc: QuantumCircuit,
    clock_qubits: list[int],
    ancilla: int,
    eigenvalues: np.ndarray,
    C: float,
) -> None:
    """Multi-controlled Ry rotations encoding 1/λ on the ancilla.

    For each clock basis state |j⟩ with estimated eigenvalue λ_j > 0,
    rotate the ancilla by θ_j = 2·arccos(C / λ_j) so that the |0⟩
    amplitude becomes C/λ_j (post-select on |0⟩).

    States with λ_j == 0 (or C/λ_j > 1) are skipped.
    """
    n_c = len(clock_qubits)
    for j, lam in enumerate(eigenvalues):
        if lam <= 1e-12:
            continue
        ratio = C / lam
        if ratio >= 1.0:
            # θ = 0 → no rotation needed (|0⟩ amplitude already 1)
            continue
        if ratio <= -1.0:
            # Should not happen for SPD, but guard anyway
            continue
        theta = 2.0 * np.arccos(ratio)
        # Build the bit-pattern for clock = |j⟩ (little-endian)
        bits = [(j >> bit) & 1 for bit in range(n_c)]
        # Flip qubits where bit == 0
        for bit, val in enumerate(bits):
            if val == 0:
                qc.x(clock_qubits[bit])
        # Multi-controlled Ry
        from qiskit.circuit.library import RYGate

        cry = RYGate(theta).control(n_c, annotated=False)
        qc.append(cry, clock_qubits + [ancilla])
        # Unflip
        for bit, val in enumerate(bits):
            if val == 0:
                qc.x(clock_qubits[bit])


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def build_hhl_circuit(
    A_enlarged: np.ndarray,
    c_enlarged: np.ndarray,
    n_state: int,
    n_clock: int,
    scale: float,
) -> tuple[QuantumCircuit, dict]:
    """Build the full HHL circuit for A z = c.

    Parameters
    ----------
    A_enlarged : (N, N) SPD matrix, N = 2^n_state
    c_enlarged : (N,) right-hand side
    n_state : number of state-register qubits
    n_clock : number of clock-register qubits
    scale : eigenvalue scaling constant C

    Returns
    -------
    qc : QuantumCircuit
    info : dict with keys ``t``, ``eigenvalues``, ``C``
    """
    A = np.asarray(A_enlarged, dtype=complex)
    c = np.asarray(c_enlarged, dtype=float).ravel()
    N = A.shape[0]

    # --- Eigenvalue analysis for parameter selection ----------------------- #
    eigvals = np.linalg.eigvalsh(A)
    eigvals = np.sort(np.real(eigvals))
    lam_max = eigvals[-1]
    lam_min_nonzero = eigvals[eigvals > 1e-9]
    if len(lam_min_nonzero) == 0:
        lam_min_eff = scale
    else:
        lam_min_eff = lam_min_nonzero[0]

    # Choose C: must be ≤ smallest resolvable eigenvalue
    C = min(scale, lam_min_eff)

    # Choose t to use the full phase range without wrap-around.
    # The phase for eigenvalue λ is φ = λ t / (2π).  We need φ_max < 1
    # (no wrap), so t < 2π / λ_max.  Using t = 2π(1 − 1/N) / λ_max maps
    # λ_max to the last slot (N−1), maximising eigenvalue resolution.
    n_slots = 2 ** n_clock
    if lam_max > 1e-12:
        t = 2.0 * np.pi * (1.0 - 1.0 / n_slots) / lam_max
    else:
        t = 1.0

    # Map clock register basis state |j⟩ to eigenvalue:
    #   λ_j ≈ 2π · j / (2^n_clock · t)
    n_slots = 2 ** n_clock
    clock_eigenvalues = np.array(
        [2.0 * np.pi * j / (n_slots * t) for j in range(n_slots)],
        dtype=float,
    )

    # --- Circuit construction ---------------------------------------------- #
    n_qubits = n_state + n_clock + 1
    state_qubits = list(range(n_state))
    clock_qubits = list(range(n_state, n_state + n_clock))
    ancilla = n_state + n_clock

    qc = QuantumCircuit(n_qubits, name="HHL")

    # 1. Initialise state register with normalised c
    c_norm = c / (np.linalg.norm(c) + 1e-15)
    # Qiskit initialize expects a statevector of length 2^n_state
    if len(c_norm) != 2 ** n_state:
        c_init = np.zeros(2 ** n_state, dtype=complex)
        c_init[: len(c_norm)] = c_norm
        c_norm = c_init
    qc.initialize(c_norm, state_qubits)

    # 2. QPE (Hadamard + controlled-U + inverse QFT)
    _qpe_circuit(qc, A, state_qubits, clock_qubits, t)
    _qpe_inverse_qft(qc, clock_qubits)

    # 3. Ancilla rotation
    _ancilla_rotation(qc, clock_qubits, ancilla, clock_eigenvalues, C)

    # 4. Uncompute QPE
    _inverse_qpe_circuit(qc, A, state_qubits, clock_qubits, t)

    info = {
        "t": t,
        "C": C,
        "eigenvalues": eigvals,
        "clock_eigenvalues": clock_eigenvalues,
        "lam_max": lam_max,
        "lam_min_eff": lam_min_eff,
    }
    return qc, info


def solve_hhl(
    mu: np.ndarray,
    cov: np.ndarray,
    mu_target: float,
    n_state: int | None = None,
    n_clock: int | None = None,
    scale: float | None = None,
) -> np.ndarray:
    """Solve mean-variance optimization via HHL and return portfolio weights.

    The method builds the normal-equations system, enlarges to a power-of-two
    dimension, runs the HHL circuit in statevector simulation, post-selects on
    ancilla = |0⟩ and clock = |0⟩, and extracts the solution amplitudes.
    """
    n_state = n_state if n_state is not None else config.HHL_N_STATE
    n_clock = n_clock if n_clock is not None else config.HHL_N_CLOCK
    scale = scale if scale is not None else config.HHL_SCALE

    mu = np.asarray(mu, dtype=float).ravel()
    cov = np.asarray(cov, dtype=float)
    n_assets = len(mu)

    # Build normal equations and enlarge
    A, c = build_normal_equations(mu, cov, mu_target)
    A_pad, c_pad = enlarge_to_power_of_two(A, c, n_state)

    qc, info = build_hhl_circuit(A_pad, c_pad, n_state, n_clock, scale)

    # Statevector simulation
    sv = Statevector.from_instruction(qc)
    full_state = np.array(sv.data, dtype=complex)

    # Extract solution: post-select on ancilla=0 and clock=0
    # Global index = a * 2^(n_s+n_c) + j * 2^n_s + s
    # For a=0, j=0 → indices [0, 2^n_s)
    n_s = n_state
    n_c = n_clock
    dim_state = 2 ** n_s
    dim_clock_ancilla = 2 ** (n_s + n_c)

    # Sum all amplitudes where ancilla=0 and clock=0
    solution_amps = np.zeros(dim_state, dtype=complex)
    for s in range(dim_state):
        # ancilla=0, clock=0: index = s
        solution_amps[s] = full_state[s]

    # The solution x ∝ A^{-1} c.  The amplitudes hold (up to normalization)
    # C/λ_j weighted components.  We rescale so that the extracted weights
    # match the classical solution's scale.
    x = np.real(solution_amps)

    # Remove the padding (only first n_assets+2 components are meaningful
    # in the KKT normal-equations system, z = (γ₁, γ₂, w))
    z = x[: n_assets + 2]

    # Normalize z so that the weight block has a consistent scale.
    # We rescale by matching the norm of c to undo the implicit C factor.
    norm_c = np.linalg.norm(c)
    norm_x = np.linalg.norm(x) + 1e-15
    z = z * (norm_c / norm_x)

    return extract_portfolio_weights(z, n_assets)
