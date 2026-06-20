"""Configuration constants for the hhl-finance project."""

from pathlib import Path

# Project root is two levels up from this file (src/config.py)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Data
TICKERS: list[str] = ["GOOG", "AAPL", "META", "AMZN"]
RISK_FREE_RATE: float = 0.02
TRADING_DAYS: int = 252

# Paths
DATA_DIR: Path = PROJECT_ROOT
OUTPUT_DIR: Path = PROJECT_ROOT / "output"
CACHE_PATH: Path = DATA_DIR / "stock_data.csv"

# HHL parameters
HHL_REG_NBIT: int = 10      # phase-estimation precision qubits (clock register)
HHL_SCALE: float = 0.5      # eigenvalue scaling factor C
HHL_N_STATE: int = 3        # state register qubits (2^3 = 8 dimensions)
HHL_N_CLOCK: int = 10       # clock register qubits

# QUBO / VQE / QAOA parameters
QUBO_N_BITS: int = 2        # bits per asset in QUBO encoding
QUBO_PENALTY: float = 50.0  # constraint penalty in QUBO
VQE_LAYERS: int = 3
QAOA_P: int = 3
