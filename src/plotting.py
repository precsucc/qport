"""All matplotlib plotting functions for the hhl-finance project."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import OUTPUT_DIR


def _ensure_output_dir():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_efficient_frontier(
    frontier: list[dict],
    hhl_points: list[dict] | None = None,
    filename: str = "efficient_frontier.png",
) -> None:
    """Plot efficient frontier: σ vs return, classical + HHL."""
    _ensure_output_dir()
    fig, ax = plt.subplots(figsize=(8, 6))

    sigmas = [p["sigma"] for p in frontier]
    rets = [p["return"] for p in frontier]
    ax.plot(sigmas, rets, "b-o", label="Classical", markersize=4)

    if hhl_points:
        h_sigmas = [p["sigma"] for p in hhl_points]
        h_rets = [p["return"] for p in hhl_points]
        ax.plot(h_sigmas, h_rets, "r-s", label="HHL", markersize=5)

    ax.set_xlabel("Volatility (σ)")
    ax.set_ylabel("Expected Return")
    ax.set_title("Efficient Frontier: Classical vs HHL")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close(fig)


def plot_sharpe_vs_target(
    frontier: list[dict],
    filename: str = "sharpe_vs_target.png",
) -> None:
    """Plot Sharpe ratio vs target return."""
    _ensure_output_dir()
    fig, ax = plt.subplots(figsize=(8, 6))
    targets = [p["mu_target"] for p in frontier]
    sharpes = [p["sharpe"] for p in frontier]
    ax.plot(targets, sharpes, "g-o", markersize=4)
    ax.set_xlabel("Target Return (μ₀)")
    ax.set_ylabel("Sharpe Ratio")
    ax.set_title("Sharpe Ratio vs Target Return")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close(fig)


def plot_convergence(
    history: list[float],
    title: str,
    filename: str,
) -> None:
    """Plot a convergence curve (cost vs iteration)."""
    _ensure_output_dir()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(len(history)), history, "m-")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Cost (Energy)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close(fig)


def plot_backtest_returns(
    results: dict[str, list],
    filename: str = "backtest_returns.png",
) -> None:
    """Bar chart of out-of-sample return by window for each method."""
    _ensure_output_dir()
    fig, ax = plt.subplots(figsize=(10, 6))
    names = list(results.keys())
    n_windows = max(len(w) for w in results.values()) if results else 0
    x = np.arange(n_windows)
    width = 0.8 / max(len(names), 1)
    for i, name in enumerate(names):
        vals = [w.total_return for w in results[name]]
        ax.bar(x + i * width, vals, width, label=name)
    ax.set_xlabel("Window Index")
    ax.set_ylabel("Total Return")
    ax.set_title("Out-of-Sample Return by Window")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close(fig)


def plot_backtest_sharpes(
    results: dict[str, list],
    filename: str = "backtest_sharpes.png",
) -> None:
    """Bar chart of out-of-sample Sharpe by window."""
    _ensure_output_dir()
    fig, ax = plt.subplots(figsize=(10, 6))
    names = list(results.keys())
    n_windows = max(len(w) for w in results.values()) if results else 0
    x = np.arange(n_windows)
    width = 0.8 / max(len(names), 1)
    for i, name in enumerate(names):
        vals = [w.sharpe for w in results[name]]
        ax.bar(x + i * width, vals, width, label=name)
    ax.set_xlabel("Window Index")
    ax.set_ylabel("Sharpe Ratio")
    ax.set_title("Out-of-Sample Sharpe Ratio by Window")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close(fig)


def plot_backtest_drawdowns(
    results: dict[str, list],
    filename: str = "backtest_drawdowns.png",
) -> None:
    """Bar chart of out-of-sample max drawdown by window."""
    _ensure_output_dir()
    fig, ax = plt.subplots(figsize=(10, 6))
    names = list(results.keys())
    n_windows = max(len(w) for w in results.values()) if results else 0
    x = np.arange(n_windows)
    width = 0.8 / max(len(names), 1)
    for i, name in enumerate(names):
        vals = [w.max_drawdown for w in results[name]]
        ax.bar(x + i * width, vals, width, label=name)
    ax.set_xlabel("Window Index")
    ax.set_ylabel("Max Drawdown")
    ax.set_title("Out-of-Sample Max Drawdown by Window")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close(fig)


def plot_backtest_equity(
    results: dict[str, list],
    filename: str = "backtest_equity_curves.png",
) -> None:
    """Stitched equity curves for all methods."""
    _ensure_output_dir()
    fig, ax = plt.subplots(figsize=(12, 6))
    for name, windows in results.items():
        if not windows:
            continue
        full_curve = np.concatenate([w.equity_curve for w in windows])
        ax.plot(range(len(full_curve)), full_curve, label=name)
    ax.set_xlabel("Trading Days (stitched)")
    ax.set_ylabel("Equity")
    ax.set_title("Walk-Forward Stitched Equity Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close(fig)


def plot_backtest_summary(
    results: dict[str, list],
    filename: str = "backtest_summary.png",
) -> None:
    """Grouped bar chart of average performance metrics."""
    _ensure_output_dir()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    names = list(results.keys())

    metrics = {
        "Avg Return": lambda ws: np.mean([w.total_return for w in ws]),
        "Avg Sharpe": lambda ws: np.mean([w.sharpe for w in ws]),
        "Avg Max Drawdown": lambda ws: np.mean([w.max_drawdown for w in ws]),
    }

    for ax, (label, fn) in zip(axes, metrics.items()):
        vals = [fn(results[n]) for n in names]
        colors = plt.cm.Set2(np.linspace(0, 1, len(names)))
        ax.bar(names, vals, color=colors)
        ax.set_title(label)
        ax.grid(True, alpha=0.3, axis="y")
        ax.tick_params(axis="x", rotation=30)

    fig.suptitle("Walk-Forward Backtest: Average Performance", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close(fig)
