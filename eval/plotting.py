"""Generate publication-quality dark-mode Elo and training metric charts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_training_metrics(
    history: List[Dict[str, Any]],
    output_path: str | Path,
) -> None:
    """Render a 2-panel dark-theme chart of Elo progression and benchmark win rates."""
    if not history:
        return

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    gens = [row["generation"] for row in history]
    elos = [row["elo"] for row in history]
    promoted_gens = [row["generation"] for row in history if row.get("promoted")]
    promoted_elos = [row["elo"] for row in history if row.get("promoted")]
    vs_random = [row["vs_random_score"] * 100.0 for row in history]
    vs_greedy = [row["vs_greedy_score"] * 100.0 for row in history]

    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    fig.patch.set_facecolor("#0f172a")

    for ax in (ax1, ax2):
        ax.set_facecolor("#1e293b")
        ax.grid(True, linestyle="--", alpha=0.25, color="#94a3b8")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel 1: Elo Progression
    ax1.plot(gens, elos, color="#38bdf8", linewidth=2.4, marker="o", markersize=5, label="Champion Elo")
    if promoted_gens:
        ax1.scatter(
            promoted_gens,
            promoted_elos,
            color="#34d399",
            s=75,
            zorder=5,
            edgecolors="#0f172a",
            linewidths=1.2,
            label="Promoted Checkpoint",
        )
    ax1.axhline(1000, color="#64748b", linestyle=":", linewidth=1.2, label="Gen 0 Baseline (1000)")
    ax1.set_title("AlphaZero-Lite Elo Progression", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Elo Rating")
    ax1.legend(frameon=False, fontsize=9)

    # Panel 2: External Benchmark Score Rates
    ax2.plot(
        gens, vs_random, color="#34d399", linewidth=2.2, marker="s", markersize=5, label="vs. Random Bot"
    )
    ax2.plot(
        gens, vs_greedy, color="#f59e0b", linewidth=2.2, marker="^", markersize=5, label="vs. Positional Greedy"
    )
    ax2.axhline(50, color="#64748b", linestyle=":", linewidth=1.2)
    ax2.set_ylim(-5, 105)
    ax2.set_title("Benchmark Score Rate (%)", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Score Rate (%)")
    ax2.legend(frameon=False, fontsize=9)

    plt.tight_layout()
    fig.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)