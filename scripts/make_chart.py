"""Chart: where each design's estimates land compared with the true effect.

Usage:  python scripts/make_chart.py   (after run_monte_carlo.py)
Writes results/design_comparison.png.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HIGHLIGHT = "#257de0"
MUTED = "#9c9c9c"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
RECOMMENDED = "City switchback + burn-in"


def main() -> None:
    runs = pd.read_csv(ROOT / "results" / "monte_carlo_runs.csv")
    summary = pd.read_csv(ROOT / "results" / "design_summary.csv", index_col=0)
    truth = float(summary["truth"].iloc[0])
    designs = list(summary.index)[::-1]   # first design at the top
    n_reps = runs["rep"].nunique()

    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
    for y, name in enumerate(designs):
        est = runs.loc[runs["design"] == name, "lift_pct"]
        lo, hi = np.percentile(est, [2.5, 97.5])
        color = HIGHLIGHT if name == RECOMMENDED else MUTED
        ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(est.mean(), y, s=70, color=color, edgecolor="white", linewidth=2, zorder=3)
        cov = summary.loc[name, "coverage"]
        ax.text(hi + 0.4, y, f"avg {est.mean():.1f}%  ·  95% CI hits truth {cov:.0%}",
                va="center", fontsize=8.5, color=TEXT_2)

    ax.axvline(truth, color=TEXT, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(truth, len(designs) - 0.35, f"true effect {truth:.1f}%", ha="center",
            fontsize=8.5, color=TEXT,
            bbox=dict(facecolor="white", edgecolor="none", pad=2))

    ax.set_yticks(range(len(designs)), designs, fontsize=9, color=TEXT)
    ax.set_xlabel("Estimated lift in on-time deliveries (%)", fontsize=9, color=TEXT_2)
    ax.set_xlim(-1, 22)
    ax.set_ylim(-0.6, len(designs) - 0.1)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, colors=TEXT_2, labelsize=8.5)
    ax.set_title("Same courier boost, five experiment designs: only one is unbiased",
                 loc="left", fontsize=11, color=TEXT, pad=14)
    fig.text(0.01, 0.01,
             f"Simulated data: {n_reps} two-week experiments per design. Dot = average estimate; "
             "line = middle 95% of estimates.",
             fontsize=7.5, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(ROOT / "results" / "design_comparison.png", facecolor="white")
    print("Saved results/design_comparison.png")


if __name__ == "__main__":
    main()
