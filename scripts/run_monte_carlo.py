"""Repeat each experiment design many times and compare it with the ground truth.

Usage:  python scripts/run_monte_carlo.py --reps 300
Writes results/monte_carlo_runs.csv and results/design_summary.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from boostlab import DESIGNS, build_market, ground_truth  # noqa: E402


def main(reps: int, seed: int) -> pd.DataFrame:
    market = build_market()
    truth = ground_truth(market).on_time_lift_pct
    rng = np.random.default_rng(seed)

    rows = []
    for rep in range(reps):
        for name, design in DESIGNS.items():
            est = design(market, rng)
            lo, hi = est.ci
            rows.append({"rep": rep, "design": name, "lift_pct": est.lift_pct,
                         "se_pct": est.se_pct, "ci_low": lo, "ci_high": hi,
                         "covers_truth": est.covers(truth), "n_units": est.n_units})
        if (rep + 1) % 50 == 0:
            print(f"  {rep + 1}/{reps} replications done")

    runs = pd.DataFrame(rows)
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    runs.to_csv(out_dir / "monte_carlo_runs.csv", index=False)

    summary = runs.groupby("design", sort=False).agg(
        mean_estimate=("lift_pct", "mean"),
        sd_estimate=("lift_pct", "std"),
        mean_se=("se_pct", "mean"),
        coverage=("covers_truth", "mean"),
        units=("n_units", "first"),
    )
    summary.insert(0, "truth", truth)
    summary["bias"] = summary["mean_estimate"] - truth
    summary["rmse"] = runs.groupby("design", sort=False)["lift_pct"].apply(
        lambda s: float(np.sqrt(((s - truth) ** 2).mean())))
    summary = summary.round(3)
    summary.to_csv(out_dir / "design_summary.csv")
    print(f"\nTrue lift in on-time deliveries: {truth:.2f}%")
    print(summary.to_string())
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    main(args.reps, args.seed)
