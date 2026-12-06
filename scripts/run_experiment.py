"""Run one two-week city switchback test and write the decision report.

This is the analysis an analyst would hand to the pricing team after the test:
primary metric, guardrails, peak vs off-peak split, cost per extra on-time
delivery, and how long the test needs to run.

Usage:  python scripts/run_experiment.py
Writes results/experiment_report.json and results/power_by_duration.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from boostlab import MarketParams, build_market, ground_truth  # noqa: E402
from boostlab.analysis import treatment_effect  # noqa: E402
from boostlab.designs import BLOCK_HOURS, city_switchback, run_switchback  # noqa: E402
from boostlab.simulate import simulate  # noqa: E402

PEAK_BLOCKS = {1, 4}   # 12:00-14:00 lunch and 18:00-20:00 dinner


def segment_truth(market, peak: bool) -> tuple[float, float]:
    """True % lift in on-time deliveries, and true boost cost per extra on-time
    delivery, within peak or off-peak blocks."""
    z, h = market.demand_rate.shape
    rng = np.random.default_rng(0)
    off = simulate(market, np.zeros((z, h)), rng, expected=True)
    on = simulate(market, np.ones((z, h)), rng, expected=True)
    block_of_day = (market.hour_of_day - market.hour_of_day.min()) // BLOCK_HOURS
    mask = np.isin(block_of_day, list(PEAK_BLOCKS))
    mask = mask if peak else ~mask
    lift = 100 * (on.on_time[:, mask].sum() / off.on_time[:, mask].sum() - 1)
    extra = on.on_time[:, mask].sum() - off.on_time[:, mask].sum()
    cost = (on.courier_pay[:, mask].sum() - off.courier_pay[:, mask].sum()) / extra
    return lift, cost


def main(seed: int = 2026) -> dict:
    market = build_market()
    truth = ground_truth(market)
    rng = np.random.default_rng(seed)
    city = np.zeros(market.city.n_zones, dtype=int)
    est, agg = run_switchback(market, rng, city, burn_in_hours=1,
                              design="City switchback + burn-in")

    fe = ["day", "block_of_day"]
    agg["on_time_rate"] = agg["on_time"] / agg["orders"]
    agg["cost_per_order"] = agg["pay"] / agg["orders"]
    agg["earnings_per_hour"] = agg["pay"] / agg["supply"]
    agg["orders_per_courier_hour"] = agg["orders"] / agg["supply"]

    rate, rate_se, rate_base = treatment_effect(agg, "on_time_rate", fe)
    cost, cost_se, cost_base = treatment_effect(agg, "cost_per_order", fe)
    earn, earn_se, earn_base = treatment_effect(agg, "earnings_per_hour", fe)
    util, util_se, util_base = treatment_effect(agg, "orders_per_courier_hour", fe)

    segments = {}
    for label, is_peak in [("peak", True), ("off_peak", False)]:
        part = agg[agg["block_of_day"].isin(PEAK_BLOCKS) == is_peak]
        eff, se, base = treatment_effect(part, "on_time", fe)
        true_lift, true_cost = segment_truth(market, is_peak)
        extra_cost = market.params.boost * part.loc[part["treat"] == 1, "orders"].mean()
        segments[label] = {
            "lift_pct": round(100 * eff / base, 2),
            "se_pct": round(100 * se / base, 2),
            "true_lift_pct": round(true_lift, 2),
            "extra_on_time_per_block_hour": round(eff, 1),
            "boost_cost_per_extra_on_time_delivery": round(extra_cost / eff, 2) if eff > 0 else None,
            "true_cost_per_extra_on_time_delivery": round(true_cost, 2),
            "blocks": int(len(part)),
        }

    # Power: how often does a city switchback + burn-in detect the effect?
    power_rows = []
    for days in (7, 14, 21, 28):
        m = build_market(MarketParams(days=days))
        prng = np.random.default_rng(100 + days)
        hits, widths = [], []
        for _ in range(200):
            e = city_switchback(m, prng)
            lo, hi = e.ci
            hits.append(lo > 0)
            widths.append(hi - lo)
        power_rows.append({"days": days, "power": round(float(np.mean(hits)), 3),
                           "mean_ci_width_pct": round(float(np.mean(widths)), 2)})
    power = pd.DataFrame(power_rows)
    (ROOT / "results").mkdir(exist_ok=True)
    power.to_csv(ROOT / "results" / "power_by_duration.csv", index=False)

    lo, hi = est.ci
    report = {
        "design": est.design,
        "blocks_analysed": est.n_units,
        "primary_on_time_deliveries": {
            "lift_pct": round(est.lift_pct, 2), "se_pct": round(est.se_pct, 2),
            "ci95": [round(lo, 2), round(hi, 2)],
            "true_lift_pct": round(truth.on_time_lift_pct, 2),
        },
        "on_time_rate": {
            "control": round(100 * rate_base, 1),
            "change_pp": round(100 * rate, 2), "se_pp": round(100 * rate_se, 2),
            "true_change_pp": round(truth.on_time_rate_pp, 2),
        },
        "cost_per_order": {"control": round(cost_base, 2), "change": round(cost, 2),
                           "se": round(cost_se, 3)},
        "guardrail_earnings_per_active_hour": {
            "control": round(earn_base, 2), "change": round(earn, 2), "se": round(earn_se, 2)},
        "orders_per_courier_hour": {"control": round(util_base, 2), "change": round(util, 3),
                                    "se": round(util_se, 3)},
        "segments": segments,
        "power_by_duration": power_rows,
    }
    with open(ROOT / "results" / "experiment_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
