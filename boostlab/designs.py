"""Experiment designs for a courier boost, and how each one is analysed.

1. naive_courier_ab        Randomize couriers: half get the boost everywhere.
2. zone_switchback         Randomize each zone x 2-hour block.
3. city_switchback_raw     Randomize the whole city x 2-hour block, analyse every hour.
4. city_switchback         Same, but drop the first hour of each block (burn-in).
5. district_switchback     Randomize 7 districts x 2-hour block, with burn-in.

Every function returns an Estimate of the % lift in on-time deliveries.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .analysis import Estimate, treatment_effect
from .simulate import Market, Outcome, simulate

BLOCK_HOURS = 2


def block_index(market: Market) -> np.ndarray:
    """Global index of the 2-hour block each hour belongs to (blocks never cross days)."""
    slot = market.hour_of_day - market.hour_of_day.min()
    blocks_per_day = int(np.ceil(market.params.hours_per_day / BLOCK_HOURS))
    return market.day * blocks_per_day + slot // BLOCK_HOURS


def switchback_assignment(
    market: Market, unit_of_zone: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Randomize boost on/off for each (unit, 2-hour block) with probability 1/2.

    unit_of_zone maps each zone to its randomization unit (zone, district or city).
    Returns a (Z, H) 0/1 schedule.
    """
    blocks = block_index(market)
    n_units = int(unit_of_zone.max()) + 1
    draws = rng.integers(0, 2, size=(n_units, blocks.max() + 1))
    return draws[unit_of_zone][:, blocks]


def summarise_blocks(
    market: Market, out: Outcome, unit_of_zone: np.ndarray, burn_in_hours: int
) -> pd.DataFrame:
    """Aggregate zone-hours into one row per (unit, block), dropping burn-in hours."""
    z, h = out.orders.shape
    blocks = block_index(market)
    hour_in_block = (market.hour_of_day - market.hour_of_day.min()) % BLOCK_HOURS
    keep = hour_in_block >= burn_in_hours

    frame = pd.DataFrame({
        "unit": np.repeat(unit_of_zone, h),
        "block": np.tile(blocks, z),
        "keep": np.tile(keep, z),
        "treat": out.treat.ravel(),
        "orders": out.orders.ravel(),
        "on_time": out.on_time.ravel(),
        "supply": out.supply.ravel(),
        "pay": out.courier_pay.ravel(),
    })
    frame = frame[frame["keep"]]
    agg = frame.groupby(["unit", "block"], as_index=False).agg(
        treat=("treat", "first"), orders=("orders", "sum"), on_time=("on_time", "sum"),
        supply=("supply", "sum"), pay=("pay", "sum"),
    )
    blocks_per_day = int(np.ceil(market.params.hours_per_day / BLOCK_HOURS))
    agg["day"] = agg["block"] // blocks_per_day
    agg["block_of_day"] = agg["block"] % blocks_per_day
    return agg


def analyse_switchback(agg: pd.DataFrame, design: str) -> Estimate:
    effect, se, base = treatment_effect(agg, "on_time", ["unit", "day", "block_of_day"])
    return Estimate(design, 100 * effect / base, 100 * se / base, len(agg))


def run_switchback(
    market: Market, rng: np.random.Generator, unit_of_zone: np.ndarray,
    burn_in_hours: int, design: str,
) -> tuple[Estimate, pd.DataFrame]:
    treat = switchback_assignment(market, unit_of_zone, rng)
    out = simulate(market, treat, rng)
    agg = summarise_blocks(market, out, unit_of_zone, burn_in_hours)
    return analyse_switchback(agg, design), agg


def zone_switchback(market, rng):
    units = np.arange(market.city.n_zones)
    return run_switchback(market, rng, units, burn_in_hours=1, design="Zone switchback")[0]


def city_switchback_raw(market, rng):
    units = np.zeros(market.city.n_zones, dtype=int)
    return run_switchback(market, rng, units, burn_in_hours=0,
                          design="City switchback, no burn-in")[0]


def city_switchback(market, rng):
    units = np.zeros(market.city.n_zones, dtype=int)
    return run_switchback(market, rng, units, burn_in_hours=1,
                          design="City switchback + burn-in")[0]


def district_switchback(market, rng):
    return run_switchback(market, rng, market.city.district, burn_in_hours=1,
                          design="District switchback + burn-in")[0]


def naive_courier_ab(market: Market, rng: np.random.Generator) -> Estimate:
    """Half of all couriers get the boost everywhere, all the time.

    Orders are shared between all couriers online, in proportion to the hours
    each group works. The analyst compares on-time deliveries completed by
    boosted couriers with those completed by control couriers.
    """
    p = market.params
    z, h = market.demand_rate.shape
    # Boosted couriers add genuinely new hours (the relocation share is not new time).
    new_hours = (1 - p.spill_share) * p.supply_lift
    treated_share = 0.5 * (1 + new_hours) / (1 + 0.5 * new_hours)

    # City-wide supply under the test: half the couriers work `new_hours` more.
    ab_market = Market(**{**market.__dict__,
                          "base_supply": market.base_supply * (1 + 0.5 * new_hours)})
    out = simulate(ab_market, np.zeros((z, h)), rng)
    treated_on_time = rng.binomial(out.on_time.astype(int), treated_share)
    control_on_time = out.on_time - treated_on_time

    days = market.day
    t_day = np.array([treated_on_time[:, days == d].sum() for d in np.unique(days)])
    c_day = np.array([control_on_time[:, days == d].sum() for d in np.unique(days)])
    lift = 100 * (t_day.sum() / c_day.sum() - 1)
    daily = 100 * (t_day / c_day - 1)
    se = daily.std(ddof=1) / np.sqrt(len(daily))
    return Estimate("Naive courier A/B", lift, se, n_units=len(daily))


DESIGNS = {
    "Naive courier A/B": naive_courier_ab,
    "Zone switchback": zone_switchback,
    "City switchback, no burn-in": city_switchback_raw,
    "City switchback + burn-in": city_switchback,
    "District switchback + burn-in": district_switchback,
}
