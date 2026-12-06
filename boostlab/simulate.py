"""A small courier marketplace simulator.

Each zone-hour has order demand and courier supply (courier-hours online).
A courier *boost* (extra pay per delivered order) pulls more couriers online
in the boosted zone. Three real-world complications are built in, because they
are exactly what breaks a naive A/B test in a two-sided marketplace:

1. Interference between couriers: couriers share one pool of orders, so a
   boosted courier's extra deliveries are partly taken from other couriers.
2. Spatial spillover: part of the extra supply in a boosted zone is couriers
   who moved over from neighbouring zones, leaving those zones short.
3. Carry-over in time: supply reacts with a lag. Couriers take time to come
   online when a boost starts, and some stay after it ends.

All data is synthetic. Parameter values are illustrative, not estimates from
any real company.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .grid import HexCity, build_city

# Relative order volume by hour, for the operating hours 10:00 to 23:59.
HOUR_PROFILE = np.array(
    [0.55, 0.85, 1.10, 0.80, 0.55, 0.50, 0.60, 0.95, 1.35, 1.45, 1.15, 0.80, 0.60, 0.45]
)
OPEN_HOUR = 10


@dataclass
class MarketParams:
    days: int = 14
    radius: int = 3
    peak_orders_per_zone: float = 14.0   # downtown orders per hour at profile 1.0
    ring_decay: float = 0.75             # demand multiplier per ring away from downtown
    weekend_lift: float = 1.15
    deliveries_per_courier_hour: float = 2.4
    supply_peakiness: float = 0.7        # <1: supply is flatter than demand
    supply_ratio: float = 0.55           # baseline courier-hours per order (scale)
    supply_noise_sd: float = 0.15
    base_pay: float = 6.00               # courier pay per delivered order ($)
    boost: float = 2.00                  # extra pay per order in boosted zone-hours ($)
    supply_elasticity: float = 0.60      # % change in courier-hours per % change in pay
    spill_share: float = 0.40            # share of extra supply that moved from neighbours
    ramp_up: float = 0.50                # share of the effect missing in a boost's first hour
    carry_over: float = 0.50             # share of the effect that lingers one hour after
    max_on_time: float = 0.96
    on_time_steepness: float = 1.30

    @property
    def hours_per_day(self) -> int:
        return len(HOUR_PROFILE)

    @property
    def n_hours(self) -> int:
        return self.days * self.hours_per_day

    @property
    def supply_lift(self) -> float:
        """Direct % lift in courier-hours from the boost in a boosted zone."""
        return self.supply_elasticity * self.boost / self.base_pay


@dataclass
class Market:
    """Fixed features of the simulated city: geography, demand and supply levels."""
    params: MarketParams
    city: HexCity
    demand_rate: np.ndarray        # (Z, H) expected orders per zone-hour
    base_supply: np.ndarray        # (Z, H) expected courier-hours without a boost
    hour_of_day: np.ndarray        # (H,) clock hour 10..23
    day: np.ndarray                # (H,) day index
    first_hour_of_day: np.ndarray  # (H,) True at opening time
    spill_matrix: np.ndarray = field(repr=False, default=None)  # (Z, Z)


def build_market(params: MarketParams | None = None) -> Market:
    p = params or MarketParams()
    city = build_city(p.radius)

    hours = np.arange(p.n_hours)
    day = hours // p.hours_per_day
    slot = hours % p.hours_per_day
    weekend = np.isin(day % 7, [5, 6])

    zone_weight = p.ring_decay ** city.ring
    time_weight = HOUR_PROFILE[slot] * np.where(weekend, p.weekend_lift, 1.0)
    demand_rate = p.peak_orders_per_zone * np.outer(zone_weight, time_weight)

    # Supply follows demand but is flatter, so peaks are tight and quiet hours slack.
    base_supply = p.supply_ratio * demand_rate.mean() * (
        demand_rate / demand_rate.mean()
    ) ** p.supply_peakiness

    # spill_matrix[z, n]: share of zone z's spilled supply taken from neighbour n.
    degree = city.adjacency.sum(axis=1, keepdims=True)
    spill_matrix = city.adjacency / degree

    return Market(
        params=p,
        city=city,
        demand_rate=demand_rate,
        base_supply=base_supply,
        hour_of_day=OPEN_HOUR + slot,
        day=day,
        first_hour_of_day=slot == 0,
        spill_matrix=spill_matrix,
    )


def exposure(treat: np.ndarray, market: Market) -> np.ndarray:
    """Effective boost exposure per zone-hour, after ramp-up and carry-over.

    treat: (Z, H) array of 0/1 boost assignments.
    Returns values in [0, 1]: 1 in a boosted hour that follows a boosted hour,
    1 - ramp_up in the first boosted hour, carry_over in the first hour after
    a boost ends, 0 otherwise. Each day starts fresh (the boost schedule is
    published in advance, so the opening hour has no ramp-up).
    """
    p = market.params
    prev = np.roll(treat, 1, axis=1)
    prev[:, market.first_hour_of_day] = treat[:, market.first_hour_of_day]
    started = treat * (1 - prev)
    ended = (1 - treat) * prev
    return treat - p.ramp_up * started + p.carry_over * ended


@dataclass
class Outcome:
    orders: np.ndarray          # (Z, H) orders placed
    on_time: np.ndarray         # (Z, H) orders delivered on time
    supply: np.ndarray          # (Z, H) courier-hours online
    courier_pay: np.ndarray     # (Z, H) total courier pay ($)
    treat: np.ndarray           # (Z, H) boost assignment


def simulate(
    market: Market,
    treat: np.ndarray,
    rng: np.random.Generator,
    expected: bool = False,
) -> Outcome:
    """Run the marketplace for one experiment period under a boost schedule.

    expected=True returns expected values with no noise (used for ground truth).
    """
    p = market.params
    treat = treat.astype(float)
    z, h = market.demand_rate.shape

    if expected:
        orders = market.demand_rate.copy()
        supply_noise = np.ones((z, h))
    else:
        orders = rng.poisson(market.demand_rate).astype(float)
        sd = p.supply_noise_sd
        supply_noise = rng.lognormal(-0.5 * sd**2, sd, size=(z, h))

    base = market.base_supply * supply_noise
    extra = p.supply_lift * base * exposure(treat, market)
    # Part of the extra supply in boosted zones is couriers who left neighbours.
    pulled = p.spill_share * extra
    lost = market.spill_matrix.T @ pulled
    supply = np.maximum(base + extra - lost, 0.05 * base)

    capacity = supply * p.deliveries_per_courier_hour
    ratio = np.divide(capacity, orders, out=np.full_like(capacity, 10.0), where=orders > 0)
    p_on_time = p.max_on_time * (1 - np.exp(-p.on_time_steepness * ratio))

    if expected:
        on_time = orders * p_on_time
    else:
        on_time = rng.binomial(orders.astype(int), p_on_time).astype(float)

    courier_pay = orders * (p.base_pay + p.boost * treat)
    return Outcome(orders=orders, on_time=on_time, supply=supply,
                   courier_pay=courier_pay, treat=treat)


@dataclass
class Truth:
    on_time_lift_pct: float        # % change in on-time deliveries, boost everywhere vs nowhere
    on_time_rate_pp: float         # change in on-time rate, percentage points
    cost_per_order_change: float   # $ change in courier pay per order
    control_on_time_rate: float
    treated_on_time_rate: float


def ground_truth(market: Market) -> Truth:
    """The global effect: boost in every zone-hour versus no boost at all."""
    z, h = market.demand_rate.shape
    rng = np.random.default_rng(0)
    off = simulate(market, np.zeros((z, h)), rng, expected=True)
    on = simulate(market, np.ones((z, h)), rng, expected=True)
    rate_off = off.on_time.sum() / off.orders.sum()
    rate_on = on.on_time.sum() / on.orders.sum()
    return Truth(
        on_time_lift_pct=100 * (on.on_time.sum() / off.on_time.sum() - 1),
        on_time_rate_pp=100 * (rate_on - rate_off),
        cost_per_order_change=(on.courier_pay.sum() - off.courier_pay.sum()) / on.orders.sum(),
        control_on_time_rate=rate_off,
        treated_on_time_rate=rate_on,
    )
