import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from boostlab import build_market, ground_truth  # noqa: E402
from boostlab.designs import (  # noqa: E402
    block_index, city_switchback, naive_courier_ab, switchback_assignment,
)
from boostlab.grid import build_city  # noqa: E402
from boostlab.simulate import exposure  # noqa: E402


def test_city_geometry():
    city = build_city(3)
    assert city.n_zones == 37
    assert np.array_equal(city.adjacency, city.adjacency.T)
    assert city.adjacency.sum(axis=1).max() == 6
    assert city.n_districts == 7


def test_exposure_ramp_and_carry_over():
    market = build_market()
    z, h = market.demand_rate.shape
    treat = np.zeros((z, h))
    treat[:, 2:4] = 1                      # boost on at 12:00-14:00 on day 1
    e = exposure(treat, market)[0, :6]
    p = market.params
    assert np.allclose(e, [0, 0, 1 - p.ramp_up, 1, p.carry_over, 0])


def test_ground_truth_is_smaller_than_direct_supply_lift():
    market = build_market()
    truth = ground_truth(market)
    assert 0 < truth.on_time_lift_pct < 100 * market.params.supply_lift
    assert abs(truth.cost_per_order_change - market.params.boost) < 1e-9


def test_switchback_constant_within_blocks():
    market = build_market()
    rng = np.random.default_rng(0)
    treat = switchback_assignment(market, market.city.district, rng)
    blocks = block_index(market)
    for b in np.unique(blocks)[:10]:
        cols = treat[:, blocks == b]
        assert (cols == cols[:, :1]).all()


def test_city_switchback_unbiased_and_naive_biased():
    market = build_market()
    truth = ground_truth(market).on_time_lift_pct
    rng = np.random.default_rng(11)
    city = [city_switchback(market, rng).lift_pct for _ in range(60)]
    naive = [naive_courier_ab(market, rng).lift_pct for _ in range(20)]
    assert abs(np.mean(city) - truth) < 0.7
    assert np.mean(naive) > 2 * truth
