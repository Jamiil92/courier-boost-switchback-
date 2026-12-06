# Testing a courier pay boost: why a naive A/B test fails, and a switchback that works

**Question:** if a delivery app pays couriers an extra $2 per order, how many more orders arrive on time, and is it worth the money?

In a two-sided marketplace, that question is easy to get wrong. This project simulates a delivery city, runs five different experiment designs on the same boost, and checks each one against the true answer. It then analyses one two-week test the way I would present it to a pricing team.

> **All data here is simulated.** The marketplace model and its parameters are illustrative and do not come from any company. The point is the method: how to design, analyse and sanity-check a pricing experiment when units interfere with each other.

![Five experiment designs compared with the true effect](results/design_comparison.png)

## TL;DR

| | |
|---|---|
| **True effect** of a $2 boost everywhere | **+4.2%** on-time deliveries (on-time rate 77.6% → 80.9%) |
| **Naive courier A/B test** | says **+12.1%**, almost 3× too high; its 95% interval never contained the truth in 300 runs |
| **City-wide switchback, 2-hour blocks, 1-hour burn-in** | **+4.3%** on average; 95% intervals contain the truth **95%** of the time |
| **Decision** for the simulated city | don't roll out a blanket boost: it costs about **$60–70 per extra on-time delivery**. Next, test a boost targeted at zone-hours where couriers are scarce |
| **Test length** | 14 days gives 77% power; **run 21 days** for 96% |

## Why the naive A/B test is wrong

Randomizing couriers (half get the boost) feels natural, but it breaks the core assumption of an A/B test: that one unit's treatment doesn't affect another unit's outcome. The simulator builds in three effects that real delivery marketplaces have:

1. **Couriers compete for the same orders.** Boosted couriers work more hours and take orders that control couriers would have delivered. Comparing the two groups measures that *reallocation*, not new on-time deliveries. Demand is fixed, so the city-wide gain is much smaller.
2. **Spatial spillover.** Part of the extra supply in a boosted zone is couriers who drove over from neighbouring zones, leaving those zones short. Randomizing small zones makes boosted zones look better *and* control zones look worse, so the effect is overstated (+7.5% vs +4.2%).
3. **Carry-over in time.** Couriers take time to log on when a boost starts, and some stay after it ends. Without a burn-in, the first hour of each block is contaminated and the effect is understated (+3.1%). Coverage drops to 79%.

## The designs compared (300 simulated two-week experiments each)

| Design | Randomized unit | Avg estimate | Bias | 95% CI hits truth |
|---|---|---:|---:|---:|
| Naive courier A/B | courier | 12.1% | +7.9 | 0% |
| Zone switchback | zone × 2 h block | 7.5% | +3.3 | 25% |
| City switchback, no burn-in | city × 2 h block | 3.1% | −1.1 | 79% |
| **City switchback + burn-in** | **city × 2 h block** | **4.3%** | **+0.1** | **95%** |
| District switchback + burn-in | 7 districts × 2 h block | 5.5% | +1.4 | 88% |

Truth = +4.18%. Source: `results/design_summary.csv`.

The district design is the usual bias–variance trade-off. Smaller units give more blocks to analyse, but most zones in this city sit on a district border, so spillover still leaks through. Here the larger city-wide unit wins. In a bigger city with natural barriers (a river, a highway), districts could be the better choice. You would check that with this same simulation before launching.

### Switchback design checklist

- **Unit:** the whole city × time block, so couriers can't escape the treatment by moving zones.
- **Blocks:** 2 hours, long enough to measure but short enough to give 98 blocks in two weeks.
- **Carry-over:** drop the first hour of every block (burn-in) and analyse only the second hour.
- **Duration:** at least 3 weeks, covering every weekday and lunch and dinner peaks several times.
- **Metrics:** on-time deliveries as the primary metric; cost per order as a secondary metric; courier earnings per active hour as a guardrail.
- **Analysis:** one row per block. OLS of the metric on treatment with day and time-of-day fixed effects, and robust standard errors at the block level (the unit of randomization).

## Results of one two-week test (city switchback + burn-in)

Produced by `scripts/run_experiment.py` (fixed seed; full output in `results/experiment_report.json`).

| Metric | Control | Effect of boost | Std. error | Truth |
|---|---:|---:|---:|---:|
| On-time deliveries (primary) | — | **+4.6%** (95% CI 1.3% to 7.8%) | 1.65 | +4.2% |
| On-time rate | 74.7% | +2.9 pp | 0.74 | +3.2 pp |
| Courier pay per order | $6.00 | +$2.00 | — | +$2.00 |
| Courier earnings per active hour (guardrail) | $10.71 | +$2.02 | 0.20 | — |
| Orders per courier-hour | 1.79 | −0.19 | 0.03 | — |

**Reading it as a pricing team:**

- The boost works: more couriers log on and more orders arrive on time. Couriers also earn about $2 more per active hour, so the guardrail is safe.
- But we pay the $2 on *every* order to rescue about 3 in 100 from being late. That is **$2 ÷ 0.029 ≈ $70 per extra on-time delivery** (truth: about $62). A blanket boost only pays off if a late order costs the business more than that in refunds and lost customers.
- Peak vs off-peak: this run estimated +9.1% at lunch and dinner peaks and +2.3% off-peak. The peak interval is wide (SE 4.6), and the true split is much closer (+4.6% vs +3.9%). With 28 peak blocks, a two-week test can't support a segment decision. That is a reason to plan segment cuts in the power analysis up front, not after the fact.

**Recommendation:** don't ship the blanket boost. Test a *targeted* boost that is only on when a zone's courier-to-order ratio falls below a threshold. That puts the money where on-time rates are lowest. Use the same switchback design, run for 3 weeks, with cost per extra on-time delivery as the decision metric.

## How long to run it

| Days | Power to detect the true +4.2% | Avg 95% CI width |
|---:|---:|---:|
| 7 | 52% | 8.4 pts |
| 14 | 77% | 5.7 pts |
| 21 | 96% | 4.6 pts |
| 28 | 98% | 4.0 pts |

200 simulated experiments per duration; source: `results/power_by_duration.csv`.

## Run it yourself

```bash
git clone https://github.com/<your-username>/courier-boost-switchback.git
cd courier-boost-switchback
pip install -r requirements.txt

python scripts/run_monte_carlo.py --reps 300   # compare designs (~15 s)
python scripts/make_chart.py                   # results/design_comparison.png
python scripts/run_experiment.py               # one test + power analysis (~10 s)
pytest -q                                      # 5 tests
```

## Project structure

```
boostlab/
  grid.py        hexagonal city: 37 zones, neighbours, 7 districts
  simulate.py    marketplace: demand, courier supply, boost response,
                 spillover, ramp-up / carry-over, ground truth
  designs.py     the five experiment designs and their analysis
  analysis.py    OLS with fixed effects and robust standard errors
scripts/         Monte Carlo, single test report, chart
tests/           geometry, carry-over logic, bias checks
results/         CSV / JSON outputs and the chart
```

## How the simulator works

- **City:** a centre zone plus 3 rings of hexagons, the same layout as an H3 ring around downtown. Demand is highest downtown and falls 25% per ring. The zones are a plain axial hex grid, so there are no extra dependencies; swapping in real H3 cells only changes `grid.py`.
- **Time:** 14 days, open 10:00–24:00, with lunch and dinner peaks and 15% more orders on weekends.
- **Supply:** courier-hours follow demand but are flatter, so peaks are tight. Couriers deliver 2.4 orders per hour.
- **Boost response:** supply elasticity 0.6, so $2 on a $6 base pay adds 20% courier-hours in a boosted zone. 40% of that is couriers relocating from neighbouring zones, not new hours. Half of the effect is missing in a boost's first hour, and half lingers for an hour after it ends.
- **On time:** the probability of an on-time delivery rises with delivery capacity per order (capped at 96%).
- **Ground truth:** the same city with the boost on everywhere vs nowhere, without noise.

## Limitations

- The parameters are made up. In practice I would calibrate supply elasticity, spillover and carry-over from historical data, for example from past incentive campaigns, before trusting a design choice.
- Demand does not respond to delivery speed within the test window. Over months, better on-time rates would bring more orders, which a short test can't see.
- Couriers respond to the boost mechanically. Real couriers learn the schedule and may wait for boosted blocks, which is another reason to keep blocks short and the schedule random.

---

Author: Jamiil Touré Ali · Data scientist, Ottawa · built as a portfolio project on marketplace experimentation, drawing on my work on dynamic pricing for ride-hailing and delivery.
