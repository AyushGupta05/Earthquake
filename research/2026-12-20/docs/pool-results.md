# The stronger baseline changes the answer

[Plan](protocol-246.md) · [Estimator](../experiments/pool_projection.py) · [Previous comparison](class-results.md) · [Weight sensitivity and full pool diagnostics](sequence-radius.md)

In the smaller retraining, a single procedure reduced both MAEs versus **three baselines in every one of the 15 tests**. Those baselines are the three ordinary mixture networks, the equal pool of all 15 networks used in our method, and 15 ordinary networks. The average changes were −5.49% overall and −33.44% on large earthquakes against the three mixtures. Against equal pooling they were −4.79% and −29.31%. Every control in the table below also met these two MAE criteria on the smaller panel.

With the historical checkpoints, only **11 of 15** passed both MAE criteria against both available references. The equal pool is the more accurate baseline for all-record MAE in 14 of the 15 historical comparisons. It has **higher high-label MAE** than the three mixtures in Taiwan. Staying too close to the pool costs us all three Taiwanese comparisons against the original mixture. A simple quarter step beats this more complicated method on the joint count. We would keep [P245](class-results.md) for the original question.

## One change to the fit

P245 estimates a distribution correction from held-out predictions within the decision panel, uses it to propose a price on high errors, and retains as much of the proposed movement as possible under [class](class-results.md#the-idea) and [shortfall](paired-shortfall.md) constraints. P246 starts from the pooled median for both the choice of price and the constraints. The original three-mixture median remains in the candidate set. There is no extra waveform inference relative to P245.

Here and below, "overall / high" gives percentage changes in the two MAEs, relative to the three mixtures unless stated otherwise. All tests use unrounded paired differences, with strict improvement for high magnitudes. Each cell is one dataset, one deadline and one training regime. The earthquake recordings are shared across regimes.

| Smaller retraining | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| [GEOFON M7](../results/pool_projection/pilot/geofon_ledger.csv) | −4.80 / −20.88 | −7.25 / −26.85 | −7.46 / −30.25 |
| [Chile M6](../results/pool_projection/pilot/chile_ledger.csv) | −1.41 / −28.81 | −4.49 / −56.23 | −5.96 / −67.18 |
| [INSTANCE M5](../results/pool_projection/pilot/instance_ledger.csv) | −3.48 / −33.66 | −6.04 / −38.13 | −8.22 / −29.23 |
| [STEAD M5](../results/pool_projection/pilot/stead_ledger.csv) | −6.26 / −46.39 | −7.73 / −54.79 | −9.63 / −57.49 |
| [CWA M5](../results/pool_projection/pilot/cwa_ledger.csv) | −1.91 / −2.81 | −3.58 / −2.78 | −4.17 / −6.17 |
| Average | −3.57 / −26.51 | −5.82 / −35.76 | −7.09 / −38.06 |
| Pooled | −3.28 / −5.08 | −5.30 / −5.92 | −6.70 / −8.95 |

All 15 improved when weighted equally by event or by sequence, when deleting any one sequence, after exclusions, below the high-magnitude threshold and on the extreme-residual band. Twelve passed simultaneous descriptive limits. Chile at one second and INSTANCE at one and five did not. The pooled gains across recording–deadline pairs were **5.01% and 6.50%**. There were 19,252 new false and 15,126 new true threshold crossings. Another 5,293 false and 3,693 true crossings disappeared. High-label absolute error increased in 98,331 recording–deadline pairs and decreased in 162,252.

| Historical models | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| [GEOFON](../results/pool_projection/archive/geofon_ledger.csv) | −4.62 / −11.27 | −4.65 / −20.96 | −5.21 / −23.51 |
| [Chile](../results/pool_projection/archive/chile_ledger.csv) | −2.50 / −13.99 | −3.58 / −33.79 | −4.78 / −35.81 |
| [INSTANCE](../results/pool_projection/archive/instance_ledger.csv) | −2.01 / −3.71 | −2.65 / −12.07 | −3.43 / −18.55 |
| [STEAD](../results/pool_projection/archive/stead_ledger.csv) | −2.29 / −8.08 | −2.57 / −15.75 | −2.64 / −15.46 |
| [CWA](../results/pool_projection/archive/cwa_ledger.csv) | −.97 / **+.68** | −1.54 / **+.57** | −1.96 / **+.18** |
| Average | −2.48 / −7.28 | −3.00 / −16.40 | −3.60 / −18.63 |
| Pooled | −1.72 / **+.24** | −2.29 / −.43 | −2.81 / −1.01 |

Against the mixtures, historical gains average 3.03% and 14.10% by cell but **2.21% and .31%** when pooled. Each cell improved on below-cutoff MAE and the full residual band. Event, sequence, deletion and cleaned comparisons all passed 12/15, simultaneous limits 9/15. New threshold crossings were 4,956 false and 5,688 true. Against the equal pool, historical overall error rose by .00000233 at one second in INSTANCE and .000012 at five seconds in CWA. High-label MAE fell in all 15, by less than one millionth of a magnitude at one second in CWA. The magnitude of those differences is important even though signs determine our counts.

## Controls

The last columns count historical cells where both MAEs passed, first against the three mixtures, then against equal pooling, then against both simultaneously. A quarter step and a half step interpolate directly from the pool to the proposed report. The later [fraction diagnostic](sequence-radius.md) interpolates to the protected output instead.

| Method | Smaller overall / high | Historical overall / high | Mix | Pool | Both |
|---|---:|---:|---:|---:|---:|
| P246 | −5.49 / −33.44 | −3.03 / −14.10 | 12 | 13 | 11 |
| P245 | −5.43 / −34.53 | −2.72 / −19.82 | 15 | 7 | 7 |
| Change only pricing | −5.41 / −34.69 | −2.71 / −20.14 | 15 | 7 | 7 |
| Change only protection | −5.51 / −33.29 | −3.05 / −12.61 | 12 | 13 | 11 |
| Protect P245 a second time | −5.38 / −32.55 | −3.04 / −12.70 | 12 | 9 | 9 |
| Average P245 and P246 | −5.51 / −34.04 | −2.99 / −17.35 | 15 | 9 | 9 |
| Fixed class weights | −5.55 / −33.81 | −3.02 / −16.15 | 12 | 13 | 11 |
| No class constraints | −5.58 / −35.29 | −2.97 / −18.10 | 15 | 10 | 10 |
| No residual constraint | −5.39 / −39.60 | −3.02 / −13.99 | 12 | 9 | 9 |
| Unconstrained proposal | −5.48 / −42.31 | −2.82 / −26.51 | 15 | 8 | 8 |
| Half step | −4.33 / −25.93 | −2.74 / −18.23 | 15 | 12 | 12 |
| Quarter step | −2.84 / −16.68 | −2.46 / −12.97 | 15 | 13 | **13** |
| Ordinary correction | −6.08 / −18.91 | −3.08 / −12.29 | 15 | 9 | 9 |

The main effect is changing which baseline is protected. The constraint preserved 80.7% of the absolute proposed movement on average on the smaller fits and just 32.0% historically. Eight of 75 historical P246 fits changed no calibration forecasts by more than $10^{-9}$. The original P245 comparison reproduced the saved predictions within $10^{-9}$. Four of 1,632 projection problems reached the iteration cap, all in [historical STEAD](../results/pool_projection/archive/stead_checks.csv). They used a feasible shorter movement. One was the primary, fold 3 at five seconds, with objective .176708 and upper bound .177663. The largest remaining difference including controls was .003366. No primary miss is in this subset.

## Other evaluations

These are overlapping studies, on which development choices have already been evaluated. Each comparison below lowered both MAEs against the mixtures and every mean of the worst p fraction of absolute errors for $.01\le p\le.05$ against those mixtures.

| Split | Average overall / high | Both baselines | Simultaneous vs mixture |
|---|---:|---:|---:|
| [Full GEOFON](../results/pool_projection/full/geofon_ledger.csv) | −5.46 / −21.84 | 3/3 | 3/3 |
| [Later Japan](../results/pool_projection/time/knet_ledger.csv) | −23.59 / −25.55 | 3/3 | 2/3 |
| [Japan rotation](../results/pool_projection/rotate/knet_ledger.csv) | −14.11 / −17.49 | 3/3 | 2/3 |
| [Capped USGS](../results/pool_projection/primary/mlaapde_ledger.csv) | −2.69 / −3.97 | 2/3 | 0/3 |
| [Capped fit on larger test](../results/pool_projection/enlarged/mlaapde_ledger.csv) | −2.93 / −5.23 | 2/3 | 0/3 |
| [Uncapped USGS](../results/pool_projection/uncapped/mlaapde_ledger.csv) | −2.46 / −3.53 | 3/3 | 1/3 |
| [Corrected California](../results/verified/pool_projection/archive/ceed_local_ledger.csv) | −3.41 / −26.45 | 3/3 | 2/3 |

The capped USGS three-second result is a tie with the equal pool. Calibration had zero high earthquakes. No high-label inequality was available in that fit.

## Reproduce

After [P245](class-results.md#reproduce), use `python -m experiments.pool_projection` with the same inputs, split names and working directories. The checks, decisions, ledger and other tables give the optimization diagnostics, prices, primary comparisons and controls.
