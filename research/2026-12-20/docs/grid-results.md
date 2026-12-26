# A correction that beat both reference forecasts on all five catalogues

[Plan](protocol-248.md) · [Implementation](../experiments/grid_projection.py) · [Why the simpler control matters](pool-results.md) · [Uncertainty](sequence-radius.md)

**Result.** At all three deadlines in all five catalogues, P248 lowered both all-record MAE and high-magnitude MAE against each of two forecasts. One forecast was the three ordinary mixture networks, the other the equal pool of all 15 available networks. This happened on both the smaller retraining and the historical models. The recording sets are the same in both experiments. **These are exploratory development results.** There is no independent 30-test confirmation.

| Forecast and reference | MAE pairs passed | Mean reduction overall | Mean reduction high | Pooled reduction overall | Pooled reduction high | Simultaneous limits passed |
|---|---:|---:|---:|---:|---:|---:|
| Smaller vs three mixtures | 15/15 | 5.50% | 32.52% | 5.02% | 7.25% | 13/15 |
| Smaller vs equal pool | 15/15 | 4.80% | 28.22% | 4.28% | 7.71% | 10/15 |
| Historical vs three mixtures | 15/15 | 3.16% | 15.99% | 2.39% | 2.15% | 12/15 |
| Historical vs equal pool | 15/15 | 1.14% | 9.68% | .30% | 2.28% | 10/15 |

The equal-weight mean treats each catalogue and deadline equally. The pooled result divides the increase or reduction in the total absolute error by the corresponding baseline total. At each deadline there are 3,882,597 evaluation recordings, 86,861 at or above the local high cutoff. Taiwan accounts for 82,763 high recordings. Chile contributes 103 from eight high sequences. These estimates answer different questions. The simultaneous limits are [fixed-fit paired diagnostics](inference.md) with 30 component comparisons per panel and reference. They omit the cost of choosing methods over many studies.

## What changed?

Let p be the median from pooling the 15 predictive distributions. Fit the [ordinary correction](secant.md) on the calibration records using the three sequence blocks from [P241](shortfall-results.md). Use the ordinary price only to train this adjustment, and apply three quarters of the fitted change in the distribution. Let m be its median. Obtain a candidate h as in [P246](pool-results.md), using p as the price reference. Here are the key steps.

1. Form the two baseline reports and the corrected medians under 17 costs, from 1 to 256 times as much loss on high magnitudes as on lower ones. Estimate the improvement over p for each action on all records and on the contribution of high labels. Use the [predictable gain estimator](predictable.md) within calibration blocks. Choose a point on their convex hull maximizing the product of squared overall improvement and high improvement subject to both being nonnegative. Use the corresponding interpolation of at most two reports. If all estimated high gains are zero, select by overall gain alone.
2. Infer the coarsest common decimal precision of the calibration labels among .1, .01 and .001, leaving outputs continuous when none applies. Let Q round to this precision with ties to even. Start at $b=Q(p+(h-p)/4)$. This **rounded quarter step by itself** is the key control.
3. Move from b toward Q(h), with Q(m) as the ordinary component. Divide the movement into [12 signed parts](projected-results.md#method), by direction, length and the share attributable to a change from the ordinary median. Use one coefficient per part, between zero and one. Maximize average absolute movement retained. Require no increase in the [mean of the worst 1–5% of errors](paired-shortfall.md) at any tail mass in this interval or any mixture of the three calibration blocks. Also require no increase in either [class's MAE under bounded changes of sequence weights](class-results.md#the-idea). The final forecast may lie between catalogue grid points.

For each fit and deadline these constraints are with respect to b on the calibration predictions. They **do not guarantee** improvement over p, the three mixtures or even b after refitting and evaluating on new recordings. The cutoff and predicted distribution are available at inference. The true magnitude, identity of a test earthquake and later waveform samples are unavailable to the rule. It costs 15 neural evaluations plus the correction and projection. The smaller retraining separates the waveforms used for fitting, decision calibration and testing. Historical networks may have seen calibration recordings during training.

## Results by catalogue and deadline

Each entry is **percentage change in all-record MAE / percentage change in high-label MAE**. Negative values are improvements. In every cell both MAEs also improved against the equal pool on the same recordings. The table links lead to magnitudes, counts and uncertainty diagnostics against the three mixtures.

| Smaller vs mixture | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| [GEOFON M7](../results/grid_projection/pilot/geofon_ledger.csv) | −5.09 / −19.88 | −6.77 / −26.10 | −7.36 / −29.96 |
| [Chile M6](../results/grid_projection/pilot/chile_ledger.csv) | −1.43 / −28.91 | −4.73 / −51.44 | −5.70 / −63.65 |
| [INSTANCE M5](../results/grid_projection/pilot/instance_ledger.csv) | −3.81 / −29.91 | −6.41 / −33.29 | −8.75 / −31.80 |
| [STEAD M5](../results/grid_projection/pilot/stead_ledger.csv) | −6.26 / −46.39 | −7.74 / −54.68 | −9.63 / −57.38 |
| [CWA M5](../results/grid_projection/pilot/cwa_ledger.csv) | −1.71 / −3.84 | −3.38 / −3.87 | −3.76 / −6.74 |
| Average | −3.66 / −25.79 | −5.81 / −33.88 | −7.04 / −37.91 |
| Pooled | −3.30 / −5.90 | −5.35 / −6.73 | −6.68 / −9.56 |

| Historical vs mixture | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| [GEOFON](../results/grid_projection/archive/geofon_ledger.csv) | −4.62 / −11.27 | −4.65 / −20.96 | −5.21 / −23.51 |
| [Chile](../results/grid_projection/archive/chile_ledger.csv) | −2.53 / −10.55 | −3.57 / −34.91 | −4.82 / −42.06 |
| [INSTANCE](../results/grid_projection/archive/instance_ledger.csv) | −2.25 / −9.78 | −3.14 / −19.23 | −4.14 / −24.64 |
| [STEAD](../results/grid_projection/archive/stead_ledger.csv) | −2.35 / −7.92 | −2.67 / −14.42 | −2.78 / −16.66 |
| [CWA](../results/grid_projection/archive/cwa_ledger.csv) | −.98 / −.99 | −1.60 / −1.33 | −2.05 / −1.66 |
| Average | −2.55 / −8.10 | −3.13 / −18.17 | −3.80 / −21.71 |
| Pooled | −1.81 / −1.48 | −2.49 / −2.36 | −3.09 / −2.93 |

The next two tables look directly at **the extra value beyond equal pooling**. They use the same signals as the first two. We recomputed the complete paired ledger from the stored forecasts, then compared unrounded deltas and pass flags with the earlier scoring code.

| Smaller vs pool | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| [GEOFON](../results/sequence_radius/pilot/geofon_P248_pool.csv) | −5.21 / −17.60 | −6.76 / −23.60 | −6.74 / −26.63 |
| [Chile](../results/sequence_radius/pilot/chile_P248_pool.csv) | −1.99 / −23.34 | −3.72 / −40.67 | −4.37 / −54.16 |
| [INSTANCE](../results/sequence_radius/pilot/instance_P248_pool.csv) | −3.28 / −25.12 | −4.69 / −28.20 | −6.34 / −26.32 |
| [STEAD](../results/sequence_radius/pilot/stead_P248_pool.csv) | −6.49 / −41.25 | −6.23 / −47.97 | −7.38 / −50.25 |
| [CWA](../results/sequence_radius/pilot/cwa_P248_pool.csv) | −1.79 / −3.91 | −3.22 / −5.82 | −3.81 / −8.46 |

| Historical vs pool | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| [GEOFON](../results/sequence_radius/archive/geofon_P248_pool.csv) | −4.83 / −10.83 | −4.30 / −18.98 | −4.87 / −21.73 |
| [Chile](../results/sequence_radius/archive/chile_P248_pool.csv) | −.14 / −12.52 | −.17 / −13.47 | −.33 / −15.54 |
| [INSTANCE](../results/sequence_radius/archive/instance_P248_pool.csv) | −.24 / −6.66 | −.50 / −8.32 | −.78 / −9.05 |
| [STEAD](../results/sequence_radius/archive/stead_P248_pool.csv) | −.20 / −5.85 | −.25 / −7.94 | −.27 / −8.74 |
| [CWA](../results/sequence_radius/archive/cwa_P248_pool.csv) | **−.013 / −1.66** | −.065 / −1.93 | −.094 / −2.02 |

The one-second historical CWA overall advantage over the pool was about **.000053 magnitude**. It disappears on removing one influential sequence. That cell passes the point test and would be hard to defend as a reliable practical gain.

## Did the model need the projection?

**For the MAE pass count alone, no.** The rounded quarter step also passed 15 smaller and 15 historical comparisons against both references. So did a rounded eighth step. It is important to compare the size and stability of the gains against these alternatives.

**For the size of the gains, there is evidence in its favor.** The full fit improved both MAEs over the rounded quarter step in **all 15 smaller tests and 12 historical tests**. The three historical misses were all-record increases in INSTANCE at one and three seconds and CWA at one second. High MAE fell in all 30 direct comparisons, although the three historical CWA differences were under .000001 magnitude. Against the three mixtures the rounded quarter step missed the extreme-residual check twice on the smaller models. It also cleared one more simultaneous test on those fits than P248.

The last two columns count joint wins against **both** references. Percentage changes are relative to the original three-mixture forecast. [Smaller controls](../results/grid_projection/pilot) · [Historical controls](../results/grid_projection/archive)

| Method | Smaller overall / high | Historical overall / high | Smaller | Historical |
|---|---:|---:|---:|---:|
| P248 | −5.50 / −32.52 | −3.16 / −15.99 | 15 | 15 |
| Rounded quarter step alone | −2.90 / −16.68 | −2.56 / −12.97 | 15 | 15 |
| Continuous quarter step alone | −2.84 / −16.68 | −2.46 / −12.97 | 15 | 13 |
| Rounded eighth step alone | −1.92 / −12.00 | −2.37 / −10.14 | 15 | 15 |
| Rounded half step alone | −4.39 / −25.94 | −2.84 / −18.23 | 15 | 14 |
| Rounded pool alone | −.80 / −7.31 | −2.13 / −7.21 | 3 | 6 |
| Continuous projection | −5.46 / −32.71 | −3.06 / −16.03 | 15 | 13 |
| Start at rounded pool | −5.54 / −33.37 | −3.12 / −14.00 | 15 | 12 |
| Start at rounded eighth step | −5.53 / −32.75 | −3.14 / −14.97 | 15 | 15 |
| Start at rounded half step | −5.37 / −32.73 | −3.16 / −19.81 | 15 | 14 |
| Omit residual constraint | −5.48 / −39.11 | −3.18 / −16.00 | 15 | 14 |
| Omit class comparisons | −5.58 / −34.24 | −3.11 / −18.86 | 15 | 12 |
| P246 | −5.49 / −33.44 | −3.03 / −14.10 | 15 | 11 |
| Round P246 at the end | −5.55 / −33.44 | −3.13 / −14.13 | 15 | 12 |
| Unprotected h | −5.48 / −42.31 | −2.82 / −26.51 | 15 | 8 |

The fitted grid was .1 in INSTANCE, .01 in STEAD and CWA, .001 in Chile and continuous in GEOFON. Dropping rounding produced the two historical Italian misses against the pool. The result concerns **predicting the reported catalogue values**. Rounding a forecast to the catalogue's precision offers no evidence of more information about unrounded physical magnitudes. An earlier [resolution experiment](protocol-42.md) motivated this comparison.

Compared with 15 ordinary networks P248 passed 15/15 on the smaller panel. Against the other ordinary correction and the distance-supervised equivariant model the counts were 14 and 12 on the smaller panel, 8 and 11 historically. P248 beat P153 on both MAEs in just 6 and 3 comparisons, P245 in 4 and 4. These competitors can improve one error more at the expense of the other. No single best predictor follows from the 15/15 result.

P248 retained an average of 70.36% of the remaining movement from b to Q(h) on smaller fits and 22.58% historically. One smaller fit and no historical fit moved zero calibration forecasts by more than $10^{-9}$. Of 1,632 solves including controls and supplementary evaluations, one used a shorter feasible move after reaching the iteration cap. This occurred for the P246 reproduction in STEAD, five seconds, fold 3. It matched the [earlier result](pool-results.md#controls). There were no numerical fallbacks in P248.

## How robust is the result?

* Against the original mixtures all 30 comparisons improved below the cutoff, with equal event weights, after removing any single sequence, after applying the recorded exclusions and on **every mean of the worst 1–5% of absolute errors**. With equal weight per sequence instead of per record, all-record MAE increased by .000452 for one-second Chile on the smaller retraining and .001766 for one-second CWA historically. The simultaneous limits missed on smaller Chile and INSTANCE at one second, and historical INSTANCE at all three deadlines.
* Against the 15-network pool only **5/15** historical cells also passed the worst-residual test, compared with 15/15 smaller ones. The largest historical increase was .00853 in three-second INSTANCE. Below-threshold CWA error rose at all three historical deadlines, even though the all-record MAE decreased. All 30 comparisons passed with equal event weights and after exclusions.
* Starting with recording weights and changing the weight of any sequence by a factor up to 1.25, the all, low and high comparisons together survived 15/15 and 15/15 against the mixtures, 15/15 and 12/15 against the pool. Starting each class at equal sequence mass the figures were 14 and 12 against the mixtures, 12 and 8 against the pool. [Sensitivity calculation](sequence-radius.md#exact-radius)
* Averages hide harm to individuals. On smaller models, 173,074 high recording–deadline pairs improved and **87,509 worsened** against the mixtures. There were 19,912 additional false and 16,020 additional true threshold crossings, with 4,288 false and 2,725 true crossings removed. Historical counts were 144,185 improved and 116,396 worsened. There were 7,518 new false and 8,151 new true crossings, with 5,360 false and 3,906 true crossings removed. Do not use this estimator as an alert rule on that evidence.

## Other settings

Each row passed both MAEs against both references at all three deadlines. The table gives the average percentage changes and the count meeting simultaneous descriptive limits. These are not independent replications. The two Japan evaluations overlap. The capped and expanded USGS evaluations use the same network fits. The uncapped USGS data overlap as well.

| Split | Vs mixture | Vs equal pool | Simultaneous vs mixture / pool |
|---|---:|---:|---:|
| [Full GEOFON](../results/grid_projection/full/geofon_ledger.csv) | −5.21 / −20.94 | −4.35 / −17.53 | 3 / 3 |
| [Later Japan](../results/grid_projection/time/knet_ledger.csv) | −23.81 / −25.51 | −18.63 / −34.92 | 2 / 3 |
| [Japan rotation](../results/grid_projection/rotate/knet_ledger.csv) | −13.57 / −15.84 | −9.47 / −17.47 | 2 / 3 |
| [Capped USGS](../results/grid_projection/primary/mlaapde_ledger.csv) | −2.92 / −5.48 | −1.66 / −2.17 | 2 / 0 |
| [Capped fit, larger USGS test](../results/grid_projection/enlarged/mlaapde_ledger.csv) | −3.08 / −6.01 | −1.53 / −1.72 | 1 / 1 |
| [Uncapped USGS](../results/grid_projection/uncapped/mlaapde_ledger.csv) | −2.55 / −3.19 | −1.54 / −2.49 | 1 / 1 |
| [Corrected California](../results/verified/grid_projection/archive/ceed_local_ledger.csv) | −3.35 / −26.25 | −.91 / −13.79 | 3 / 3 |

Capped USGS had no high labels to calibrate on, and the projection retained only .055% of the movement remaining after the quarter step on average. Improvements there are mostly due to the starting report. On uncapped USGS, two additional false crossings and no additional true crossings appeared against the original mixtures. The residual band improved everywhere here against the mixtures, but failed once on uncapped USGS against the pool.

## Reproduce

Use the [direct route](grid-run.md) to train the waveform networks and evaluate P248 and its three most important controls. The following longer route is for reconstructing the original ablations and comparisons.

After [P246](pool-results.md#reproduce), use the same arguments and working directories for the commands below. The first makes the forecasts. The second reads them back, verifies both original comparison endpoints and computes the full ledgers against the pool. The following commands cover the main panels.

~~~sh
for scale in pilot archive
do
  python -m experiments.grid_projection geofon chile instance stead cwa --scale "$scale" --study "$STUDY"
  python -m experiments.sequence_radius geofon chile instance stead cwa --scale "$scale" --study "$STUDY" --methods P248 P248_quarter P248_continuous
done
~~~

The complete first-stage checks are in the checks tables. Direct paired comparisons with the rounded step use the direct tables. The primary rows live in ledger, the alternatives in other, and the pool comparisons in [sequence_radius](../results/sequence_radius).
