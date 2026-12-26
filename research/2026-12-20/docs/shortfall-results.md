# Can we reduce error on large earthquakes and on the worst mistakes?

[Plan](protocol-241.md) · [Algorithm](../experiments/shortfall_replay.py) · [Derivation](paired-shortfall.md) · [Numerical checks](shortfall-checks.md)

**Yes on both five-catalogue development panels, with smaller gains on large earthquakes.** P241 lowered overall MAE and high-magnitude MAE in all 15 comparisons against the three mixture networks on each panel. In every comparison it also lowered the average of the largest p fraction of absolute errors **at every p from 1% to 5%**. This third test concerns the size of the errors, irrespective of earthquake magnitude. It uses the entire sorted error distribution, with fractional mass at the boundary. See the [scorer](../experiments/guard_audit.py).

Two findings limit the claim. First, guarding each calibration population separately did just as well on the pass counts. Second, when tested on the later Japanese earthquakes P241 never changed the reference estimate. A constraint intended to prevent costly mistakes also suppressed useful changes.

## What is fitted?

1. Construct h, the fixed three-quarter correction from [P235](regret-results.md), using predictions from outside each of three calibration blocks. It estimates the change in distribution using ordinary absolute losses, then lets high outcomes carry more weight when choosing the report. Its ordinary median m omits this last step. The reference r is the original three-network mixture median.
2. On calibration predictions, evaluate m against r. Keep m as an initial report if the worst mean error in every stated tail fraction and **every mixture** of the three blocks does not increase. Otherwise start at r.
3. Keep as much of the straight move from that report to h as the same constraint permits. This is a one-dimensional convex feasibility problem. The calibration blocks determine one fraction per fit and deadline. Refit the correction with all the calibration observations. At deployment we need only the station's own prefix and fitted parameters.

The constraint refers to the supplied empirical populations. The independently evaluated test forecasts can still fail. Reusing a fitted rule on a future population requires additional assumptions. All 54 comparison rows across the main and supplementary tables reproduced the earlier P235_center overall, high, below-threshold and worst-band changes exactly with h alone. The earlier uncorrected control was also checked per recording. Across the two main panels the largest discrepancy between a single-record and batched prediction was below $2\times 10^{-14}$ magnitude.

## Smaller retraining

Entries give changes in all-record / high MAE in percent against the three mixtures. We counted a success only if the first was nonpositive and the second strictly negative before rounding. The last column is the largest change in a residual tail mean across the entire band and all three deadlines, in magnitude units.

| Catalogue and high cutoff | 1 s | 3 s | 5 s | Worst residual change |
|---|---:|---:|---:|---:|
| [GEOFON M7](../results/shortfall_risk/pilot/geofon_ledger.csv) | −5.27 / −17.45 | −7.25 / −27.54 | −7.36 / −29.95 | −.1032 |
| [Chile M6](../results/shortfall_risk/pilot/chile_ledger.csv) | −1.28 / −23.97 | −4.25 / −71.92 | −6.24 / −75.61 | −.0182 |
| [INSTANCE M5](../results/shortfall_risk/pilot/instance_ledger.csv) | −3.39 / −37.32 | −6.01 / −38.03 | −4.55 / −24.82 | −.0130 |
| [STEAD M5](../results/shortfall_risk/pilot/stead_ledger.csv) | −6.26 / −46.39 | −7.70 / −55.02 | −9.49 / −59.06 | −.0217 |
| [CWA M5](../results/shortfall_risk/pilot/cwa_ledger.csv) | −.67 / −5.58 | −1.97 / −6.77 | −2.73 / −3.75 | −.0162 |
| Average | −3.37 / −26.14 | −5.44 / −39.86 | −6.07 / −38.64 | |
| Pooled absolute errors | −2.75 / −7.72 | −4.63 / −9.65 | −5.03 / −6.63 | |

P241 averaged **−4.96% overall and −34.88% high**, or **−4.07% and −8.00% pooled**. Each deadline has 3,882,597 recordings and 86,861 high recordings, 82,763 of them in Taiwan. The large Chile results have only eight high sequences behind them.

* All 15 passed after deleting any one sequence and on the previously defined clean subset. Fourteen passed under equal weighting by earthquake, twelve by sequence. On CWA at one second the event-average ordinary loss rose .00279 and below-threshold MAE rose about .0009. Nine passed the descriptive simultaneous limits. These intervals are not adjusted for the long sequence of method changes.
* Against the fifteen-network equal pool and fifteen ordinary networks it passed 15/15. Against the ordinary and equivariant distance heads it passed 13/15. Against P153 it won both metrics 6/15, against P235 just 3/15.
* Of 260,583 high recording–deadline pairs, 98,019 improved and 27,431 worsened under the reporting tolerance. There were 23,703 new false and 17,624 new true threshold crossings, and 915 lost false and 471 lost true crossings. Protecting a tail of errors does not imply fewer false alarms.

## Historical checkpoints

| Catalogue | 1 s | 3 s | 5 s | Worst residual change |
|---|---:|---:|---:|---:|
| [GEOFON](../results/shortfall_risk/archive/geofon_ledger.csv) | −4.68 / −10.94 | −4.85 / −18.92 | −5.34 / −21.67 | −.0666 |
| [Chile](../results/shortfall_risk/archive/chile_ledger.csv) | −1.52 / −28.78 | −2.31 / −39.77 | −4.54 / −51.43 | −.0060 |
| [INSTANCE](../results/shortfall_risk/archive/instance_ledger.csv) | −.30 / −1.66 | −1.33 / −15.08 | −.56 / −8.92 | −.0012 |
| [STEAD](../results/shortfall_risk/archive/stead_ledger.csv) | −1.86 / −21.50 | −1.99 / −27.58 | −2.52 / −35.25 | −.0024 |
| [CWA](../results/shortfall_risk/archive/cwa_ledger.csv) | −.031 / −.108 | −.75 / −3.31 | −1.20 / −5.14 | −.0003 |
| Average | −1.68 / −12.60 | −2.25 / −20.93 | −2.83 / −24.48 | |
| Pooled absolute errors | −.65 / −.73 | −1.36 / −4.38 | −1.60 / −6.21 | |

The historical averages were **−2.25% overall and −19.34% high**, or **−1.15% and −3.37% pooled**. The one-second CWA result is very close to zero. Below-threshold MAE fell in all 15. All 15 passed event weighting and sequence deletion, 14 passed sequence weighting and 11 passed simultaneous limits. There were 9,161 new false and 8,086 new true crossings. The pass count against the equal pool was just **5/15**. Historical training can include observations later used for calibration.

## Does the more demanding criterion help?

Counts below require the two MAEs **and** the entire residual band against r, out of 15. See [smaller](../results/shortfall_risk/pilot) and [historical](../results/shortfall_risk/archive) per-fit decisions, tests and direct comparisons.

| Method | Smaller average | Passes | Historical average | Passes |
|---|---:|---:|---:|---:|
| P241 | −4.96 / −34.88 | 15 | −2.25 / −19.34 | 15 |
| Only separate blocks | −4.97 / −34.91 | 15 | −2.27 / −19.51 | 15 |
| Only 1% and 5%, allow all mixtures | −4.96 / −35.05 | 15 | −2.32 / −20.25 | 15 |
| One pooled population | −5.43 / −40.01 | 13 | −2.67 / −25.72 | 12 |
| Equal mass per sequence inside block | −4.29 / −29.30 | 15 | −1.90 / −14.93 | 11 |
| Always start at r | −4.59 / −33.98 | 15 | −2.19 / −19.00 | 15 |
| Unrestricted h | −5.50 / −42.24 | 13 | −2.65 / −30.48 | 9 |
| Ordinary m | −6.08 / −18.91 | 15 | −3.08 / −12.29 | 12 |
| Halfway from m to h | −5.94 / −31.43 | 15 | −2.93 / −22.74 | 11 |
| Square roots of selected prices | −6.01 / −30.11 | 15 | −2.98 / −22.36 | 11 |

In 75 smaller and 75 historical fits, taking the three blocks separately violated the full calibration constraint by over $10^{-8}$ in 2 and 6 fits. Checking just the ends violated it in 3 and 29 fits. Pooling violated it in 31 and 57. The mixture check changed 246,046 smaller and 1,284,429 historical recording–deadline predictions by over $10^{-9}$ against the blockwise check. Yet **the prespecified attribution test failed**. There was no extra out-of-sample pass against the separate-block control. The stronger constraint helps with the mathematical target for a supplied family, and sacrificed high-label performance here.

## Supplementary tests

| Evaluation | Average changes | MAE passes | Also residual band |
|---|---:|---:|---:|
| [Full GEOFON](../results/shortfall_risk/full/geofon_ledger.csv) | −5.09 / −20.34 | 3 | 3 |
| [Later Japan](../results/shortfall_risk/time/knet_ledger.csv) | 0 / 0 | 0 | 0 |
| [Rotation in Japan](../results/shortfall_risk/rotate/knet_ledger.csv) | −13.13 / −21.11 | 3 | 3 |
| [Capped USGS](../results/shortfall_risk/primary/mlaapde_ledger.csv) | −.18 / −.26 | 1 | 1 |
| [Extended test, capped calibration](../results/shortfall_risk/enlarged/mlaapde_ledger.csv) | −.17 / −.22 | 1 | 1 |
| [Uncapped USGS](../results/shortfall_risk/uncapped/mlaapde_ledger.csv) | −2.14 / −8.04 | 3 | 2 |
| [Corrected California](../results/verified/shortfall_risk/archive/ceed_local_ledger.csv) | −2.57 / −23.69 | 3 | 3 |

In the later Japan test the constraint eliminated the entire move at each deadline. On those same records the unrestricted h improved overall and high MAE by an average of 24.22% and 31.95%. The capped USGS comparison has zero high calibration records. There the rule fell back entirely at 1 and 5 seconds. This motivates [P243](protocol-243.md), which can keep some parts of a move even when others fail.

## Reproduce

Use the [P235 commands and prepared inputs](regret-results.md#reproduce), replacing the module with `experiments.shortfall_replay`. Run the supplementary comparisons with the same split and the California entry from the corrected tree. Individual prediction files remain local.
