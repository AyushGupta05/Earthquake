# When two corrections disagree, which point should a station report?

[Plan](protocol-235.md) · [Paired losses](../experiments/regret_median.py) · [Forecasting code](../experiments/regret_replay.py) · [Checks](regret-checks.md) · [Earlier correction](refit-results.md)

**Both MAEs fell in every original catalogue at 1, 3 and 5 seconds**, on the smaller retraining and on the historical fits. Against the stronger equal pool the counts were 15/15 and 7/15. A simpler combination of the two distributions won both comparisons against this robust method in eight of the fifteen smaller cases and lost just one. The experiment **fails its test of added value** for robust selection.

## The proposed decision

For each station prefix turn the fifteen neural networks into a histogram as before. Learn two different corrections on separate calibration sequences. One uses the outcome of a small move up from the existing report. The other uses the observed difference between two [endpoint losses](secant.md) at ordinary cost and a second learned scale. For each of 17 prices on high labels from 1 to 256 consider every probability distribution on the line joining those two corrected histograms.

For one distribution, regret is how much extra expected weighted absolute error we incur compared with using its own best report. That quantity is convex in the distribution because it is the supremum of linear loss differences. The **worst regret on a line occurs at an endpoint**. Between the two best reports the two regrets move in opposite directions. Equate them to obtain the minimax report. This is the pointwise optimization studied in [P234](regret-order.md).

The [P153 selection rule](predictable-results.md) then estimates gains against the three-mixture reference with the midpoint histogram and observed labels from held-out calibration sequences. It selects up to two reports to interpolate, also allowing the original and the equal-pool point. We issue **one scalar** for each test signal using only that deadline. The selection stage is a heuristic. Neither the minimax result nor the fact that reports increase with price guarantees a gain on new labels.

## Outcomes

Entries are percent changes in all-record / high-magnitude MAE versus the three original mixture fits on the same evaluation records. High means a true label of at least the stated magnitude. Each deadline covers 3,882,597 recordings including 86,861 high. Taiwan alone contributes 82,763 of the high recordings. The pooled rows use ratios of sums of errors. The other averages give each catalogue and deadline equal weight.

| Small retraining | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| [GEOFON M7](../results/regret_risk/pilot/geofon_ledger.csv) | −5.74 / −18.64 | −7.15 / −25.81 | −7.79 / −29.24 |
| [Chile M6](../results/regret_risk/pilot/chile_ledger.csv) | −.56 / −53.52 | −4.21 / −71.74 | −6.10 / −75.45 |
| [INSTANCE M5](../results/regret_risk/pilot/instance_ledger.csv) | −3.20 / −41.34 | −5.49 / −51.77 | −7.38 / −56.41 |
| [STEAD M5](../results/regret_risk/pilot/stead_ledger.csv) | −6.26 / −45.97 | −7.74 / −54.91 | −9.52 / −58.91 |
| [CWA M5](../results/regret_risk/pilot/cwa_ledger.csv) | −2.39 / −9.78 | −3.63 / −11.38 | −4.29 / −12.68 |
| Equal catalogue average | −3.63 / −33.85 | −5.64 / −43.12 | −7.02 / −46.54 |
| Pooled absolute errors | −3.33 / −11.84 | −5.13 / −14.38 | −6.50 / −16.01 |

Across all deadlines P235 averaged **−5.43 / −41.17**, or **−4.91 / −13.88** after pooling errors. It passed 15/15 unrounded comparisons against the three mixtures, fifteen ordinary networks, equal pooling, the ordinary head and the equivariant distance model. Against the three mixtures every point result also held with equal weighting by event or by sequence, when removing the most influential sequence for either metric, and on the separate evaluation subset flagged as clean. Even MAE below the threshold fell in all 15.

Only **10/15** passed the simultaneous descriptive uncertainty checks. Chile and INSTANCE missed at one second, CWA at all deadlines. Chile has just eight high sequences. At one second there, ordinary MAE fell from .24881 to .24741. High MAE fell from 2.26791 to 1.05421. A gain on this small group requires replication. The worst-residual check passed 13/15. The 1% most extreme absolute residuals worsened in the two longer INSTANCE comparisons despite lower high-label error.

Across the 260,583 high recording–deadline pairs, 196,819 improved and 63,764 worsened. Compared with the original reference we added 50,490 false and 36,260 true threshold crossings, and lost 1,627 false and 691 true crossings. These are crossings of the catalogue magnitude cutoff. The counts describe changes in both directions. They are not an estimate of warning effectiveness.

## Is minimizing the maximum regret the reason?

The same [held-out predictions](../results/regret_risk/pilot) were used for the following comparisons. A joint win requires overall MAE no larger and high MAE strictly smaller. A loss exchanges the two methods. Mixtures of signs and ties can leave some of the 15 comparisons in neither column.

| Smaller fits | Mean changes | Pooled changes | Passes vs mixture | P235 wins / losses |
|---|---:|---:|---:|---:|
| P235 | −5.43 / −41.17 | −4.91 / −13.88 | 15 | — |
| P153 | −5.03 / −38.61 | −4.47 / −12.96 | 15 | 11 / 0 |
| P233 | −5.41 / −42.03 | −5.04 / −15.01 | 14 | 5 / 7 |
| Earlier probe only | −4.58 / −38.80 | −4.04 / −12.99 | 15 | 14 / 0 |
| Learned endpoint only | −5.35 / −43.01 | −5.05 / −14.72 | 14 | 0 / 7 |
| Average of reports | −5.41 / −41.11 | −4.89 / −13.85 | 15 | 10 / 0 |
| Median of midpoint law | −5.44 / −41.18 | −4.92 / −13.90 | 15 | 1 / 8 |
| Average reports, same selected prices | −5.42 / −41.06 | −4.89 / −13.84 | 15 | 13 / 0 |
| Midpoint law, same selected prices | −5.44 / −41.27 | −4.92 / −13.92 | 15 | 0 / 11 |
| Normalize each law by total weight | −5.43 / −41.22 | −4.91 / −13.88 | 15 | 1 / 3 |
| Robust, only prices through 32 | −5.45 / −40.53 | −4.91 / −13.87 | 15 | 1 / 1 |
| Robust, half and full correction as endpoints | −5.48 / −42.21 | −5.00 / −15.79 | 15 | 1 / 8 |
| Single fixed .75 correction | −5.50 / −42.24 | −5.01 / −15.82 | 15 | 0 / 9 |
| Measured gains only | −5.00 / −38.95 | −4.50 / −12.02 | 15 | 6 / 0 |
| Integrated gains only | −5.53 / −39.56 | −5.03 / −13.50 | 15 | 0 / 1 |
| Ordinary price only | −5.90 / −17.68 | −5.44 / −4.95 | 15 | 0 / 0 |

The **fixed .75** row is P235_center. It multiplies the clipped ordinary correction by .75, which gives the mean law of the half and full corrections. It bypasses estimation of a second scale and the robust optimization. It added 62,143 false and 42,634 true crossings. It is a strong simple control to carry forward. It would be misleading to promote it to a prespecified winner after seeing these numbers.

In 26,061,918 calibration record–price evaluations on the pilot, P235 differed from the midpoint report by more than .001 magnitude 17.02% of the time. It reduced fitted worst regret by more than $10^{-9}$ on 96.57% of the comparisons. The average absolute movement was only .001465 and average modeled gain .000396 in weighted loss. Against the mean of point reports those averages were .002015 and .001079. These counts reuse calibration records across fits. Lower regret under these models is measurable even when label MAE favors the simple rule. Ten of 75 selected pilot plans included a price above 32. The largest single-row versus batched discrepancy across the two main panels was below $6\times10^{-12}$.

## Historical and separate evaluations

The [historical comparison](../results/regret_risk/archive) averaged **−2.82 / −29.45**, or **−1.83 / −8.46** pooled. All 15 passed on MAE, event weighting and single-sequence removal. Twelve passed the simultaneous limits and twelve the separate residual band. CWA at one second had worse below-threshold MAE by .00193 and worse equally sequence-weighted overall MAE by .00245. The historical neural fits may have seen calibration records. P235 achieved 6 wins and 2 losses against P153 and 7 wins against the equal pool. The fixed .75 control achieved −2.65 / −30.48 on average and −1.59 / −9.91 pooled. The archive used no prices above 32. P235 added 34,591 false and 23,974 true crossings there.

| Other test | 1 s | 3 s | 5 s | Wins / losses vs P153 | Simultaneous vs mixture |
|---|---:|---:|---:|---:|---:|
| [Full GEOFON](../results/regret_risk/full/geofon_ledger.csv) | −4.31 / −16.78 | −6.20 / −23.65 | −6.49 / −25.51 | 3 / 0 | 3 |
| [Later Japan](../results/regret_risk/time/knet_ledger.csv) | −18.05 / −15.65 | −26.90 / −36.16 | −28.52 / −44.07 | 3 / 0 | 2 |
| [Japan rotation](../results/regret_risk/rotate/knet_ledger.csv) | −9.52 / −12.68 | −15.94 / −28.79 | −18.79 / −36.16 | 3 / 0 | 3 |
| [Capped USGS](../results/regret_risk/primary/mlaapde_ledger.csv) | −3.83 / −4.40 | −4.37 / −6.88 | −4.51 / −10.86 | 1 / 0 | 1 |
| [Larger test, capped calibration](../results/regret_risk/enlarged/mlaapde_ledger.csv) | −4.17 / −7.58 | −4.34 / −6.28 | −4.63 / −8.63 | 1 / 0 | 2 |
| [Uncapped USGS](../results/regret_risk/uncapped/mlaapde_ledger.csv) | −1.27 / −3.71 | −2.31 / −8.91 | −2.38 / −11.01 | 0 / 0 | 2 |
| [California within catalogue](../results/verified/regret_risk/archive/ceed_local_ledger.csv) | −2.97 / −45.99 | −3.84 / −54.23 | −4.69 / −52.90 | 3 / 0 | 3 |

The one-second uncapped USGS high error moved from +.305% with the old learned endpoint to −.608% with old-price regret and −3.711% with the wider price menu. Simply expanding the learned endpoint's prices produced −2.819%. There were only **three high calibration recordings** in that evaluation. The broad comparison set, overlapping tests and repeated method design make these development observations. Full-scale retraining in the remaining catalogues, a frozen design and genuinely new sequences remain important.

## Reproduce

After [P233](refit-results.md), use the same prepared inputs. Run the California entry in the [corrected tree](california.md).

~~~sh
for scale in pilot archive
do
    python -m experiments.regret_replay geofon chile instance stead cwa --scale "$scale" --study "$STUDY"
done
python -m experiments.regret_replay geofon --scale full --study "$STUDY"
for scale in time rotate
do
    python -m experiments.regret_replay knet --scale "$scale" --study "$STUDY"
done
for scale in capped uncapped
do
    python -m experiments.regret_replay mlaapde --scale "$scale" --study "$STUDY"
done
python -m experiments.regret_replay ceed_local --scale archive --study "$STUDY"
~~~
