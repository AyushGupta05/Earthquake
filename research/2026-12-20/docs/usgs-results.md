# A new test with no large earthquakes in calibration

This test isolates a failure mode. When no large labels occur in the calibration set, how does the learner decide what to change? We fixed [the primary USGS experiment](https://github.com/AyushGupta05/Earthquake/blob/3243c782a57bc851834bbbb7adaad733f1e68d91/research/2026-12-20/docs/protocol-138.md) before collection. The [scoring code](https://github.com/AyushGupta05/Earthquake/blob/7c80d39a8fd07aa0f515152c78478ff5b0666516/research/2026-12-20/experiments/mla_score.py), [P145](https://github.com/AyushGupta05/Earthquake/blob/f87643757fa2ae36b7a99e0fa2f1afb7e38c747a/research/2026-12-20/experiments/exchange_policy.py) and [P146](https://github.com/AyushGupta05/Earthquake/blob/00a8161a540c06264f2d927d1bd20d6800ddc338/research/2026-12-20/experiments/reduced_policy.py) were all public before scoring. P145 and P146 are secondary hypotheses informed by the missing calibration support. We keep the primary test.

## Primary result

We trained 27 full-size networks for ten epochs on the [capped regional subset](usgs-data.md). The forecasts use one station and just the requested prefix. The baseline is the median from three mixture networks. The late sample contains 10,240 records including 17 M6+ observations from ten earthquakes in eight sequences. The additional and enlarged late panels reuse the same fitted functions. They overlap in earthquakes and sequences. They are sensitivity analyses.

The primary P137 prediction coincided with P58, P66, P137_site and their common anchor. The rule reduced both errors at all deadlines, including with equal weight per event and after deleting any single sequence. **This gives no evidence for the added value of the P137 floor.** The tilted forecast alone beat it on both endpoints at every deadline in both the primary and the enlarged samples.

| Absolute error on the primary sample | 1 s overall | 1 s M6+ | 3 s overall | 3 s M6+ | 5 s overall | 5 s M6+ |
|---|---:|---:|---:|---:|---:|---:|
| Original three mixtures | 0.3883 | 2.7183 | 0.3826 | 2.6326 | 0.3781 | 2.6020 |
| P137 and P58 | 0.3804 | 2.6294 | 0.3734 | 2.5235 | 0.3691 | 2.4824 |
| P145 with three networks | 0.3756 | 2.6302 | 0.3702 | 2.3974 | 0.3636 | 2.2400 |

The table below averages percentage changes relative to the three mixtures equally over 1, 3 and 5 seconds. Each listed procedure except the homogeneous 15 and distance-only comparison passed the paired point criterion on all three deadlines of both samples. Network counts refer to inference only. Some calibration procedures use auxiliary boosted regressions or additional teachers.

| Rule | Primary overall | Primary M6+ | Enlarged overall | Enlarged M6+ |
|---|---:|---:|---:|---:|
| P137 and P58, 15 | −2.28% | −4.00% | −2.50% | −4.94% |
| P58 tilted endpoint, 15 | −2.98% | −6.64% | −3.30% | −6.91% |
| Fixed half, 15 | −2.76% | −5.32% | −3.01% | −5.92% |
| Equal pool, 15 | −1.28% | −3.38% | −1.57% | −4.37% |
| Homogeneous mixture, 15 | +0.10% | +0.45% | +0.13% | +0.65% |
| Equivariant distance head, 3 | +4.37% | −9.41% | +3.24% | −10.88% |
| P122 protected, 15 | −2.54% | −3.79% | −2.66% | −4.74% |
| P122 whole step, 15 | −2.77% | −4.26% | −2.91% | −5.43% |
| P127 with six, late teacher | −1.28% | −2.10% | −1.28% | −2.08% |
| P127 with fifteen, late teacher | −2.76% | −4.20% | −2.90% | −5.22% |
| P133 observed selector, 15 | −3.91% | −3.48% | −3.97% | −3.54% |
| P145, 15 | −3.51% | −7.26% | −3.68% | −6.67% |
| ABE 012, 3 | −2.64% | −4.38% | −2.78% | −5.15% |
| P133, 3 | −3.89% | −3.40% | −3.94% | −3.54% |
| P145, 3 | −3.45% | −8.70% | −3.58% | −7.92% |

[Primary ledger](../results/mlaapde/scores/primary/ledger.csv) · [Additional records](../results/mlaapde/scores/added/ledger.csv) · [Enlarged panel](../results/mlaapde/scores/enlarged/ledger.csv) · [Primary comparisons](../results/mlaapde/scores/primary/controls.csv) · [Enlarged comparisons](../results/mlaapde/scores/enlarged/controls.csv) · [Independent MAE checks](../results/mlaapde/scores/verification.csv)

## Does borrowing help?

The [P145 estimator](exchange.md) can change what we do in the absence of large calibration labels. When every high gain is zero the [observed-only selector](yardstick.md) takes the smallest estimated overall error. P145 instead estimates the benefit of moving the rare cases by replacing some standardized residuals with those of other calibration sequences. Secondary thresholds determine how much to borrow. They include 24 M5+ observations in 17 sequences. This extrapolation requires judgment about the forecast scale and the relevance of smaller events.

In the [three-network experiment](protocol-146.md) the high coefficients were 3.13%, 3.59% and 4.34%. A small coefficient can matter a great deal when the empirical high gains are all zero. Scaling every estimated high gain by the same positive factor leaves the continuous maximizer unchanged. At 1 s the selector put 30.4% on the 32-fold tilted median and the rest on a residual regression. At 3 s it chose the 16-fold median. At 5 s it mixed the 12-fold and 16-fold medians. These are weights on outcomes for finding a median, not multipliers on the reported magnitude.

| Three-network P145 against the original baseline | 1 s | 3 s | 5 s |
|---|---:|---:|---:|
| Primary overall | −3.27% | −3.24% | −3.84% |
| Primary M6+ | −3.24% | −8.94% | −13.91% |
| Enlarged overall | −3.44% | −3.39% | −3.90% |
| Enlarged M6+ | −4.92% | −8.37% | −10.48% |
| Primary increase in individual M6+ errors, count | 5 | 4 | 1 |
| Enlarged increase in individual M6+ errors, count | 27 | 15 | 11 |

It also passed the point comparison against the same three networks pooled in each cell. Against the three-network observed selector, the high-label gains were 0.018, 0.163 and 0.235 magnitude units. The corresponding overall changes in MAE were −0.0010, **+0.0023 and +0.0037**. Our desired simultaneous improvement against that stronger baseline is missing at the last two deadlines. All six ABE assignments passed against the original baseline and their own pools in the primary and enlarged tests.

[Calibration decisions](../results/reduced/capped/mlaapde_decisions.csv) · [P145 with 15](../results/exchange/primary/mlaapde_ledger.csv) · [P145 with three](../results/reduced/primary/mlaapde_ledger.csv) · [Paired comparisons](../results/reduced/primary/mlaapde_direct.csv) · [Additional](../results/reduced/added/mlaapde_ledger.csv) · [Enlarged](../results/reduced/enlarged/mlaapde_ledger.csv) · [Assignments](../results/reduced/primary/mlaapde_seeds.csv)

## Limits, distance and warnings

* All M6+ observations in the primary set have a Pn pick. The [subgroups](../results/mlaapde/scores/primary/subgroups.csv) show BH and HH stations gain on both metrics at all times. The HN sample has just one record and no high events. Fifteen high traces use Mww and two use mb. The nearby subset within 300 km has only three high recordings from two events. P137 passes there in two deadlines. It also passes two of three on the [enlarged nearby subset](../results/mlaapde/scores/enlarged/subgroups.csv), now with 18 traces from eleven high events. The full-panel gain cannot be generalized to near-source decisions.
* At M5+, the primary P137, protected rule and tilted endpoint passed all three. At M7+ there is **one earthquake**, and the tilted endpoint passed twice. [Threshold table](../results/mlaapde/scores/primary/points.csv) · [Larger sample](../results/mlaapde/scores/enlarged/points.csv) · [Additional sample with no M7+](../results/mlaapde/scores/added/points.csv).
* The primary anchor increased two, two and three individual high errors. It reduced CVaR at 95% and 99% at all three times, but the average change in overall error with equal station weights was slightly positive at all three. The protected P122 and P127 variants retained their crossing and individual restrictions, verified on the issued points. The [event table](../results/mlaapde/scores/primary/events.csv) and [expanded event table](../results/mlaapde/scores/enlarged/events.csv) use anonymous event indices.
* The 3-network P145 estimates reduce both CVaR summaries at each time. Their family-adjusted upper limits for high-error change were +0.151, −0.054 and +0.033 on the primary set. Only the middle one supported a strict reduction under that convention. On the expanded sample the three values were +0.172, −0.075 and −0.069. There is no family correction here for exploring so many candidate methods.
* **Size estimation is not alarm performance.** At 5 s on the primary set, the reference made zero M6 calls. The reduced rule made six, all false. It still underestimates many large events. On the enlarged set, 4 of 30 calls were correct at 5 s. Earthquake sequences and repeated stations also limit independence. No procedure in this study supports deployment. [Primary crossings](../results/reduced/primary/mlaapde_alerts.csv) · [Expanded crossings](../results/reduced/enlarged/mlaapde_alerts.csv).
