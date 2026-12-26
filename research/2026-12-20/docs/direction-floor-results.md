# Which information would actually help?

26 December 2026 · [Recommendation](direction-plan.md) · [Proof of the floor bound](direction-floor.md) · [Average objective](direction-average.md) · [One more summary and multiple environments](direction-signal.md)

**The saved forecasts are too weak in ordinary accuracy after projection for a nonlinear transformation based on these summaries to have an advantage over an affine one.** This conclusion holds on all 29 empirical distributions for each of six archived forecasts. It includes the exact high-movement summary, even if the bound on that summary could be strengthened. This is a statement about worst-case performance over a particular set of possible pairings, conditional on knowing aggregate quantities. It leaves room for a method that uses the actual pairing of the signal and the error.

## Keep four questions separate

1. **Can a chosen fraction of the original proposal work?** The unrestricted [segment study](direction-geometry.md) allows upward and downward changes. It establishes a hindsight benchmark. The original A and B still pass only 4/15 pilot cells each against CatBoost at full strength.
2. **What if every eligible high case must benefit?** Here the movement is clipped into the interval between the strong tree forecast and the high cutoff. If the tree already reaches the cutoff, leave it alone. Every such move helps or ties the tree on every high record. Requiring at least a fixed fraction of the gap on every eligible input also forces upward moves on ordinary cases.
3. **What can be guaranteed on average from just a few summaries?** We know the weighted residual distribution and a lower bound on the projected forecast's ordinary saving. Optionally include a lower bound on its mean movement on high cases. The joint dependence can change. The proposed theory prices optimal transformations of the single projected signal under this uncertainty.
4. **What can be recovered from a known joint distribution?** The hindsight shrinkage column uses the complete empirical pairing of each projected signal with outcomes. It chooses a fraction with evaluation labels and is deliberately optimistic. It can exceed the summary-based optimum because it knows more. This does not make that fraction deployable.

The studies were specified in order as a [uniform-floor calculation](direction-floor-plan.md), a [localization check](direction-localization-plan.md), and an [additional-mean diagnostic](direction-signal-plan.md). The last was motivated by the first two. The affine threshold was derived **after observing the ties**. Each stage uses previously seen results. None is a prospective evaluation.

## The 15 pilot comparisons

All numerical columns are percentages. Bigger savings are better. A negative ordinary saving means worse overall MAE. The two references in addition to the expanded MAE tree are the original single and pooled comparators. Their strongest ordinary and high MAEs are taken separately. This requires a single forecast to meet both requirements against all three.

* **Available** is the fraction of tree high MAE that moving every eligible prediction to the cutoff would remove. **Need** is the minimum uniform fraction of that available movement sufficient for a 5% high reduction versus the best high reference. **Max** is the greatest uniform fraction consistent with the strongest ordinary benchmark, even with the outcome visible when choosing how much farther to move. If Max is below Need, that uniform target is impossible on this archive.
* **Robust** is the least projected ordinary saving, in percent of ordinary tree MAE, that would ensure the requested uniform floor under every allowed pairing. **Favorable** is the least optimal ordinary saving an ideal information set would need in its most favorable arrangement to attain that same floor. These two prices refer to different guarantees. Neither predicts the actual gain of an untrained model.
* **B overall** and **B high** are the projected B forecast's observed savings versus the tree before any further transformation. **Two summaries** is the best robust average high reduction versus the strongest high reference, given the actual projected ordinary and high savings as one-sided bounds, and the full residual marginal. **Paired** is the best high reduction for a scalar shrinkage of the projected B on the complete scored outcomes subject to the ordinary cap. Dashes denote infeasibility for that column. A zero denotes no guaranteed improvement.
* **Decile** asks only whether the uniform target would be feasible with a label oracle, using one fixed high-score eligibility gate. No outcome was used to pick the rank. The rank cutoff uses unlabeled forecasts in the old evaluation population, so it is still transductive.

| Catalogue | s | Available | Need | Max | Robust | Favorable | B overall | B high | Two summaries | Paired | Decile |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| GEOFON | 1 | 76.05 | 6.57 | 17.42 | 13.84 | 4.20 | -3.52 | 13.90 | 0.000 | 2.13 | yes |
| GEOFON | 3 | 69.73 | 7.17 | 14.53 | 20.76 | 6.30 | -3.69 | 12.23 | 0.000 | 2.00 | yes |
| GEOFON | 5 | 64.57 | 7.74 | 13.35 | 25.35 | 8.26 | -3.29 | 13.25 | 0.000 | 2.70 | yes |
| N. Chile | 1 | 65.01 | 7.69 | 5.05 | — | — | -1.29 | 14.93 | 0.000 | 9.17 | no |
| N. Chile | 3 | 50.56 | 9.89 | 4.29 | — | — | -2.41 | 17.30 | 0.048 | 9.25 | no |
| N. Chile | 5 | 57.32 | 8.72 | 4.04 | — | — | -3.07 | 35.64 | 0.045 | 18.26 | no |
| INSTANCE | 1 | 67.77 | 7.38 | 10.17 | 32.79 | 14.38 | -0.03 | 34.11 | — | — | yes |
| INSTANCE | 3 | 65.28 | 7.66 | 9.25 | 38.79 | 20.47 | 0.91 | 40.91 | — | — | no |
| INSTANCE | 5 | 59.85 | 8.35 | 8.91 | 43.83 | 26.61 | 0.82 | 45.05 | — | — | yes |
| STEAD | 1 | 63.54 | 7.87 | 6.07 | — | — | -1.75 | 26.92 | 0.000 | 12.65 | yes |
| STEAD | 3 | 63.28 | 7.90 | 5.44 | — | — | -2.81 | 43.76 | 0.000 | 25.77 | yes |
| STEAD | 5 | 62.71 | 7.97 | 4.96 | — | — | -2.93 | 43.88 | 0.000 | 25.70 | yes |
| Taiwan CWA | 1 | 55.07 | 9.08 | 23.75 | 11.70 | 4.43 | -1.56 | 6.70 | 0.000 | 2.17 | no |
| Taiwan CWA | 3 | 49.19 | 10.17 | 20.47 | 18.20 | 7.02 | -2.02 | 6.53 | 0.000 | 2.05 | no |
| Taiwan CWA | 5 | 47.60 | 10.50 | 19.10 | 20.51 | 8.42 | -2.29 | 7.15 | 0.000 | 1.93 | no |

GEOFON 1 s illustrates the distinction. Moving to the cutoff can remove 76.05% of tree high error. Moving at least 6.57% of the gap would therefore secure a 5% high reduction. Even though the label oracle allows a 17.42% floor, the robust information requirement costs 13.84% of ordinary tree MAE. The supplied clipped B actually makes that error 3.52% worse. A smaller movement chosen from the entire pairing can recover about 2.13% of high MAE. None of those numbers is a confidence limit on future earthquakes.

### What binds

* With global eligibility, nine pilot cells admit the uniform 5% goal in the label-oracle calculation. All three Chile and all three STEAD cells fail it. At those nine feasible cells the required ordinary saving for a robust floor ranges from 11.70% to 43.83%. The **largest** projected ordinary saving anywhere across the six forecasts and 15 pilot cells is 2.95%, and for B it is 0.91%. The upper bound for a given floor and the upper bound for a given average need not coincide for **hypothetical** more informative forecasts.
* Restricting eligibility to the top decile changes which cells are physically reachable. It opens all three STEAD settings but closes all three Taiwan settings and INSTANCE 3 s. Only 8/15 remain possible. Taiwan's available high-error share drops to roughly 6% with this gate. No projected proposal supplies enough aggregate information there or anywhere on the pilot to meet the same 5% target. This is a useful warning against treating the largest predictions as the only candidates for improvement.
* On the four chronological non-earthquake tasks, global eligibility permits **zero** of four uniform targets under the strict set of references even with the oracle. The decile admits two in principle, with no actual projected proposal sufficient on those summaries. The shuffled Beijing diagnostic is the exception where all six proposals suffice under that gate. It reuses the same source and has no standing as a shift test.

## Allow average gains and give the method more information

The normalized saving available from non-high observations alone is $N=E_d[Z]-P_d(J=1)$. Across all 29 cells × six proposals, ordinary saving did not exceed $N$ under either eligibility definition. This leaves the high-signal distribution unidentified given those summaries. Under the assumption of arbitrary compatible pairings the worst average guarantee equals the best uniform floor. This is an identifiability failure. It does not imply that high suggestions were actually poor.

In the final diagnostic we also supplied the projected high mean as a lower bound. The table counts each cell and forecast once against all three references. A row with 90 entries describes six proposals evaluated on the **same** 15 catalogues and times. This does not provide 90 independent tests. The original action here is the upward **projection** of each forecast. It differs from the full archived forecast and the two-sided segment.

| Evaluation | Cases | Aggregate | Direct | Shrink | Affine | Any converter | Perfect high bound only | Full pairing for shrinkage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pilot, any strict high gain | 90 | 14 | 2 | 2 | 14 | 14 | 14 | 78 |
| Pilot, 5% high gain | 90 | 0 | 2 | 2 | 2 | 2 | 2 | 26 |
| Larger earthquake fits, 5% | 36 | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| Chronological, 5% | 24 | 0 | 6 | 6 | 7 | 7 | 9 | 9 |
| Shuffled, 5% | 24 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

* The two pilot 5% successes with the extra summary are projected **A at INSTANCE 1 and 5 s**, where the direct projected action already succeeds. There is no additional win for the general nonlinear rule. None of the B cases reaches the 5% goal. B's two guaranteed gains of any size are both below 0.05%. Even setting the high bound to its maximum while holding the ordinary promise fixed cannot deliver a B success at 5%. Granting perfect information for both quantities would suffice everywhere for the average goal. On the chronological tasks the only extra 5% success over the directly projected action was A on the turbine task, which the affine control also found.
* With full pairing, the best projected shrinkage can reach the 5% goal in **6/15** B cells. Under the original any-size criterion it can clear 12/15. The corresponding unrestricted two-sided segment reaches 8/15 and 15/15. Multiple controls are essential. An apparent gain over an impoverished summary can disappear once the ordinary forecast has access to the same data.
* The [affine sufficiency condition](direction-signal.md) holds in **174 of 174** global forecast–cell comparisons, before splitting by reference. The minimum gap between the affine threshold and the actual saving was greater than 0.002 in normalized units. Both the general and affine problems can be infeasible when a stronger reference demands more saving. Where feasible their computed values differ by less than $3\times10^{-13}$. In this information regime, searching for a more expressive scalar converter lacks a mathematical rationale.

## Numerical and epistemic checks

* The [floor validation](../results/direction/floor_validation.csv) solves four finite linear programs in each of 3,164 configurations for two extremal profiles, a free decision table and a worst pairing. These are repeated configurations on the same 135 small input laws. The largest gap was below $4\times10^{-15}$. The [average check](../results/direction/average_validation.csv) solves another four programs per configuration in 1,050 cases, including 210 perfect-information endpoints. Worst discrepancies were below $4\times10^{-15}$.
* The [additional-mean checks](../results/direction/signal_validation.csv) compare the free, affine and shrinkage rules over 160 cases apiece. They compare dense and envelope formulations and independently optimize the adverse couplings, adding interior signal values. Twenty further two-environment comparisons saw a maximum difference of about 0.172 between the minimum separate optimum and the optimum with a shared rule. This is a constructed example of incompatibility. It is not an earthquake estimate.
* The retrospective program checks every suggested bound against the realized pairing. The frontier computation retains original binary input differences, ratios, plateaus and reference ties in exact arithmetic. The extra-mean programs use floating point with explicit feasibility checks. A margin of $10^{-6}$ in normalized movement separates reported successes from numerical boundaries. Zero ties fail the original strict high comparison. Equality would satisfy the mathematical 5% design target but no numerical boundary is counted as a positive. No 5% call was close to this margin. Each proposed summary-based value was checked with a rational cost calculation and, where necessary, mixed with a feasible action before reporting. A separate zero-slack rule prevents a tiny infeasible move from creating a large apparent gain. The maximum observed violation on applying those rules to the archived data was below $1.2\times10^{-16}$. Recomputing the summaries from original operands left the observed pass counts unchanged.
* These checks concern the implementation and conditional mathematics. They cannot establish novelty, a finite-sample guarantee after reuse, sufficient tail support or transport to another recording system.

The [price table](../results/direction/floor_prices.csv), [projected savings](../results/direction/floor_credits.csv), [eligibility audit](../results/direction/localization.csv) and [additional-mean comparison](../results/direction/signal.csv) retain each cell separately. See the [reproduction guide](direction-reproduce.md) for commands and data boundaries.
