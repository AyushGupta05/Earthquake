# Did measuring conflict fix the proxy?

[Planned decision](protocol-137.md) · [Derivation and sharp counterexample](trim-theory.md) · [Estimator](../experiments/trim_vote.py) · [Reconstruction and evaluation](../experiments/trim_audit.py)

**Recommendation.** Retain the linked calculation as a diagnostic. Its empirical value as a weight is unproven. It changed the Japanese time result, where the tilted forecast alone was still slightly better. It did not change one coefficient in the 60 fits across the strict original comparison, retraining pilots, corrected California source and full-size GEOFON. These fits are repeated analyses of related data. They are not 60 independent generalization tests.

## Decision fixed after seeing a failure

P58 takes a conservative forecast and a separately trained tilted one. It moves from the former to the latter by a fraction determined by a **third** forecast. In Japan the third forecast was often wrong in direction. It nearly vetoed a different forecast which would have helped. This behavior inspired P136 and P137. The [earlier result](japan.md) stays in the record.

Let h be the fraction of absolute movement from the pool toward the distance predictor that was useful on high calibration labels. Both a recorded target and its true distance from each endpoint contribute to h. Compute the [fraction b of paired movement cost that must be set aside for dominance](trim-theory.md). The original fraction was g = h² / (h² + 2(1−h)²). The proposed coefficient is the larger of g and b². The site variant keeps the P66 site correction and also floors the coefficient at c², with c the original calibration graph support. We never remove a test recording. This is a diagnostic on a labelled calibration panel.

The reasoning was that a strongly adverse proxy should have less power to suppress a separately fit decision. If two independent units of movement are drawn from a fractional split, the chance both are in the discarded component is b². The interpolation choice is a hypothesis. The LP establishes no gain in the MAE of the tilted estimator. A simple adverse-sign floor or skipping the proxy altogether could be better.

## What changed

| Comparison | Distinct calibrations | Changed P58 coefficients | Point passes vs three-copy mix | P137 overall | P137 high | P137 with site overall | With site high |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Strict historical](../results/trim_vote/archive) | 25 | 0 | 15/15 | −2.82% | −20.74% | −2.89% | −21.28% |
| [Separate retraining pilots](../results/trim_vote/pilot) | 25 | 0 | 15/15 | −4.33% | −34.70% | −4.63% | −35.19% |
| [Corrected California](../results/verified/trim_vote/archive) | 5 | 0 | 3/3 | −3.38% | −44.00% | −3.40% | −44.00% |
| [Full GEOFON](../results/trim_vote/full) | 5 | 0 | 3/3 | −4.93% | −19.04% | −5.01% | −19.04% |
| [Japanese chronological](../results/trim_vote/time) | 1 | 1 | 3/3 | −20.96% | −33.83% | −21.03% | −33.84% |

Changes are averaged across deadline and catalogue cells, with equal weight. The coefficient is shared across deadlines for a fold. In every row except Japan the site variant also reproduced its original coefficient. Keeping the same predictions while passing cannot demonstrate added value. The tilted endpoint alone beat P137 on both point measures in 14 of 15 pilots, in all three California comparisons and in all three full GEOFON comparisons.

## What the Japanese correction used

The [only calibration panel](../results/trim_vote/time/knet_decisions.csv) had four high sequences. The estimated useful fraction h was 0.042787, leaving g = 0.000998. The normalized positive mean shortfall was 0.914425. Repairing each position on a movement separately required 0.915183. Keeping whole intervals separately at each deadline required 0.927567. Retaining a common fraction across deadlines required **0.971992**. Linking by sequence required 1. The primary P137 decision thus gave 94.48% weight to the tilted forecast. Simply using (1−2h)² as a floor here would give 83.62%.

| Time | P137 change in overall MAE | P137 change in M6+ MAE | M6+ recordings harmed out of 305 | Change with equal M6+ event weights |
|---|---:|---:|---:|---:|
| 1 s | −0.0611 | −0.2066 | 66 | −0.2168 |
| 3 s | −0.0855 | −0.3667 | 19 | −0.3718 |
| 5 s | −0.0929 | −0.4463 | 3 | −0.4490 |

These are absolute magnitude differences against mix. On the same time split, using a floor of one half gave −17.28% and −15.91% on average. The sign-based floor gave −20.43% and −30.59%. The endpoint itself gave −21.09% and −34.85%. [Supervised selection](yardstick.md) improved both averages further. This was an attempt to explain a known failure. The single most favorable comparison cannot establish recovery on future earthquakes.

## Reconstructing and auditing the calculation

Each fold uses its original calibration predictions. Before scoring, the audit recomputes the unrounded pool median, the rounded specialist and the useful fraction. It recovers the stored P58 and P66 forecasts including the learned station shifts and requires agreement within 10⁻⁹. Files ending in **decisions** give the estimated quantities and maxima of numerical residuals. Files ending in **direct** include both versions against all controls and all original reference methods, with exact and tolerance-based change counts.

The initial Mac run gave matrix multiplication warnings on several large sums. We replaced those dense products with explicit summation and repeated 1,200 synthetic cases and the 72 original calibration and score files. No count or pass changed. The largest coefficient difference was below 8 × 10⁻¹⁶. The [change record](../results/audit/corrections.json) preserves the initial implementation.

Run `python -m experiments.trim_audit geofon chile instance stead cwa --scale pilot` after P67. For the strict historical version use `--scale archive` with earlier head and connection outputs. Use `knet --scale time --study ../../tailrisk` for the Japanese split and `geofon --scale full` for the full-size test. The separate California replay uses its own working directory.
