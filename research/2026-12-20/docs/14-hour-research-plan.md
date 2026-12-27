# A 14-hour decision on rare-target regression

**Frozen 26 December 2026 before the new calculations.** The decision is whether to invest in one correction method, pursue a narrower theory paper, or close this direction. The [longer research plan](direction-plan.md) supplies the background.

## Clock and scope

| Milestone | India time (IST) | UTC |
|---|---|---|
| Start | 26 Dec 15:12 | 26 Dec 09:42 |
| End experiments, hour 12 | 27 Dec 03:12 | 26 Dec 21:42 |
| Report and stop, hour 14 | 27 Dec 05:12 | 26 Dec 23:42 |
| Absolute limit if approved, hour 18 | 27 Dec 09:12 | 27 Dec 03:42 |

* Use elapsed time. Setup, downtime, restarts, review and writing count. A pause stops work and never resets the deadline. The disk cleanup preceded this clock. These are maximum budgets. Advance immediately when a check is finished. Record any blocked or skipped stage.
* Use the existing Mac CPU and saved predictions. No GPU, cloud spending, new data downloads or opening reserved outcomes. Keep scratch files under 5 GB. Protect source data, checkpoints, per-record predictions, metadata, split assignments and existing results.
* One candidate, one fixed control panel and one theory fallback. No second model search, different thresholds, extra seeds or new datasets in response to an unfavorable result. Stop early if no route survives. At hour 12 stop experiments. At hour 14 deliver the decision and stop all jobs, even if incomplete.

## What would count as success?

Keep the original single-station task at 1, 3 and 5 seconds after the P pick. Use GEOFON ≥7, Northern Chile ≥6, INSTANCE ≥5, STEAD ≥5 and Taiwan CWA ≥5. In each of these 15 cases score the same records against CatBoost MAE and the original neural mixture and pool. Tail means true high labels. Average absolute errors over the original recording frequencies. Check unrounded signs.

* **Original pass.** Overall MAE is no higher and tail MAE is strictly lower than every reference in the same case. A fallback that ties the tree cannot win.
* **Material pass.** Also require at least 5% relative improvement over the lowest reference tail MAE. This is the spending rule for this run. The original target remains all 15 original passes.
* **Universal claim.** Require 15/15 original passes, no failed planned group deletion, independent confirmation and transfer to at least three unrelated fresh tasks. Existing catalogues and the four reused UCI tasks are development checks. No outcome of this sprint alone establishes a universal claim.

## Frozen protocol

Use only the earthquake pilot and chronological tasks already scored in the [decision study](decision-report.md). The starting revision is [2247306](https://github.com/AyushGupta05/Earthquake/commit/2247306051eb106d134292e923423b0f67870ac6). Neither a new partition nor an independent implementation makes these populations fresh. Verify the old split, forecast and label fingerprints before new comparisons. The chronological tasks are online news popularity, metro traffic, gas turbine emissions and Beijing air quality. Treat each as one task in its native units. For them, use the historical individual forest and equal forest pool in place of the neural ones.

### One candidate and two different questions

Let $b$ be the expanded CatBoost MAE prediction, $a$ the frozen B (P274) prediction, and $w=a-b$. Predict
$$
b+s_+\max(w,0)+s_-\min(w,0),\qquad 0\le s_+,s_-\le1.
$$
The two fractions are learned separately for each case and each calibration half. Keep the amount of disagreement. Do not use the true label or the high indicator when issuing a prediction.

1. **Is there room?** On the complete reused case, give each family the best possible fractions after seeing every label. Minimize the sum of high-label absolute errors subject to an overall loss sum no larger than the smallest reference sum. The two minimum reference sums may come from different methods. Record an infeasible cap separately. Compare the continuous common fraction with the continuous two-fraction family. Invert the constraint as a diagnostic to price the least ordinary loss needed for the 5% high target. A hindsight result can rule out this family for a case with one pair of coefficients. It cannot certify generalization or rule out all input-dependent or fold-dependent rules.
2. **Can it be learned?** Only if the ceiling gate below passes, fit on the designated calibration half. Use $G=(0,.01,.025,.05,.10,.20,.40,.60,.80,1)$. Measure the two loss sums, relative to $b$, on each sign branch separately at the nine nonzero fractions. At zero both changes vanish. Use straight lines between knots. Add the two interpolated changes to the two baseline sums. Their convexity makes each interpolation an upper bound on that calibration loss. Minimize the interpolated high sum under the ordinary calibration cap. This protection is in-sample only. Score the chosen fractions directly on held-out records.

### Comparisons and accounting

Report the three references, unmodified B, and the historical fixed step $b+0.05w$ on exactly the same evaluation rows. The 0.05 step is a development example. It is unrelated to a 5% error reduction. Use this fixed order for fitted controls.

1. **Common fraction.** Interpolate both losses for $b+s w$ on $G$ plus the midpoint of each consecutive pair.
2. **Clipped upward fraction.** Same interpolation for $b+s\min(\max(w,0),\max(T-b,0))$ with the original high threshold $T$.
3. **Affine calibration.** Let $m$ be the calibration median of $b$, $d$ the calibration mean of $|w|$. Evaluate all 18 points $b+c(b-m)+j d$ for $c\in\{-.10,0,.10\}$ and $j\in\{-.5,-.1,0,.1,.5,1\}$. Use the same fitted constants on the scoring half.
4. **Direct paired menu.** Evaluate the nine nonzero diagonal pairs in $G^2$ and the nine additional pairs $(.025,0),(.05,0),(.10,0),(.40,0),(1,0),(0,.05),(0,.40),(.10,.05),(.40,.10)$. Choose only among those pairs.
5. **Full paired grid.** As a stronger check, search all 100 pairs in $G^2$ without interpolation. Disjoint signs allow exact reconstruction of these 100 calibration losses from the same 18 pairs of measurements as the candidate. Compare with direct losses to check the reconstruction. Count this as an ordinary fitted control.

All rules may use the same records, reference sums and calibration predictions. The candidate and each fitted control need at most 18 pairs of additional loss sums, or 36 binary64 values (288 bytes) per calibration split. The affine rule also needs its two prediction-only constants, available to all. Report actual counts and computational work separately. This accounting is about access to summaries. It is neither a privacy bound nor an argument for novelty. Any equivalent direct implementation gets equal credit.

For fitting only, use an overall cap of $(1-10^{-10})$ times the smallest calibration overall sum. Require an estimated high loss no larger than $(0.95-10^{-10})$ times the smallest high sum. Minimize high loss among eligible choices, then overall loss, then increasing coefficients in the order written. Apply no additional penalty. If no eligible action exists, any required denominator is zero, or the calibration half is empty, issue $b$. Record fallback separately. The unchanged tree may still miss another reference. No fitting tolerance applies at evaluation. Use unrounded paired sums and compare $20H\le19H_{\rm ref}$ for the material criterion. Resolve borderline signs using exact arithmetic or mark them unresolved.

### Independent checks

Check the analytic optimum against a separate linear program on small inputs, including ties, an absent direction, zero movement, flat minima, a fractional boundary, opposite directions and an infeasible cap. On the real panel verify the achieved objective, constraints and an optimality witness or independent numerical optimum. Check the single-fraction historical result before relying on new numbers. Count a calibration rule as improving a case only after aggregating all held-out predictions for that case. Record ordinary harm if the issued overall MAE exceeds any reference. For each deletion recompute both numerators and denominators against each retained reference, with predictions held fixed. Report misses and false positives at the original threshold. A deletion with no high labels cannot support robustness. Hindsight deletions describe sensitivity only.

The only theory fallback tests the [measurement claims](direction-measurements.md). Check exact adaptive linear queries separately from noisy samples, randomized measurements and arbitrary messages. Verify the central transcript, the two-law obstruction, the edge case with two groups, and whether the promised order actually saves any information once checked. Look for a documented restricted-access setting and a reduction to known results. With no defensible distinction, recommend stopping the methods claim.

## Schedule and exits

| Elapsed hours | Work and required output | Decision at the cutoff |
|---|---|---|
| 0–1 | Freeze one dated protocol. Verify prediction hashes, all 15 cases, four time tasks and sequence assignments. Reconcile the original B result of 4/15 against CatBoost. | If inputs cannot be verified, mark the empirical route blocked. Never silently drop a case. |
| 1–3 | Check the proposed [measurement argument](direction-measurements.md) against [prior work](direction-prior.md). Write the closest theorem, assumptions, distinguishing conclusion and one realistic reason paired outcomes would be unavailable. | Drop any theory claim already covered or lacking a real use case. A missing paper leaves priority unresolved. |
| 3–5 | With all old outcomes visible, compute a separate best-case ceiling for each case. Verify it against a second optimizer on small examples. Reproduce the signed single-fraction ceiling of 8/15 material passes. | Continue fitting only if the new ceiling preserves all 15 original passes and reaches at least 10/15 material passes. Otherwise take the theory route. |
| 5–8 | Fit the two fractions and locked controls under the grouped protocol. Score the primary partition once. Record overall harms, gains and abstentions. | Continue only with at least two more material passes than the best fitted control, no fewer original passes and no more cases with worse overall MAE than that control. Ties favor the control. |
| 8–10 | Run the nine predeclared partition checks and four chronological UCI tasks. Report each task separately. | Require a positive median count advantage across all ten partitions, no fewer chronological original passes than the best fitted control and at least one chronological win. Otherwise close the practical route. |
| 10–12 | Independently recompute the two MAEs, omit one sequence at a time with predictions fixed, check ties, sparse high support, threshold misses and false positives. Review and test any new code. | At least two of the additional material wins must remain material after every eligible deletion. Unresolved errors or missing high support cannot count as stable. Stop all experiments at hour 12. |
| 12–14 | Write the decision, audit changed files, stop processes and record final disk use. | Deliver by hour 14 even on a failed or incomplete run. No time borrowing from this block. |

For a unique comparator at the primary gate, rank fitted controls by material passes, then original passes, then fewer overall harms, then the fixed order above. Count additional wins only where that comparator missed the material goal. For sensitivity and transfer compare counts with the strongest fitted control on each respective panel. The median is over ten paired differences, each relative to the strongest fitted control on that partition. For the chronological gate a win is one original pass against all three references. Failure at any gate ends the remaining conditional experiments. These rules govern spending and do not give a statistical guarantee.

Use the [existing grouped protocol](direction-transfer-plan.md) and [single-sequence exception](direction-transfer-addendum.md). Keep all stations and deadlines of a sequence together within its held-out fold. Swap calibration and scoring halves and score each record once. Use partition zero as primary. Never borrow labels across folds when support is missing. For each previously scored time period, fit on its earlier half of blocks and score its later half. Missing calibration support means retain the tree. Missing evaluation support means inconclusive.

## If the method fails

1. **No room even with perfect hindsight.** Close this predictor family. Identify the binding cases and how much ordinary accuracy or new information would be needed. A different waveform representation is a separate future proposal.
2. **Hindsight works but the fitted rule fails.** Separate estimation error, sparse independent high events and changes across environments. Use existing runs only. No new selector.
3. **Theory fallback.** Use only the remaining pre-hour-12 time, capped at three hours. Recheck the two indistinguishable populations, the two-group edge case, the claimed lower bound and a matching construction. Try to reduce the claim to the nearest existing theorem. Deliver a restricted draft only if the proof, distinct claim and concrete use case survive. Otherwise document the negative result and finish early. The fallback clock begins once the practical route fails. It covers all additional theory work.
4. **Infrastructure failure.** Allow one repair of at most 30 minutes inside the current block. Record the failed check. Never switch to an easier split or count a missing result as a loss or win.

## Extension beyond 14 hours

**Default extension is zero.** A single additional block of up to four hours is eligible only after the hour-14 report and explicit approval. The original hour 18 remains the absolute stop. No restart, rolling extension, unattended relaunch or second extension.

* **Empirical route.** All empirical gates above pass, and one named outstanding check could reverse the recommendation. Use at most three hours for that single independent replay or verification and the final hour for a revised verdict. No retuning.
* **Theory route.** If the empirical route is closed, the example and bounds have been reproduced, a use case is documented and exactly one specific proof or prior-art question remains. State the proposition and the result that would refute it. Use at most three hours to settle it and one hour to report. Unresolved means no novelty claim.
* Neither ground includes a near miss, slow training, an interesting new idea or a desire for more runs. If no decisive check is available, end at or before hour 14.

## Required handoff

One verdict of **advance to fresh evaluation**, **theory only**, **stop**, or **blocked**. Include the 15-row comparison with absolute errors and paired changes, all control scores, time-task results, support and deletion failures, proof objections, test and review status, elapsed time and unfinished work. Mark unrun sections explicitly. Name at most one future experiment and what would make it worth doing. It requires a separate decision.
