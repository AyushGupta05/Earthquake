# P184. Test the proposed minimum evidence thresholds on regression tasks

21 December 2026, 22:16 UTC. I know all [P178](leave-results.md) and [P180](ctr-transfer.md) results and the [P183](switch.md) algebra and numerical checks. These tests reuse all 28 and 25 inputs. Treat them as exploratory and interpret the two panels separately.

## Primary estimator

Use [P178's exact test bank](protocol-178.md) and menu. Assign **equal fractions of a total quarter covariance budget to the tests**. Use the P183 optimal positive-floor response on each product computed from all other groups. Combine using the Euclidean norm and clip at one. Use this one measured share for all candidate gains within an endpoint on the current group. Sum the group estimates using the same record masses as before. The two endpoints can differ. With a single group, use the square root of the total budget as a fixed measured share. The mathematical comparison is among single-product switch rules. Allocation and aggregation need separate empirical evaluation.

## Controls

* Use a zero floor at the same budgets. At the number of tests used, each share in the budget is small enough to use the square root rule with zero floor. This equals the finite-k mixture correction of P183. Also keep the weights at the values obtained at product one. Use the largest test response in place of the norm. Test budgets 1/16 and 1 for the norm. Use P175 with exponent one quarter at budget one quarter. Include the P177 rule at a quarter budget, using $17/8$.
* Use P153's auxiliary tests at three levels and six odds per level, with the same positive-floor combination as above. These need a correct continuous conditional CDF for the probability integral transform. The menu bank uses the individual normalized gain and mask moments only.
* Use the uncorrected mixture of tests in a single P183 calibrated response at budget one quarter. Also include current observations in their own weight using all n factors and calibrating at k=n. These are invalid as general methods under our covariance constraint.
* Include [P182](power-recovery.md) at $a=1/2,3/4,1,3/2$, $\eta=1/4$, with P178's common residual bound. Compare smooth alone and guard alone at one. The order of the exponents controls how much confidence the procedure puts in the model as the information increases.
* Retain measured and integrated gains, P145, fixed half, fixed quarter, fixed $1/\sqrt n$, P153 and its quarter budget, and P172. Reconcile all overlapping scores with earlier runs. Include net and absolute changes in the chosen actions, and the fraction of weights equal to one.

## Tests

Primary measurement is the mean squared discrepancy between predicted and held-out **high-label gains on all ordered pairs**, at 32 calibration groups and the training 95th percentile in both directions. Reuse the previous forests, seeds, calibration samples, held-out folds, scores and averaging exactly. Preserve ties including transformed labels, deduplicated inputs and the two repeats. Report absence of high calibration labels, both 95th and 99th percentiles, budgets 32, 128 and full, all forecast errors, joint wins, strict losses, ties and passes on both repeats.

The main comparison for incremental value of the floor is against the zero-floor rule on identical inputs. Compare separately against the constant neutral response, fixed quarter measured, direct observations, integration, P175, P177, P172 and P153 quarter. For an improvement on both panels require lower average high pair MSE on **each**, including after removing any one dataset. To claim that decisions improved, require nonincreasing ordinary and strictly lower high MAE against the same control in both panels. Include forecast comparisons with the first forest separately. Test these conclusions under family weighting. Keep a weaker outcome as such. A useful estimator may have higher pair MSE or lose to a constant. The new study does not replace an earlier primary test.
