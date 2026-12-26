# Can the evidence switch meet the exact price?

[Theorems](switch.md) · [Questions](protocol-183.md) · [Implementation](../experiments/evidence_switch.py) · [Verification code](../experiments/switch_checks.py)

**The exact examples attain the two variance limits.** In the lower-bound construction all other groups must succeed to switch completely. Each measurement is itself one of the trials. This makes the covariance between weighted observations count in the final estimate.

For a quarter budget and 32 observations the minimum switch level is 11.7704. Even at evidence zero the measured fraction is .1804. At evidence one it is .4193. Only the other 31 observations can enter the evidence used to weight each observation. The 32 products are dependent. An observed share of .4193 at evidence one does not mean the final gain estimate is a fixed blend of that size.

## Independent checks

* [112 binary examples](../results/switch_checks/sharp.csv). Sum the actual squared estimation error over every possible count of successes among k+1 observations, using separate weights on successes and failures. The largest absolute difference between the resulting variance ratio and the requested budget was $9.58\times10^{-14}$ or less. For every zero-floor case, a power half the critical one exceeded the budget on a nearby example.
* [2,560 finite systems](../results/switch_checks/finite.csv). Enumerate all bit assignments on one to eight independent groups with different probabilities. These include zero factors, identical observed and alternative probabilities, and individual expectations below one. Direct sums of second moments and conditional variances never exceeded the budget. Their highest fraction of the budget was .999975 for the free floor and .999424 for the zero floor, rounded.
* [126 vector examples](../results/switch_checks/vector.csv). The three measurement coordinates are linearly dependent. The factors include contradictory and duplicated tests. The largest absolute bias norm was below $10^{-16}$. Every minimum eigenvalue of the covariance allowance minus observed covariance was above $-5\times10^{-16}$. The highest observed trace ratio was .15631, below the specified .25, for the clipped Euclidean norm of separately calibrated positive-floor responses.
* [64 mixtures](../results/switch_checks/union.csv). At k=13 and log threshold three, the shared test collection produced an actual variance ratio of .2116 when applying the zero-floor square-root rule to the mixture. The single-product allowance was .1832. At k=257 the ratio rose to 3.2486, over three times the variance of the measured average alone. These examples use a closed form by count. The large test collections are implicit. The corresponding rule with a positive floor also failed, reaching 2.4850 against an allowance of .1782. The unit test explicitly forms the six-bit collection and verifies its values after every deletion.

All calculations here use floating point. The examples support the derivation and guard against implementation errors. They do not exhaust the class of independent laws. The overlap of weights also matters when using test factors that have conditional mean one but consult earlier observations. The last-bit construction in [section 5](switch.md#5-what-averaging-evidence-can-cost) explains how a valid sequential test can lose the covariance bound.

## Minimal example

With m independent groups, arrange measurements and means in matching m by d arrays and the nonnegative factors in an m by J array. Use the same group order for all three arrays. The public function returns an average. Multiply by m for a sum. With J columns the default assigns equal shares of the budget to the J tests.

~~~python
from experiments.evidence_switch import calibrate, estimate
import numpy as np

rule = calibrate(k=31, eta=.25)
print(np.exp(rule.threshold), rule.floor, rule(0.))   # argument is log evidence
mean, shares = estimate(measurements, model_means, test_factors, eta=.25)
~~~

The first three inputs to the last line are user data, subject to the [assumptions](switch.md#1-setup-and-solution). For complete runnable examples use

~~~sh
python -m experiments.switch_checks
python -m unittest discover -s tests -p test_evidence_switch.py
~~~

The [regression](protocol-184.md) and [earthquake](protocol-185.md) experiments ask a separate question about what happens to the predictions after optimization.
