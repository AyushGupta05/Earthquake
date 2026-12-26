# Calibration simulation plan

26 December 2026. Written before running the generated-world experiments. The old [segment study](direction-scope.md) and [block-law calculation](direction-support-plan.md) motivated this design. This is independent synthetic data with known answers, not a new evaluation on earthquakes. Synthetic experiments cannot establish a publication claim by themselves.

## Question

Can a closed test exploiting interval-shaped feasible actions use more of the same evidence than general multiple-testing tools? Does it still lose to good ordering, a split or a test with the right distribution model? Count the chance of approving **any** unsafe setting, the chance of approving at least one good setting, and the fraction of good settings recovered. Score abstentions explicitly. Also compare with the (invalid) unadjusted search and a deliberately bad dependence model.

## Candidate rule

Use the ordered grid 0.01, 0.02, …, 0.99 with uniform weights. A cell is one environment. Every environment requires both strictly smaller overall and strictly smaller high-label MAE than the supplied fixed reference, with one common action. Count equality as a failure for the simulation, a conservative choice for overall error. True success sets of individual requirements are intervals.

For requirement $j$ and action $i$, let $E_{ji}$ be a nonnegative statistic of expectation at most one if that requirement fails. Consider every possible population configuration with a failed prefix, a possibly empty good middle and a failed suffix. A single requirement witnesses the whole failed prefix and another the suffix. For each side, take the smallest sum of $E_{ji}$ over possible witnessing requirements. Reject that configuration when the sum of these two minima is at least the number of failed points divided by 0.05. Exclude every point marked as failed by a configuration not rejected. Use exactly this rule, including when no configuration with any failed points survives. Compare with the same calculation using the minimum evidence at each point **before** summing (an ablation). The proof and efficient algorithm will be reported separately.

## Data

An iid unit contributes a label $Y$, a reference forecast $r$ and a candidate path $q(s)=s$. Only the observable forecast and path are available when making a prediction. A noisy reference is generated jointly with the label. $P(Y=1)=p$, and those are the high units. In the binary design $P(Y=0)=1-p$. In the interior-minimum design $P(Y=0)=0.16$ and the remainder takes value $c$. Conditional on a correct reference set $r=Y$. An incorrect reference gives one for zero, zero for one and $c+1$ for the intermediate value. The probability of reference error is $1-l$ for high units and $[E|u-Y|-p(1-l)]/(1-p)$ for other units. This makes $l$ the lower bound from the high comparison and $u$ the right boundary from overall risk. Compute truth directly by the finite expectation for all settings.

Use the following worlds. Except where specified set $p=0.02$ and use 400, 2,000 and 8,000 independent units per environment (expected high counts 8, 40 and 160). Use independent draws across environments in the multi-environment world. A single draw provides both losses for every action. Simulate 20,000 fresh trials at each configuration with separate deterministic NumPy random streams from root seed 261226. No pilot on these worlds.

| World | $(l,u,c)$ | Reason |
|---|---|---|
| Gap | (0.60, 0.55, binary) | No acceptable action |
| Touch | (0.60, 0.60, binary) | Equality on the boundary |
| Central | (0.40, 0.65, binary) | Favors a sensible prior anchor |
| Right | (0.68, 0.90, binary) | Good interval away from the center |
| Left | (0.08, 0.31, binary) | Reversal of location |
| Thin | (0.55, 0.63, binary) | Small overlap |
| Rare | (0.40, 0.65, binary), $p=0.002$ | Ten times less high support |
| Interior | (0.57, 0.83, 0.72) | Nonmonotone overall loss |
| Four | (0.50, 0.86, 0.67), (0.53, 0.82, 0.72), (0.57, 0.91, 0.79), (0.45, 0.78, 0.62) | Intersect eight requirements |
| Conflict | (0.70, 0.90, 0.78), (0.35, 0.64, 0.55) | Each environment allows a change, no common change |

Include a negative control for the touch world with 2,000 apparent observations built by repeating 200 independent units ten times. Evaluate the full method both on the real 200 units and on the fictitious 2,000. No guarantee is claimed for the latter.

## Shared evidence and controls

Use paired excess $X=|s-Y|-|r-Y|$ and $H X$ where $H=1$ on high outcomes. For overall use the upper bound $U(s)=\max(s,1-s)$ since labels are in $[0,1]$. For the high numerator use $U(s)=1-s$. Products of $1-\lambda X/U$ (with $HX$ in the high comparison) use the same equally weighted mixture over $\lambda\in\{0.02,0.05,0.10,0.20,0.40,0.65,0.85,0.95\}$. Compute in log space and cap terminal evidence above every decision threshold. All matched tests use this same mixture. With independent draws, the expectation of each product is at most one for a nonnegative population mean. These are fixed sample comparisons.

1. Compare unadjusted search, equal-weight Bonferroni over actions, unrestricted closed testing with arithmetic-mean evidence and the interval-only ablation. Take the minimum over requirements for a fixed action before testing. A fixed point intersection–union test needs no correction for the number of requirements.
2. Run fixed sequence from 0.50, then alternate left and right in increasing distance, left first. Stop at the first failure. Also try two separate outward fixed sequences starting at 0.50 with half the error on each branch.
3. Use 30% of each calibration sample for ordering. Rank by that split's weakest log evidence at each point and use a fixed sequence on the remaining 70%, breaking ties by increasing index. Also test the single best point only. These are transparent learn-then-test controls. They do not reproduce the full specialized algorithms from other papers.
4. On binary worlds, include a shape-informed control giving half the error to each endpoint. Use ordered testing from small to large for overall and large to small for high, retaining their intersection. It has extra knowledge of the population directions. Include a distribution-specific control in all worlds using **known label proportions**, the stated conditional reference error model and simultaneous exact one-sided Clopper–Pearson lower limits on the two error probabilities per environment, using equal allocation across the limits. It is a benchmark with additional information.
5. Fill between extreme passing points for every rule where appropriate because the true good region is an interval. Report the unadjusted rule separately. Check matched closed tests against a literal enumeration on small grids. Check known expectations, empty sets, boundaries, independent random streams and the simulated error of valid procedures. Report Monte Carlo uncertainty and any anomalies.

## Decision rule

The new test should contain the unrestricted arithmetic-mean closed test in every trial. Any violation or any unexplained error clearly above the limit in a valid world blocks the claim. Examine simultaneous variability across the planned configurations. A useful empirical advantage requires at least a five percentage point increase in the probability of certifying a true action over **the best applicable matched control** in at least two of the nonempty worlds at a stated sample size. Include the ordered control wherever its assumptions apply. Keep the ablation and the known-proportions control visible separately. These are screening criteria for another study, not publication thresholds. Report losses and ties. No method selection by the highest simulated cell.
