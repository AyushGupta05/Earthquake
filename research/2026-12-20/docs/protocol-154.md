# P154. Forecast gain estimation on the same 28 regression tasks

21 December 2026, 18:05 UTC. This follows [P153](protocol-153.md). The 28 tasks are familiar, including P151. We will use that study's original data, oriented predictions, calibration panels, candidates, levels and scoring. No new forest training. For each direction the heterogeneous pool is the supplied law, with a uniform distribution in each bin. All thresholds and ties use [P147](protocol-147.md). Run two separate vector estimators, one for high-label gains with all records in the denominator, and one for ordinary gains. The primary comparison is the average squared high-gain discrepancy at the 95th percentile with 32 calibration groups. Report also ordinary discrepancy, joint wins, direct comparisons, mean errors, 99th percentile, other budgets, high-absent calibration, sensitivity to removing each dataset and how often the procedure moves. Compare with P145, P150, the observed gains and integrated forecast. The same records appear under many conditions.

## Detailed estimator

Let q be the vector of alternatives excluding the original reference action z. For one record let $d=\|q-z\mathbf 1\|_2$, h its integrated gain vector, w the record's positive weight normalized over the panel to sum to one and p the supplied probability of reaching T (one for ordinary gains). Aggregate the centered observed gains times w within every tied-input group i. Use $b=\max_i\sum_{j\in i} w_j(d_j+\|h_j\|_2)$ and $v_i=(\sum_{j\in i}w_j\sqrt{(p_jd_j^2-\|h_j\|_2^2)_+})^2$. This is a bound allowing arbitrary dependence within the group. Generate 16 independent uniform permutations of sorted unique groups in sequence using NumPy's default generator initialized with [154, seed, fold, count, replicate], with the same count and replicate as P151. Average estimates before selecting the action.

Use $\tau=1/n$ for n groups and the smooth weight in P153. Invest half in the norm process, half equally in the following 18 product tests. For a binary record indicator I of supplied probability u and a multiplier c, use the factor $c^I/(1+(c-1)u)$. In each group average factors by w normalized within the group. Multiply those group factors over time, separately for each test. For a supplied continuous CDF F, the ordinary tests use $F(y)\ge .25,.5,.75$. The high tests use $F(y)\ge .99,.999$ and $y\ge T$. Cross the three tests with odds multipliers 1/16, 1/4, 1/2, 2, 4 and 16. Compute the running maximum of the **sum** of wealths with those initial shares. Use log arithmetic. Zero-probability events under the supplied law can still occur in actual samples.

## Controls

Use the same estimates and orders with the norm component alone, a hard switch, the smooth rule with $\tau=1/4$ and $1/\sqrt n$, and the first order alone. As a diagnostic apply the **last** smooth weight, including the last observation, to the full sample. This diagnostic lacks the conditional guarantee. Include the fixed half step, the constant $\sqrt{\tau}$ step and the following estimate of the amount of shrinkage. With $a_i$ the weighted contribution to A and $x_i$ its residual, put $s=\sum x_i$. Estimate the coefficient of H in a blend of A and H by clipping

$$
\frac{n\sum_i (a_i-A/n)^\top(x_i-s/n)}
{(n-1)\|s\|^2}
$$

to the unit interval. Use A for one group or zero denominator. This is a plug-in control for independent equal sampling units, without a guarantee for clusters of unequal weight. Use the same selection algorithm for each estimate. Report if a much simpler choice wins.
