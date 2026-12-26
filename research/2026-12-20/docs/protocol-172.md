# P172. Practical use of the empirical radius and decision-specific variance

21 December 2026, 20:34 UTC. The results known are as in [P170](protocol-170.md). The last original P165 dataset is incomplete. About half of the independent P168 forests have fit. P168 scores have not been generated. This extension does not change any of its comparisons.

## Algorithm

Keep the cumulative accepted correction Z and raw squared observations S of [P170](protocol-170.md). Use units in which the maximum possible norm of a group is one. Also keep a deterministic upper bound V on the sum, through the **previous** group, of conditional squared deviations of observed gains from their model means. At the next group use the measured share

$$
 w=\begin{cases}
  1,&\|Z\|>r(S),\\
  \min(1,\|Z\|\sqrt{\eta/(2V)}),&\text{otherwise}.
 \end{cases}
$$

At V zero the second branch is zero for a zero discrepancy and one otherwise. Use the fixed radius at budget $\eta/2$, with $\eta=1/4$. Update Z by adding $(1-w)(Y_i-H_i)/a$. Increase S and V even when skipping the correction. For a correct model seek simultaneous conditional variance contraction by $\eta$ without any distributional model beyond the fixed means and variance bounds. State separately the stronger assumptions needed when supplying the sharper variance through the geometry of the forecast menu. Calculate separate weights for ordinary and high gains.

For the main rule use the smallest variance upper bound on a **single recording** compatible with the supplied low and high gains and cutoff mass as in [P171](protocol-171.md). Use the sum of weighted standard deviations squared within a group. Use the Euclidean metric on the vector of absolute-loss differences centered across all candidate actions including the reference. Equivalently use the sum of squared pair differences divided by the number of actions. Supply the integrated mean from the model histogram. Combine the estimate back into differences against the reference before selecting the forecast. Let a be the largest across groups of the sum over their records of the record weight times the norm of the centered vector of point forecasts. In the sum representation absorb n into each weight. Give each group its observed weight in A and H. Apply the same orders used by P154 on numerical data or P155 on earthquakes, including all members of each group. Average the estimates over the 16 orders before selecting the forecast.

## Controls

* Repeat the main rule using i) the upper variance from just the group envelope and its supplied mean, ii) the upper variance from the record envelope, probability of a nonzero label mask and mean, iii) the variance under the full histogram. In the last two cases retain the within-group sum of weighted standard deviations. Report how different these variance estimates are and how often they change decisions. Treat the exact histogram version as a control requiring a stronger hypothesis.
* Use the main rule with variance budgets 1/16 and 1, the first order alone, and the main measured shares without the radius override. Compare with a smoothed rule using $\sqrt{\eta}$ times the ratio of the norm of Z to the square root of **S** before the next outcome, clipped to one and using the same conventions at zero. Use no radius for this raw-S control and make no covariance guarantee for it.
* Include P170's hard rule with fixed $\eta=1/4$ and shrinking $\eta=1$. Include a simpler rule with a hard threshold $\sqrt{S}$ without an added allowance. No nominal variance guarantee for the last control. Use a fixed observed share of 1/4 and the P154 plug-in control alongside the observed and integrated full-data means. Also report the fixed half step, P153, P153 with its quarter budget and P145.

## Checks

Verify literal updates, zero variances, repeated actions, rank deficiency, finite laws, nonidentical moments, empty high groups, the variance and reactivation identities, sensitivity to restarting and wrong models, and the sharp variance envelope independently. For controlled studies include a share set by the discrepancy including the current group to check for bias. The dispersion bound for the final measurement applies to fixed contrasts under the null. It does not guarantee lower risk for the selected decision.
