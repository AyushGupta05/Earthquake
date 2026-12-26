# P170. Reopen the correction when more signal arrives

21 December 2026, 20:32 UTC. The P156 pilots, P153 controls on later datasets and P164 GEOFON pilot are known. The 28-dataset P165 scores, later P166 pilots and uncapped USGS tests are pending. The P168 forests are fitting. Keep those independent comparisons fixed.

## A weaker hypothesis

For independent groups i, let $Y_i$ denote a bounded **vector of gains** from one whole group. Compare the average $A$ with expected-gain vectors $H_i$. Condition on just the supplied summaries and any fixed design. Require $E[Y_i]=H_i$ under a reference hypothesis. A full model for all outcomes and station-wise calibration given all other stations are not required. Allow arbitrary conditional covariance. Both vectors have norm at most a, fixed under this conditioning. Let $m=\sum_i E\|Y_i/a\|^2$ refer to the actual experiment. It need not be known. Consider both a fixed fraction of the observed covariance and a more ambitious fraction that shrinks as $1/(1+m)$.

## Proposed estimator

Normalize vectors by a and traverse the groups in a uniformly random order independent of the observations. Begin at $Z=0,S=0$. If the current $\|Z\|$ is at most a radius r(S), add $(Y_i-H_i)/a$ to Z. Otherwise skip the update. **Always** add $\|Y_i/a\|^2$ to S after deciding. This lets a frozen correction resume when more nonzero measurements become available. Return $A-aZ/n$. Average several orders if desired. Use zero for a zero envelope.

For the shrinking version, with $0<\eta\le1$, put

$$
 h(v)=\log(12/\eta)+\log(1+v)+2\log(1+\log(1+v)).
$$

For the fixed version use $h(v)=\log(3/\eta)$. Let $U(s)$ be the largest $v\in[0,n]$ with $v-\sqrt{2v h(v)}\le s$, and set $r(s)=\sqrt{2U(s)h(U(s))}+2h(U(s))/3$.

1. Seek conditional unbiasedness and covariance no larger than $\eta/(1+m)$ times the unknown measurement covariance for every fixed contrast simultaneously in the shrinking case. Test whether randomizing order is essential. For the fixed version seek factor $\eta$ even with an arbitrary fixed order. Allow different distributions, ties and singular covariance. Extend to random supplied vectors with independent pairs under conditional mean calibration.
2. Seek deterministic movement at most $a(r(S_n)+2)/n$ at **any** supplied vectors even under arbitrary dependence. For independent observations and $m\to\infty$ seek a matching worst-case constant two in squared risk at scale $a^2m\log m/n^2$ for the shrinking rule with fixed $\eta$. Do not use a deterministic upper bound on the model's frequency of high cases to get this result. Also allow a shrinking externally supplied budget. Compare to ignoring the original labels, to an estimated disagreement variance and to [P153](predictable.md), [P156](paired-oracle.md) and [P164](excess.md).
3. Examine softer rules for which the probability of departing from the full correction can be nonzero even when the guard has not fired. Require an explicit conditional guarantee wherever one is claimed. Study practical radii with no such claim as controls. Check the claims in finite laws, by literal permutation and with heterogeneous scales. Compare activation, bias and risk with incorrect supplied magnitudes and frequencies, and cases with only a few large observations.
4. Seek a computationally practical version in which only the mean gain vectors are supplied. Assess the added value of more information in a forecast distribution separately. The original protocol claims no guarantee for estimates after searching among fits, for dependent sequences, or for point predictions on new datasets.
