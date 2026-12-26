# P153. Use earlier evidence to decide how much of each new error to keep

21 December 2026, 18:05 UTC. The 28-task comparison of P150, its initial earthquake tests and the Japan rotation are known. The uncapped USGS and full Chile fits are incomplete. This proposal leaves earlier tests unchanged.

## Motivation and target

[P150](menu-covariance.md) aims to exploit the independence of a recipient and a standardized donor. That assumption can be hard to justify. It also used randomly sampled representatives to handle multiple records of one event. [The first tests](gain-results.md) suggest using a supplied predictive distribution directly. We want to estimate gains relative to a baseline forecast, for a vector of actions, for every fixed linear combination simultaneously. Exploit a well specified predictive distribution. Allow independent groups of arbitrarily dependent observations with given marginals. Seek the sharp worst case cost when the supplied distributions are wrong. Use every record, no synthetic pairing and no knowledge of the within-group joint law.

## Candidate

Condition on a fixed design. Write H for the vector integrated over the given marginal laws. Let $X_i$ be the vector of observed gains in independent group i minus its integrated value, with weights included. Let $A=H+\sum_i X_i$ be the direct estimate. Use a nonnegative test supermartingale E initially equal to one under the supplied laws. With $M_j=\max_{0\le k\le j}E_k$ and a variance budget $\tau\in(0,1]$, output

$$
T=H+\sum_{i=1}^n \min\{1,\tau M_{i-1}/2\}\,X_i .
$$

Grant a group the weight determined **before** seeing that group. Also consider a switch at $M_{i-1}\ge 1/\tau$. Average several group orders independent of outcomes. Seek exact conditional unbiasedness under the supplied model and a simultaneous covariance bound of $\tau$ times that of A, even when the true covariance is singular or unknown.

Give at least half the initial wealth to a hyperbolic cosine process for the Euclidean norm of the partial sums, divided by the exponential of a Bernstein variance penalty. Let b bound every group increment in norm, $v_i$ bound its conditional second moment under the supplied law, $V=\sum_i v_i$, $x=\log(8/\tau)$ and $\lambda=1/(\sqrt{V/(2x)}+b/3)$. Use penalty $\lambda^2\sum_{i\le j}v_i/[2(1-\lambda b/3)]$. If V is zero, use A. Seek a pathwise bound on the distance to A by summation by parts. For gains of norm at most a with second moment at most $a^2\pi$ in both actual and supplied laws, test the proposed dimension-independent leading constant $2r$ in units of $a^2\pi\log n/n$ at $\tau=n^{-r}$. Distinguish sampling guarantees from statements about actions chosen on the data.

## Falsification

Check the process against literal updates, the covariance against complete enumeration with correlated group members, rank deficiency, permutations and misspecification. Include an example where reusing a group's own evidence introduces bias. Compare to the observed and integrated estimates, a fixed step, a full-sample test, a hard switch and estimated shrinkage on signed rare and common bounded variables. Check nonzero activation, shifts around the predicted boundary, a zero variance case, large values of the log wealth and the distance bound. Compare against the closest prior approaches before making a priority claim.
