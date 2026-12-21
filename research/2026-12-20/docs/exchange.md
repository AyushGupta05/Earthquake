# Can ordinary earthquakes tell us how to correct rare ones?

[Design before the USGS and rotated Japan scores](https://github.com/AyushGupta05/Earthquake/blob/e40a4696b6df338c2b28705473a333f519b3b3e8/research/2026-12-20/docs/protocol-145.md) · [Risk computation](../experiments/exchange_risk.py) · [Selector](../experiments/exchange_policy.py) · [Evaluation](../experiments/exchange_audit.py)

An earthquake producing a magnitude estimate of 4.9 with a very broad predictive distribution might actually be an M6. A station that usually sees M2 events supplies no direct M6 evidence. Could the **size of its standardized errors** still teach us something about the first station? This is testable without pretending that a second station observed the first earthquake.

Replace a recipient's label by its forecast median plus its forecast scale times a donor's normalized residual. Keep the recipient's waveform, station and forecasts fixed. Estimate gains from the crossed pairs and from the original recordings. A swap can create or remove a large event in this calculation. Substitution is a way to estimate a risk, never a way to increase the number of test earthquakes. All scoring uses the original observations.

The issue is bias. A donor may have a different noise level even after normalization. An overconfident forecast at a nearby site could create a fabricated extreme at a distant site. Treating every donor as valid can be harmful. Ignoring them all can leave us with no information about the high-risk group. Our proposal estimates **how much to rely on the substitution in the comparison of decisions**, including covariance with the original observations. Inference requires no other earthquake and no station network.

## What is established and what we propose

* Heteroscedastic residual substitution is established, including in [contextual stochastic optimization](https://arxiv.org/abs/2101.03139). [Product-form estimation](https://arxiv.org/abs/2102.11575) studies variance reduction when recombination respects independence. [SMOGN](https://proceedings.mlr.press/v74/branco17a.html) creates additional examples for imbalanced regression.
* Unbiased estimation of products using disjoint observations is standard U-statistic theory. See [Wang and Lindsay](https://www3.stat.sinica.edu.tw/sstest/oldpdf/A24n34.pdf). [Combining observational and experimental estimates](https://academic.oup.com/biometrics/article/79/4/2961/7585568) also uses estimated risk to shrink toward a potentially biased estimate. [Minimax adaptation](https://arxiv.org/abs/2109.10522) and [adapting to misspecification](https://onlinelibrary.wiley.com/doi/full/10.3982/ECTA21991) give important warnings about expecting a uniformly good choice.
* The narrow question here concerns **a dependent pair of gain estimates built from the same clusters**, with recomputed tail membership and different numbers of records per cluster. The proposed rule estimates the full risk of a change relative to the observed estimator with a simple sum of incident contributions. The gain and the covariance can both be computed without forming the pair matrix. We use multiple thresholds to choose the amount of borrowing when the extreme threshold itself has no support. We do not have a priority claim for any of the underlying statistical tools or a proof that nobody has combined them this way.

## Target and weights

Let one observation be a whole earthquake sequence. It may contain an arbitrary finite collection of dependent records. The k sequences in the idealized calculation are independent draws from a common distribution. Every record a has weight $w_a$, forecast location $p_a$, scale $d_a>0$, reference $r_a$, trial action $q_a$ and outcome $y_a$. Fix one gain coordinate

$$
g_a(v)=1\{v\ge s\}(|r_a-v|-|q_a-v|).
$$

Use $s=-\infty$ for all records. For $s=T$, the expected sum targets a numerator of high-label improvement. Its sign is the sign of conditional improvement when the denominator is positive. Multiplying this coordinate of every candidate by the same positive number leaves the exact positive-product decision unchanged. This fact would fail for a sum of gains with fixed weights.

Write $A_i=\sum_{a\in i} w_a g_a(y_a)$, $A=k^{-1}\sum_i A_i$, and $\theta=E[A_i]$. Let $u_b=(y_b-p_b)/d_b$. For $i\ne j$ put

$$
D_{ij}=\sum_{a\in i,b\in j}w_aw_b\{g_a(p_a+d_a u_b)-g_a(y_a)\},\qquad D_{ii}=0.
$$

Let $D=\sum_{ij}D_{ij}/k^2$ and $I_i=\sum_j(D_{ij}+D_{ji})/k^2$. If the total weight is k then $A+D$ is a convex average over all recipient–donor pairs, retaining the actual outcome on a within-sequence pairing. We do not need to regard distinct records of one earthquake as independent.

## Risk identity with re-used donors

**Claim.** For k at least three, fixed rules, fixed weight functions and finite second moments, put

$$
C = \frac{1}{k-2}\sum_i (A_i-A)I_i.
$$

For every fixed real $\lambda$,

$$
E[(A+\lambda D-\theta)^2-(A-\theta)^2]
=E[\lambda^2D^2+2\lambda C].
$$

No independence of the forecasting features and the standardized residual is needed. No distributional correctness of any forecast is assumed.

**Proof.** Each ordered pair has $k-2$ independent copies of the observed target among the remaining sequences. Thus an unbiased estimator of $\theta E[D]$ is

$$
\frac{\sum_{i\ne j}D_{ij}(kA-A_i-A_j)}{k^2(k-2)}
=\frac{kAD-\sum_i A_i I_i}{k-2}.
$$

Subtracting this quantity from $AD$ gives $C$, since the incidences sum to $2D$. Expand the squared difference. This also explains why computing covariance over recipient records alone misses a term.

For a finite menu, sum these equalities coordinatewise with predetermined nonnegative weights. The empirical minimizer on [0,1] is $[-\sum c_j C_j/\sum c_jD_j^2]_0^1$ for positive denominator. At a zero denominator the observed squared-change term is zero for every amount. Use zero as a convention. This is a data-driven choice. The displayed identity applies to **each fixed coefficient** and does not make the minimized estimate unbiased.

The experimental rule normalizes panel weights to sum to k, uses the out-of-block gain estimates, estimates one coefficient for the ordinary comparison and one for the five high thresholds, then refits. The normalization can be random. The three blocks share models. The calculation gives a tuning criterion. It does not certify an improvement after these choices, and the historical neural networks can have seen calibration labels. The disjoint retraining exercises are the stronger evidence.

## Why support at exactly T matters

If no label reaches T, all $A_i$ on that coordinate equal zero, so $C=0$ there. Tuning the high-risk coefficient on that level alone must give zero, **even when donors would produce large gains**. This is a consequence of the proposed estimate. It is not evidence for or against the recipients. The sequence of easier thresholds can break that tie. It also introduces an assumption that the tradeoff below T is informative about T. The matched comparisons with true labels alone, only T, fixed half, complete exchange and posterior smoothing isolate these choices.

## Computation

Let $\ell=(\min(r_a,q_a)-p_a)/d_a$, $h=(\max(r_a,q_a)-p_a)/d_a$, $m=|q_a-r_a|$ and $\epsilon=\operatorname{sign}(q_a-r_a)$. At donor coordinate u the contrast before thresholding is

$$
\epsilon \begin{cases}
-m & u<\ell,\\
2d_a u-(q_a+r_a-2p_a) & \ell\le u<h,\\
m & h\le u .
\end{cases}
$$

Intersect these intervals with $u\ge (s-p_a)/d_a$. For each contiguous interval we need only donor weight and first moment, obtained by differencing two prefix sums in residual order. A second ordering by group and integer residual rank supplies the within-group subtraction, including duplicates. The threshold test uses the normalized residual comparison. At machine precision it need not coincide with first reconstructing an outcome and then checking equality at a decimal boundary.

For covariance, multiply the donor weights by the donor group's $A_j-A$ and repeat the global sums. Multiply the first global result on the recipient side by $A_i-A$. Subtract **twice** the centered within-group total since donor and recipient centers then agree. Divide by the same normalizers as in the formulas. Sorting and binary searches take $O(n\log n(1+L+J))$ time for n records, L levels and J decisions. The remaining work takes $O(nLJ)$ time. Auxiliary storage is linear in n for fixed L and J. There is no array of sequence pairs.

[Direct checks](../tests/test_exchange_risk.py) cover 48 random calculations with ties, unequal weights, both signs, and multiple thresholds. A separate enumeration of all 81 size-four samples of three possible cluster types checks the expectation identity, including dependence between errors and locations and different cluster sizes. A [second test](../tests/test_exchange_policy.py) verifies the existing supervised selectors, a no-support case and one-record application.
