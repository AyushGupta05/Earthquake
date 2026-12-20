# Protecting an ordered forecast against changes in group weights

[Experiment](protocol-19.md) · [ratio solver and prediction](../experiments/coverage_tilt.py) · [evaluation](../experiments/tilt_audit.py) · [independent checks](../tests/test_coverage_tilt.py)

## One common change of measure

The reference model has been trained on **records**. At prediction time we see one waveform. We do not know how many stations will eventually report the same event. How should we use the model if we want improvements to survive different conventions for counting events?

Write \(p_j(x)\) for estimated probabilities for an ordered label \(j=1,\ldots,K\). Suppose a record's eventual cluster size \(N\) has conditional probabilities \(B_{jn}\) given label \(j\). The derivation assumes that these probabilities remain valid conditional on \(X=x\). One can also condition the whole construction on a fixed available stratum. Estimating them marginally over waveforms in each label bin, as here, is a strong approximation. Within a label bin we assume the size law is constant, and keep the old uniform-within-bin convention.

For any positive cluster weight profile \(w\), the target posterior is the original distribution multiplied by
\[
 m_j(w)=\sum_n B_{jn} w_n
\]
and then normalized. Denote this by \(p\star m\). This changes the denominator and the numerator. Symbol \(\star\) always includes normalization. We use the profiles from [P14](exposure-policy.md), containing both equal records and equal events. The next two results apply to **any** nonempty set of strictly positive multipliers with bounded ratios. Assume it contains the all-ones vector.

## Result 1. The least pessimistic fixed tilt

Find a single vector \(u\) such that \(p\star u\) has CDF at least as high as **every** \(p\star m(w)\), for **every** original probability vector \(p\). The vector need not be an attainable weighting. Define
\[
 R_{ij}=\sup_w m_i(w)/m_j(w),\quad i<j .
\]
This requirement holds exactly when \(u_i/u_j\ge R_{ij}\) for all \(i<j\). Necessity follows by taking an input law supported on just \(i,j\). For sufficiency fix a cut \(c\), multiply through by the two denominators and sum the nonnegative terms
\(p_i p_j (u_i m_j-u_j m_i)\) over \(i\le c<j\). The same CDF inequality holds throughout uniform bins by interpolation.

Since \(R_{ij}\le R_{ik}R_{kj}\) whenever \(i<k<j\), it suffices to enforce consecutive constraints. Set
\[
 u_K=1,\qquad u_i=\prod_{k=i}^{K-1} R_{k,k+1}.
\]
Every other valid tilt has at least these adjacent ratios, so it makes the CDF at least as high for every base distribution. This identifies a simultaneous least pessimistic member of the class of **fixed tilts**, unique after normalizing \(u_K=1\). It does not assert that \(p\star u\) is the sharp upper CDF for a *particular* base law.

## Result 2. What is lost by using one vector?

For this common cover put \(L=(u_1/u_K)/R_{1K}\ge1\). Its largest excess over an adaptive upper CDF, across base laws and cuts, is exactly
\[
 \sup_{p,c}\big\{F_{p\star u}(c)-\sup_w F_{p\star m(w)}(c)\big\}
 = \frac{\sqrt L-1}{\sqrt L+1}.
\]
For the proof let \(Q=p\star u\). For every \(w\), the relative weights \(v_i=m_i(w)/u_i\) are increasing. At a cut with lower mass \(q\) under \(Q\), the reweighted lower mass is at least \(q/[q+(1-q)v_K/v_1]\). Concentrating \(Q\) at the first and last labels attains equality for all \(w\) simultaneously. The smallest possible ratio \(v_K/v_1\) is \(L\), using an infimum if necessary. Optimize the resulting difference over \(q\). The maximizing mass is \(\sqrt L/(1+\sqrt L)\). The gap is zero when one extreme profile realizes every adjacent ratio in common. It can be large if the most adverse profile changes between adjacent labels.

A second identity permits limited undercoverage. For arbitrary \(v_i=\log u_i\) the largest possible one-sided **shortfall** from any shifted CDF is
\[
 \tanh\left(\tfrac14 \max_{i<j}[\log R_{ij}-v_i+v_j]_+\right).
\]
At each cut the ratio of reweighted lower-to-upper odds is bounded by the largest pairwise multiplier ratio across the cut. Optimizing over the initial odds gives the stated expression, and the corresponding two-point law attains it in the limit. Thus with an allowance \(\epsilon\) and a nonincreasing tilt the componentwise smallest anchored log weights can be computed by the backward pass
\[
 v_K=0,\quad
 v_i=\max\left(v_{i+1},\max_{j>i}\{\log R_{ij}-4\operatorname{atanh}(\epsilon)+v_j\}\right).
\]
The inequalities are just the necessary pair bound and monotonicity, so induction proves componentwise minimality. With an allowance this does not order the resulting CDF against every alternative feasible CDF. P19 uses zero allowance. The relaxed control assigns 0.02 out of the total 0.06 discrepancy to this approximation.

## Computing the entries

For an empirical matrix \(B\), maximize the signed numerator \((B_i-\lambda B_j)w\) with the [one-pass support function](../experiments/exposure_policy.py). The ratio at the maximizing profile gives the next lower iterate, starting at one. The support value divided by \(B_j (n_{\min}/n)\) is an upper bound on the remaining absolute error because every denominator is at least this large. The solver checks this bound and fails on nonconvergence. This is fractional programming using a special linear oracle. After fitting, one common vector of length \(K\) suffices at inference.

## From the CDF to a point estimate

Use the calibrated histogram from [P15](probe.md) and multiply by the common tilt. Let \(U(t)=\min(1,F_{p\star u}(t)+0.06)\). If the actual CDF under each admissible profile is at most \(U\), then
\[
 C(a)=\int_r^a(2U(t)-1)\,dt
\]
upper bounds the expected loss increase for every such profile, at every input and every upward move. Choose the largest protected point retaining half the modeled improvement at the minimum of \(C\), or keep \(r\) if there is no gain. This is the [original projection](../experiments/projection.py) with the tighter alert cap. Reweighting affects the test input distribution too. A conditional nonincrease valid on every input would carry over under integration. A fitted model need not satisfy these assumptions. Individual high-label protection follows purely from the direction and ceiling, regardless of the estimated matrix.

## Limitations and prior work

The algebra of posterior multiplication belongs to the established literature on [label shift](https://proceedings.mlr.press/v80/lipton18a.html). The link between monotone likelihood ratios and CDF order is classical, as reviewed by [Dümbgen and Mösching](https://arxiv.org/abs/2209.07868). [Wasserman](https://www.jstor.org/stable/2242390) studies robust Bayesian density-ratio classes. [Cohen and Fausti](https://arxiv.org/abs/2309.02413) already prove a sharp hyperbolic-tangent total variation bound in the Hilbert metric. The scalar two-point calculation by itself is a poor originality claim.

The candidate contribution is the exact compilation of shape-restricted coverage changes into one extremal ordered posterior action, the sharp loss of using a common tilt relative to an input-specific supremum and the relaxed system for targeting one-sided error. A simple tilt using inverse cluster size or only the endpoints may be enough in practice. The comparison is essential. Further work would have to control errors in the estimated conditional size law. For example, different stations may select very different subsets of events at the same true magnitude. Sparse event samples and unobserved sizes also weaken the case for transferring the result.
