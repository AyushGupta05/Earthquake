# Ordered amplitude evidence after integrating out a latent distance class

Development experiment specified at 12:42 UTC, 20 December 2026. I had the three GEOFON response results. The moving-clock choice did not win. The static response reduced MAE more than the other response variants but worsened M7+ error at 1 s. I use it as the base for a new comparison on the same development data.

## Why distance can change the result

Suppose two earthquakes have the same normalized shape, duration and station variables. Noise-free gain applied to one trace is an intervention on its amplitude. At fixed distance, an increase in amplitude should usually favour higher magnitude. Once distance is unknown, a larger amplitude may also suggest a nearer origin. Such an observation can **lower** the odds for a larger magnitude in a mixture even if the odds increase at every fixed distance.

The architecture tests whether limiting this competition helps. It does not assert a universal physical constraint. The observed catalogue is selected by triggering, reporting and instrument coverage. In it, large events are often recorded farther away. Conditioning on shape alone may fail to remove the link between distance and magnitude.

## Construction

Use the [static response model](response.md) with shape variables \(z\), log-amplitude \(A\), increasing response \(g_z(m)\) and magnitude prior \(\pi_z(m)\). Separately predict a distribution \(w_z(j)\) on five classes ordered from near to far. Cut hypocentral distance at the 20th, 40th, 60th and 80th percentiles of the **training records only**. For \(j=0,\ldots,4\) let

\[
 u_j = B_z(1/2-j/4),\qquad
 A\mid m,z,j\sim\mathcal N(\mu_z+g_z(m)+\sigma_z u_j,\sigma_z^2).
\]

At inference evaluate the sum over the five classes, multiply by \(\pi_z(m)\) and normalize. No true distance is input. The factorization assumes the magnitude and distance-class priors are independent given \(z\). This is a testable restriction. In the supervised models the auxiliary training term is the negative log joint density of \(m,j,A\) at \(z\). When the label \(j\) is missing, marginalize it. Add 0.15 times this auxiliary term to the negative log posterior probability of the magnitude.

* **Bounded** learns \(0<B_z<2\).
* **Wide** learns \(0<B_z<6\). It permits reversals but a fitted model need not exhibit one.
* **Latent** learns the bounded mixture with the auxiliary distance marginalized even when observed.
* **Auxiliary** keeps the distance classifier and labels but forces all offsets to zero. The previous static head without a distance classifier is an additional control.

Use all three seeds, folds, strict inputs, batches and training schedules of protocol 03 for GEOFON. Evaluate raw medians at all three deadlines. Report gain or loss against the free three-model reference, the equal-seed static head, the wide model, auxiliary distance prediction, and the previous structured model. Preserve diagnostics even when negative. All postprocessing screens on GEOFON are exploratory.

## What is guaranteed

Write \(f_z(x)=\sum_j w_z(j)\phi(x-u_j)\), for the standard Gaussian density \(\phi\). At a fixed standardized observation \(x\), give the offsets probabilities proportional to \(w_z(j)\phi(x-u_j)\). Differentiating the log density twice gives
\[
 (\log f_z)''(x)= -1+\mathrm{Var}(u_j\mid x)\le -1+B_z^2/4.
\]
The last inequality follows by bounding squared distances from the midpoint of the support. Thus the bounded mixture is log-concave. The derivative in \(A\) of the higher-to-lower posterior log odds equals the difference in log-density slopes at the smaller and larger residuals, divided by \(\sigma_z\). Concavity makes it nonnegative. In fact, for \(m_2>m_1\) the derivative lies between
\[
 (1-B_z^2/4)\,[g_z(m_2)-g_z(m_1)]/\sigma_z^2
 \quad\text{and}\quad [g_z(m_2)-g_z(m_1)]/\sigma_z^2.
\]
This quantifies the possible attenuation of the single-kernel odds. A two-point law with equal mass at the endpoints gives positive log curvature at zero if \(B_z>2\), reversing the odds locally for sufficiently close locations. The corresponding test is in [test_path.py](../tests/test_path.py).

This is an application of established results on [Gaussian convolution with compact support](https://doi.org/10.3150/16-BEJ879) and the [log-concavity and monotone likelihood ratio link](https://doi.org/10.1214/14-SS107). The support bound itself is prior art. The research question is whether using it to parameterize a learned, partially supervised nuisance mixture retains a useful inductive bias after integrating distance in early magnitude inference. Reweighting the paths independently for each magnitude or passing amplitude into the shape trunk would invalidate this argument.
