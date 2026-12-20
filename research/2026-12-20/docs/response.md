# Testing whether amplitude evidence should saturate

This is a separate neural hypothesis for the local GEOFON comparison. The architecture and three ablations were specified on 20 December 2026 at 11:58 UTC, before training these heads. The archived experiments made this a development dataset. The timing of a physical transition has not been measured here.

## Why try this

A fixed translation of an entire predictive distribution when waveform gain changes can be helpful outside the training range. The first second of a large rupture need not grow proportionally with final size. Peak displacement has a window-dependent saturation point in the study by [Trugman et al.](https://doi.org/10.1029/2018JB017093). We observe RMS velocity or acceleration in a window after the P pick, in different catalogues and label scales. Applying the same functional idea is therefore a hypothesis. [Onset similarity](https://www.nature.com/articles/s41586-019-1508-5) is a further reason to test it.

We parameterize the evidence from amplitude via log odds. Increasing amplitude holding the rest of the waveform fixed may shift a broad distribution toward higher magnitudes with very little additional separation between two very large magnitudes. This does not require all posterior quantiles to move by the same amount.

## Model

Let \(z\) denote the trunk output on the normalized shape, eight amplitude-invariant ratios, admissible station information and the duration. Let \(A\) be the log base ten RMS in SI units. Use bin centers \(m=-0.5,-0.4,\ldots,9.5\). Define

\[
\begin{split}
u_{\tau} &= u_0+2\log_{10}(\tau),\qquad \tau\in\{1,3,5\},\\
h_c(m)&=0.3\log(1+\exp((m-c)/0.3)),\\
g_z(m)&=\beta_z[m-3.5-(1-f_z)\{h_{u_\tau}(m)-h_{u_\tau}(3.5)\}],\\
\ell(m\mid A,z)&=\log\pi_z(m)-\frac{(A-\mu_z-g_z(m))^2}{2\sigma_z^2}.
\end{split}
\]

Normalize the last line with a softmax over the magnitude grid. Here \(0.15<\beta_z<1.8\), \(0.05<f_z<1\), \(\sigma_z>0.06\) and \(3.8<u_0<7.2\). The clock coefficient follows by solving the illustrative self-similar relation \(d\propto 10^{M/2}\) for the magnitude whose duration equals the observation window. A network can learn other time dependence through its duration features. We do not equate post-P station time with rupture duration.

The base \(\pi_z\) uses a smoothed histogram of the **training fold only**, plus a bounded shape-dependent piecewise-linear correction to its log weights at 0.5-magnitude knots. The optimization loss is the negative conditional log probability of the magnitude, plus 0.15 times the sum of the negative log probability under \(\pi_z\) and negative Gaussian log density of \(A\) given the bin and shape. This auxiliary term gives the amplitude model its own predictive target. The posterior likelihood alone cannot identify its location and variance separately from an unrestricted log prior. The parameters can still reflect instrument and selection effects.

## Testable property

With the same \(z\), two amplitudes \(A_2>A_1\) and two ordered bins \(m_2>m_1\), the change in the log probability ratio of \(m_2\) to \(m_1\) is exactly

\[
(A_2-A_1)[g_z(m_2)-g_z(m_1)]/\sigma_z^2.
\]

Expand both squares. The bin-only prior and normalization terms cancel. This identity is unchanged by reweighting the joint density by any positive product \(u(A,z)v(m,z)\) when \(z\) is fixed. Since \(g'_z\) is positive and nonincreasing, the posterior at higher amplitude dominates in likelihood ratio order, and the increment in log odds between adjacent bins declines with magnitude. Mixtures across independently fitted models need not retain the likelihood-ratio property. Stochastic order survives a mixture with identical weights. Joint selection depending on both amplitude and label can break the identity.

Log odds invariance and shape restrictions are established ideas. See [Osius on semiparametric association models](https://arxiv.org/abs/0903.0702), [Mösching and Dümbgen on likelihood ratio order](https://arxiv.org/abs/2007.11521), and [isotonic distributional regression](https://academic.oup.com/jrsssb/article/83/5/963/7056107). The test here concerns the specific response, the jointly supervised conditional law and the moving time restriction.

## Comparison

Use half-width GEOFON inputs, strict prefixes, outer folds, seeds, batch size and training schedule as in protocol 03, with three otherwise matched heads. The linear control forces \(f=1\). The static version keeps \(u_\tau=u_0\). The clock version uses the stated moving transition. All use the same auxiliary loss. Report raw posterior medians before any decision correction, against the newly trained free mixture, against each other and against the old form retrained at the same width. If this fails, it does not support a saturation claim. Do not tune the decision rules or replace their pool with a new arm using these numbers.
