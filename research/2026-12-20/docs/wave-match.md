# When can training links alone buy a protected gain?

[Fixed construction](wave-match-plan.md) · [Calculations](../experiments/wave_match.py) · [Tests](../tests/test_wave_match.py) · [Other view models](wave-theory.md)

**An example, with a limit on the claim.** Give everyone the same two inputs at prediction time, one station's amplitude and its local context. Give everyone the same training records and exact labels. Tell just one learner which pairs of records came from the same event. In the distribution below, with 32 independent high events this learner has a **91.88%** probability of cutting high MAE at least 5% while preserving overall MAE. For any learner missing the links, there is a sign of the station effect for which this probability is at most **75.35%**. More rows with the same two repeated high labels cannot close that gap under uniform hidden matching.

These are probabilities of meeting population requirements after a random training sample. This is a new illustrative calculation in this study. The identification problem and mathematical tools have close precedents. The assumptions below include a known rule for how the response transfers under a change of population. No bound here describes the actual accuracy of CatBoost, the temporal network or their shuffle.

## Observations and a fixed shift

Let $H$ indicate a large event. At test, $P(H=1)=p=0.01$. The target $Y$ is uniform on $[-l,0]$ given $H=0$ and equally likely to be 1 or $1+l$ given $H=1$, with $l=0.1$. Set $a=2.5$, $b=0.25$ and $\theta\in\{-1,+1\}$, an unknown direction fixed across domains. A single test station observes

$$
Z\sim\mathrm{Unif}\{-1,+1\}, \qquad A=aH+\theta bZ+\varepsilon,
$$

with $Z,\varepsilon$ independent of one another and of $(H,Y)$, and $\varepsilon$ standard normal. Learners receive no deployment sample for calibration. The fitted rule is fixed before seeing a new station and cannot retain history across test examples.

At training, condition on an even number $n$ of independent high events split equally over the two labels. Both stations see the same event label. At a high event draw $Z_1,Z_2$ independently as above. Define

$$
A_1=a-\theta b Z_2+\varepsilon_1,\qquad A_2=a-\theta b Z_1+\varepsilon_2.
$$

At low events draw $Z_1=Z_2$ with a common uniform sign. Let $A_i=bV+\varepsilon_i$ with $V$ an independent uniform sign shared by both stations. Use any number of these low events, with the same uniform body law. All errors are independent. Training events are independent given the fixed label counts. The high events may be ordered randomly within each label.

Every training record alone has context independent of amplitude given the label. The conditional distributions of $A$ alone and $Z$ alone are unchanged at test. Their **joint** law shifts. One structural description is $A_i=S+\theta b Z_i+\varepsilon_i$, with $S=a-\theta b(Z_1+Z_2)$ for large training events and $S=bV-\theta b Z_1$ for small ones. At deployment $S=aH$. Differencing two stations removes the common term however confounded with the contexts. The learner knows that this coefficient, its size and this transfer relation hold. It needs to learn only the sign.

The paired learner knows the physical links. The other learner gets both station lists, the labels, the low-event pairing and all distributional information except the sign and the pairing at high events. The ordering of the second list within each high label is hidden by a uniform random permutation. It may accidentally retain true matches. There are no other linking keys.

## Which forecasts succeed?

Write $R$ for overall MAE and $T$ for high MAE. Let $z$ denote log posterior odds of $H=1$. A conditional median is

$$
m(z)=
\begin{cases}
\frac l2(e^z-1) & z<0,\\
1 & z\ge0 .
\end{cases}
$$

For $z<0$, the lower interval contains at least half the probability and solving its linear CDF gives the expression. For $z>0$, the first high atom takes the cumulative probability above half. The median is unique except at the tie. With $c=\log(p/(1-p))$, the exact amplitude-only reference is $f_0(A)=m(z_0(A))$ where

$$
z_0(x)=c+a(x-a/2)+\log\cosh(b(x-a))-\log\cosh(bx).
$$

This follows by dividing the two symmetric Gaussian mixtures. Its derivative is bounded below by $a-2b>0$, so the tie has probability zero.

For a chosen sign $v$, use the single fixed predictor $f_v(A,Z)=m(c+0.20+a(A-vbZ-a/2))$. It uses both inputs. The reference also could observe $Z$ but ignores it. The criterion is $R(f)\le R(f_0)$ and $T(f)\le0.95T(f_0)$.

| Decision | Overall MAE | High MAE | High reduction | Meets both |
|---|---:|---:|---:|---|
| Amplitude median | 0.03405022 | 0.83095022 | — | Reference |
| Right sign | 0.03384525 | 0.77159495 | 7.14% | Yes |
| Wrong sign | 0.03552784 | 0.75026130 | 9.71% | No |

The wrong sign looks better on high events, yet causes more total harm. For the [risk calculations](../results/wave/match_risk.csv), the effective amplitude has mean $aH$ plus a random displacement of size $b,0,2b$ respectively, and unit Gaussian noise. For actions in $[-l,0]$ the expected body loss is $((m+l)^2+m^2)/(2l)$. For $m=1$ it is $1+l/2$. The high loss is always $1+l/2-m$. These losses are monotone in effective amplitude for each class. We integrate at the median jump separately, and also sum the two endpoint losses over each of $2^{18}$ equal subintervals of $[-11,11]$, weighted by their Gaussian mixture masses. The upper sum includes a conservative tail allowance. In exact arithmetic the sums enclose the risks. They are computed in floating point and the margins clear their gap.

**Any rule that meets the joint requirement reveals the sign on successful fits.** Under an equal mixture of the two sign worlds, $Z$ is independent of $(A,Y)$ and the unique conditional median is $f_0(A)$. If the same predictor protected overall risk in both worlds, it would attain this minimum in their mixture, hence equal $f_0$ almost surely. Both worlds are dominated by the mixture. Neither would allow a strict high improvement. The two success sets of prediction rules are therefore disjoint. This reasoning also allows randomized forecasts by integrating their absolute loss.

Given any fitting procedure, decide which sign's success set contains its output, breaking an unassigned case arbitrarily. Success implies correct sign classification. Conversely, any sign test produces the corresponding predictor $f_v$, which succeeds exactly when the sign is correct. **The best worst-case success probability therefore equals one minus the minimax sign error**, without requiring the learner to be linear or use these formulas. This statement concerns a population-risk decision, so the abstract reduction can use the known laws to classify a fitted rule. The practitioner need not implement that classification.

## What paired centering buys

Minimize the squared within-event residual differences over slopes $\{-b,+b\}$. Equivalently take the sign of $\sum (Z_1-Z_2)(A_1-A_2)$, with a fair coin at zero. Low groups contribute zero. Only high groups with unequal contexts contribute. Conditional on their number $K$, the score has distribution $N(4K\theta b,8K)$ for $K>0$. Thus at $n$ high events

$$
e_n=E[\Phi(-b\sqrt{2K})], \qquad K\sim\mathrm{Binomial}(n,1/2).
$$

This is an explicit first-stage estimator and an upper bound on the best paired sign error. It leaves information unused in the same-context pairs. It does not need the high flag. The readout is specified analytically, unlike an empirical supervised second stage.

| Independent high events | Records of high events | Fit fails either criterion | Mean overall MAE | Mean high MAE |
|---:|---:|---:|---:|---:|
| 2 | 4 | 38.31% | 0.034490 | 0.763423 |
| 16 | 32 | 16.27% | 0.034119 | 0.768125 |
| 32 | 64 | 8.12% | 0.033982 | 0.769863 |
| 64 | 128 | 2.38% | 0.033885 | 0.771086 |
| 128 | 256 | 0.253% | 0.033850 | 0.771541 |

[All nine budgets](../results/wave/match_sign.csv) include 200,000 independent synthetic trials per size, seed 261226 in a separate stream, plus the exact finite sum. Each simulated count is drawn from the conditional Gaussian score model. A 99% binomial interval describes simulation error at that size. The risk comparisons use the finite sum. No procedure is selected by the simulations.


## How much can a learner infer without the links?

The [broken sample problem](https://doi.org/10.1007/s00440-004-0384-5) already covers the failure of consistent estimation in this setting. Here is a finite calculation adapted to the decision. Work in a single high label block of $m$ pairs. Write $u=A-a$ and $t(u)=\tanh(bu)$. Under the product of the two station marginals, $z$ is an independent uniform sign and $u$ has density $\{\varphi(u-b)+\varphi(u+b)\}/2$. The likelihood ratio for one correct link is

$$
K_\theta((z,u),(z',u'))=(1-\theta zt(u'))(1-\theta z't(u)).
$$

Set $q=E[t(u)^2]$ and $r=\sqrt q$. If $u=bV+\varepsilon$, then $t(u)=E[V\mid u]$, so $q=E[Vt(u)]=E[\tanh(b^2+b\varepsilon)]\le b^2$. The last step uses symmetry, oddness and unit Lipschitz continuity. Numerically $q=0.05894598$.

The nonconstant orthonormal coordinates $z,t(u)/r,zt(u)/r$ give the operator a two-by-two block with zero diagonal and off-diagonals $-\theta r$, and a final entry $q$. The constant eigenvalue is one. The two sign operators commute. The hidden-list likelihood ratio $L_\theta$ averages products of $K_\theta$ over all matchings. In $E_0[L_\theta L_{\theta'}]$ under independent rows, relabel one matching to the identity. A cycle of length $k$ of the relative permutation integrates to the trace of the $k$th power of $K_\theta K_{\theta'}$, hence $(1+(\theta\theta' q)^k)^2$. Disjoint cycles factor.

For a uniform permutation, cycle counts $c_j$ with $\sum j c_j=m$ have probability $\prod (j^{c_j}c_j!)^{-1}$. Expanding the exponential series gives

$$
G_m(x)=[z^m]\exp\left(\sum_{k\ge1}(1+x^k)^2 z^k/k\right)
=[z^m]\frac{1}{(1-z)(1-xz)^2(1-x^2z)} .
$$

Use $x=q$ for the same sign and $x=-q$ for opposite signs. This is the standard cycle calculation specialized to the two likelihoods. See [Jiao, Wu and Xu, Theorem 1 and Remark 1](https://arxiv.org/pdf/2503.14619#page=8), [Paslev and Huleihel](https://arxiv.org/abs/2311.05874) and [K and Nazer](https://arxiv.org/abs/2206.12011).

For label block sizes $m_1,m_2$, let $D$ be the total variation distance between the two hidden-list training laws. By Cauchy–Schwarz applied to the likelihood difference,

$$
D^2\le\tfrac12\left\{\prod_jG_{m_j}(q)-\prod_jG_{m_j}(-q)\right\}.
$$

Explicitly $G_m(x)=\sum_{i+h\le m}(i+1)x^{i+2h}$. Only odd powers survive in the difference of the products. All surviving coefficients are positive. Extending both truncated sums to infinity **after cancellation** yields

$$
D \le \frac{2\sqrt{q(1+q^2)}}{(1-q^2)^3}
\le 0.506893.
$$

The equal-prior testing error is $(1-D)/2$, hence a lower bound on worst-sign failure for every learner. It is at least **24.65%**, at every size. The finite numeric moment bound is slightly stronger, about 25.42% at 32 events. The CSV column named **uniform_lower** uses a separate weaker check via the triangle inequality against independence. Each sign's second moment is bounded by $M=((1-b^2)^{-2}/(1-b^4))^2$, so the total variation is at most $\sqrt{M-1}$. That gives 22.39% or more. The improved calculation using the cross moment was made during proof review.

**Training-average risk is a different question.** A choice among the two fixed signed actions protects expected overall MAE only if its sign error is at most $(R_0-R_{right})/(R_{wrong}-R_{right})=0.12182$ approximately. No matching-blind choice between those actions meets this bound for both signs. At 32 events the paired choice meets it, with a 7.35% reduction in mean high MAE. The testing lower bound alone cannot rule out some other predictor meeting the two inequalities *on average over training samples*. Its unrestricted conclusion is about the probability of a jointly successful fit.

## A sharp limit for the two repeated labels

This is an application of [Bai and Hsing, Theorems 1–2](https://dept.stat.lsa.umich.edu/~thsing/papers/Link.pdf#page=4). The station law with a binary sign and continuous amplitude can be recoded into a uniform coordinate by $(\mathbf{1}_{z=+1}+F(u))/2$, where $F$ is the common residual CDF. This is invertible outside a null set. The likelihood is bounded, has finite rank, and the nonconstant singular values are strictly below one.

Let both block sizes diverge. Within each label take the three normalized sums of the coordinates above, divided by $\sqrt m$, on each side. These sums are unaffected by the hidden matching. Their joint central limit under independence is a pair of independent standard three-dimensional Gaussians. Under each alternative they have the same marginal limits and the cross-covariance given by the nonconstant block of $K_\theta$. This follows from the ordinary independent-event central limit theorem before permutation.

To check that no asymptotic information was lost, let $L_{\theta,m}$ be the hidden-list likelihood and $U_m$ the six empirical sums. The Gaussian likelihood $\ell_\theta$ has second moment $(1-q)^{-2}(1-q^2)^{-1}$ against the independent Gaussian law, by diagonalizing into three scalar correlations and multiplying $(1-\rho^2)^{-1}$ for each. The finite cycle formula tends to the same number. For every bounded continuous $h$, expand $E_0(L_{\theta,m}-h(U_m))^2$. The cross term is the expectation of $h$ under the alternative, so the two central limits and second-moment convergence give the limit $E_0(\ell_\theta-h)^2$. Approximate the Gaussian likelihood in this norm by bounded continuous functions. This proves convergence of the total variation between signs by the triangle inequality, first for the approximations, then for the likelihoods. The argument uses the product of the two independent blocks.

After swapping and changing signs of coordinates on one side, the Gaussian comparison has four independent sign-sensitive correlation channels $\theta r$. The two remaining channels have the same law in both worlds. Conditional on the length $C$ of the four first-side coordinates, the optimal conditional sign error is $\Phi(-r C/\sqrt{1-r^2})$, with $C\sim\chi_4$. The sign flip exchanges the worlds so the equal-prior rule is minimax, with ties randomized. Equivalently a coordinate of a uniform direction on the four-dimensional unit sphere in five-dimensional space must exceed $r$. Its density on $[-1,1]$ is $3(1-u^2)/4$. Integration gives the limiting failure probability

$$
\tfrac12-\tfrac34r+\tfrac14r^3 \simeq 32.15\%.
$$

This derivation and the finite cross-moment check are additions after the initial simulated calculation. The [tests](../tests/test_wave_match.py) compare the limit with direct chi integration, the cycle formula with small permutations and a finite-channel likelihood, and the paired error with all sign patterns in small groups.

## Where the example fails to transfer

* **Station response must transport.** If the direction reverses between training and deployment while the recovered test relation is assumed unchanged, a consistent paired fit converges to the wrong action. It improves high MAE while harming overall MAE. Giving the downstream tree the corrected amplitude does not ensure it will learn the stipulated readout in a shifted population.
* **The sign must actually be hidden.** At test $E[AZ]=\theta b$. Access to a representative batch of even unlabeled deployment data permits sign recovery. Unique shared continuous labels, exact timestamps or disclosed ordering can identify the links. A growing number of independent label blocks can also restore information, as in [work on batched broken samples](https://arxiv.org/abs/2602.09833).
* **The actual shuffle is constrained.** It preserves magnitude bands and forbids repeated stations. Some physical links must survive. The distribution need not be a uniform hidden permutation. A known exclusion of true links can itself reveal information, for instance with two possible links. See [link overlap](wave-overlap.md) and [changes in weighting](wave-exposure.md).
* **Scope of the contribution.** [CoRe](https://arxiv.org/abs/1710.11469), [MatchDG](https://proceedings.mlr.press/v139/mahajan21b.html) and [GRIT](https://arxiv.org/abs/2505.24843) study training groups or invariance under shift. Neither training from paired observations nor the broken-sample arguments should be claimed as new. The useful part here is the explicit connection between a concrete centered learner, the same inference inputs and joint MAE success. The example supplies no new result about the distance stage or actual earthquakes.

Run the two commands below in the research directory with the pinned numerical environment. The computation uses no project data. The first attempt raised a vector-product floating-point warning on the Mac. Replacing the products by explicit elementwise sums removed the warning without changing the design.

~~~sh
python -W error -B -m unittest discover -s tests -p test_wave_match.py
python -W error -B -m experiments.wave_match
~~~
