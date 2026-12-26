# When do links between training records change the required sample size?

[Overview](wave-theory.md) · [Statistical experiment](wave-theory-proof.md) · [Additional check plan](wave-theory-extension.md)

**Proposed follow-up result.** Knowledge of which records share an event can matter in two ways. It may let a learner cancel a common error. It may also let the learner recognize a rare event by combining several weak clues. A shuffle that preserves high-label membership can preserve the second advantage. A control of this kind cannot establish the full value of access to event IDs.

## Statement

Keep the **test** in the sign-learning regime of the [population note](wave-theory-proof.md), for example $p=0.01$, $\mu=0.35$, $\gamma=0.05$. Only the **training** rare-event probability $\pi_s$ will tend to zero. Put $L=\log(1/\pi_s)$. Require $m,a,\tau^2,\sigma^2>0$, fixed. Other parameters and the two candidate laws are known. The orientation sign $\theta$ is unknown. The $N$ records are split into independent events of arbitrary positive sizes, with known loadings $d\in\{-1,1\}$. Sizes and loadings are fixed before seeing any outcomes or measurements. Randomized designs independent of the data are covered by conditioning.

Allow a common fluctuation in the base measurements of each training event. In oriented coordinates the observations are

$$
B_{ei}=aH_e+\sqrt\rho\,Z_e+\sqrt{1-\rho}\,\xi_{ei},
\qquad
X_{ei}=d_{ei}A_{ei}=\theta m H_e+U_e+d_{ei}V_e+d_{ei}\epsilon_{ei}.
$$

Here $Z_e,\xi_{ei}$ are independent standard normals independent of the other variables. $0\le\rho\le1$. At test the single-view distributions are unchanged. In the hidden-label experiments the analyst sees neither $H$ nor $Y$. No other time, location or identifier reveals the links or the flags.

The following recording counts are necessary and sufficient to attain any fixed worst-case failure level in $(0,1/2)$ as $\pi_s\downarrow0$. Constants depend on the fixed model and required probability.

| Training information | Optimal recording order | Critical assumption |
|---|---:|---|
| High flags visible | $\pi_s^{-1}$ | Singletons allowed. Grouping may affect constants |
| Hidden flags and true grouping, independent base noise | $L/\pi_s$ | A mean shift in $B$ can be amplified across views |
| Hidden flags and true grouping, fixed $\rho>0$ | $\pi_s^{-2}$ | Both the occurrence and signed signal have bounded information per event |
| Hidden flags and complete shuffling within loading, fixed $\rho<1$ | $\pi_s^{-2}$ | Positive private variance in both channels and no other link |

The first line follows from the chance of no rare event and the optimal sign statistic on independent singletons. For example, if $N\pi_s\to c$, the singleton error tends to $E\,Q(m\sqrt K)$ for $K\sim\operatorname{Poisson}(c)$, tending to zero as $c$ increases. Here $Q(x)=\Phi(-x)$. The other lines have different explanations.

### Exact limit with true grouping

Let $N\pi_s/L\to c\in(0,\infty)$ and allow $\rho L\to b\in[0,\infty]$. Over **all predetermined designs**, the minimax probability of failure to attain the target risks tends to

$$
E\,Q\left(\frac{m\sqrt K}{\tau}\right),
\qquad
K\sim\operatorname{Poisson}\!\left(c(a^2/2-b)_+\right).
$$

For $b\ge a^2/2$ the limit is one half. At $b=0$ one way to approach the optimum is to collect slightly more than $2L/a^2$ views per event with balanced loadings. That logarithmic depth is useful for revealing rare membership. Its value comes from repeated clues in $B$. The sign information in one high event is still bounded, even with unlimited views.

## 1. Proof of the Poisson limit

For one group of size $n$ whiten both Gaussian channels and project along their mean vectors. The resulting two coordinates, standardized to unit variance, have high means

$$
A_n=\sqrt{\frac{a^2 n}{1+(n-1)\rho}},\qquad
\theta D_n=\theta m\sqrt{w_n},\qquad D_n\le m/\tau .
$$

Here $w_n$ is the [event weight](wave-theory-proof.md) at the actual loadings. At $\rho=1$ keep the single common coordinate of $B$. The independent orthogonal residuals have the same law at either sign and either high status. Write $Q_0$ for the standard bivariate normal and $R_\pm$ for its shifts by $(A_n,\pm D_n)$. The two observed group laws are $P_\pm=(1-\pi_s)Q_0+\pi_s R_\pm$.

Define the affinity deficit $h_n^2=1-\int\sqrt{dP_+dP_-}$. Two bounds will be useful,

$$
h_n^2\le\pi_s,\qquad
h_n^2\le \frac{\pi_s^2}{2(1-\pi_s)}\,e^{A_n^2}\sinh(D_n^2).
$$

The common mixture part gives the first. For the second use half the integral of the squared difference of square roots. Rationalize the difference and bound its squared denominator below by $4(1-\pi_s)$ in $Q_0$ units. The squared density-ratio difference between $R_+$ and $R_-$ integrates to $4e^{A_n^2}\sinh(D_n^2)$ by the Gaussian moment formula.

A more precise bound locates the transition. Set $f_\pm(x)=e^{\pm D_n x-D_n^2/2}$ and

$$
v(g)=\frac{1-\pi_s}{\pi_s}\exp(-A_n^2/2-A_ng).
$$

Change measure in the **first** coordinate from the ordinary normal to its high shift, and subtract that shift. For independent standard normals $G,X$ this gives

$$
\frac{h_n^2}{\pi_s}=\frac12 E\left[
(\sqrt{v(G)+f_+(X)}-\sqrt{v(G)+f_-(X)})^2\right].
$$

If $A_n^2\le(2-\eta)L$ for fixed $\eta>0$, the right side tends uniformly to zero. For fixed $G$, $\log v(G)$ goes to infinity uniformly at this bound. The integrand tends to zero and is dominated by a constant times $e^{(m/\tau)|X|}$. If $A_n^2\ge(2+\eta)L$ and $D_n\to D$, the limit is $1-e^{-D^2/2}$. At the boundary $(A_n^2/2-L)/A_n\to t$ with $A_n\to\infty$ and $D_n\to D$, the limit is $\Phi(t)(1-e^{-D^2/2})$, since $v(G)$ tends to zero on $G>-t$ and infinity on $G<-t$. [Two numerical integrals](../results/wave/theory_affinity.csv) check these statements.

### Lower bound for arbitrary designs

Put $r_*=1/(a^2/2-b)$ when $b<a^2/2$, and $r_*=\infty$ otherwise. For any fixed $0<r<r_*$ call groups of size at most $rL$ small. Their cumulative sign information vanishes uniformly. More precisely,

$$
\sup_{1\le n\le rL,\ d}\frac{h_n^2}{n}=o(\pi_s/L).
$$

Indeed for $n\le L/(2a^2)$ the second affinity bound is $O(\pi_s^{3/2})$ since $D_n$ is bounded. For the remaining small groups, $n$ is at least a constant times $L$. By monotonicity the largest $A_n^2/L$ is asymptotically at most $a^2r/(1+br)<2$ for finite $b$, and zero at $b=\infty$. Apply the uniform transition bound.

The product deficit is at most the sum of group deficits, which tends to zero because there are $N=O(L/\pi_s)$ records. Total variation is bounded by the square root of twice the deficit by Cauchy–Schwarz. We can therefore replace all small groups by common noise drawn from their positive-sign law, changing any testing risk by $o(1)$.

At most $\lfloor N/(rL)\rfloor$ other groups remain. Grant the high flags of those groups, add independent groups up to this limit and grant each high group the maximal weight $1/\tau^2$. This can only decrease the oracle error by the known-flag formula. The high count converges to $\operatorname{Poisson}(c/r)$ by the binomial limit. This gives a lower bound on failure. Let $r$ increase to $r_*$, using $c/\infty=0$.

### Matching construction

For $b<a^2/2$, fix $r>r_*$. Use the smallest even $n\ge rL$ and balanced loadings. The remaining records can be ignored. Then $A_n^2/L\to a^2r/(1+br)>2$ and $w_n\to1/\tau^2$. If $T_B$ is the standardized first coordinate, declare an event rare when $A_n T_B-A_n^2/2\ge L$.

On a common event the declaration probability is $Q(A_n/2+L/A_n)\le Q(\sqrt{2L})=O(\pi_s/\sqrt L)$. There are $O(1/\pi_s)$ such events. The high miss probability $\Phi(L/A_n-A_n/2)$ tends to zero, with only $O(1)$ high events in expectation. A union bound shows that **all** flags are recovered with probability tending to one. Apply the known-flag statistic. Its limit is the same Poisson formula with mean $c/r$. Take $r$ down to $r_*$. For exactly $\rho=0$ the even size just above $(2L+L^{3/4})/a^2$ also works, as $L/A_n-A_n/2\to-\infty$. For $b\ge a^2/2$ a coin attains the lower bound.

This proof uses the [predeclared extension checks](wave-theory-extension.md) only as numerical cross-checks. With $\rho=0,c=1$, the [gate calculations](../results/wave/theory_gate.csv) use a Poisson approximation of mean $L/n$ for the correctly revealed oracle. Rounding the number of groups costs at most $\pi_s$ in total variation. The binomial-to-Poisson approximation costs at most $2(L/n)\pi_s$ by summing the independent Bernoulli approximation errors. The table reports the log of the sum of those bounds. Add the displayed miss and false-positive terms for a bound on the ideal gate's risk discrepancy. The limiting value can be a poor approximation at practical prevalences.

## 2. A fixed amount of auxiliary information per event

Suppose now that $\rho>0$ is fixed and flags are hidden. The two projected shifts are uniformly bounded. Define

$$
I(n,d)=e^{A_n^2}\sinh(D_n^2),\qquad
I_*=\max_{n,d}\frac{I(n,d)}{n}.
$$

The maximum is attained at a finite size because the numerator is bounded by $e^{a^2/\rho}\sinh(m^2/\tau^2)$. At each size choose loadings as balanced as possible. For $N\pi_s^2\to c\in(0,\infty)$ the optimal sign error converges to

$$
Q(\sqrt{c I_*}).
$$

This covers $\rho=1$ when grouping is known. A fixed upper bound on group size would give the same argument at $\rho=0$ with the maximum restricted to those sizes.

**Proof.** Use $g_\pm=dR_\pm/dQ_0$ and $u=g_+-g_-$. Uniformly over groups, all fixed moments of $g_\pm$ under $Q_0$ and $P_\pm$ are bounded. The group log likelihood ratio satisfies

$$
\ell=\pi_s u-\tfrac12\pi_s^2[(g_+-1)^2-(g_--1)^2]+O_{L^j}(\pi_s^3)
$$

for any fixed finite $j\ge1$ under either law. Expand $\log(1+\pi_s(g_\pm-1))$ and bound the third derivative on arguments above $-\pi_s$ for $\pi_s<1/2$. The linear term has $E_+u=\pi_s E_0[g_+u]=2\pi_s I$. The quadratic bracket has mean zero under $Q_0$ by sign symmetry. Also $E_0 u^2=4I$. Consequently under $P_+$ the mean and variance of $\ell$ are $2\pi_s^2 I+O(\pi_s^3)$ and $4\pi_s^2 I+O(\pi_s^3)$. The centered third absolute moment is $O(\pi_s^3)$.

Along any subsequence with $J=\pi_s^2\sum I(n,d)\to J_0>0$, the sum of these third moments is $O(N\pi_s^3)=o(1)$. The independent-array central limit theorem gives the total log likelihood limit $N(2J_0,4J_0)$ under the positive sign and its reflection under the negative sign. The symmetric likelihood test is minimax and its error tends to $Q(\sqrt{J_0})$. For $J_0=0$ the affinity bound makes the total variation vanish, giving the same formula. Since $J\le N\pi_s^2 I_*$ and repeated maximizers with bounded leftover records attain this limit, the claim follows.

For the two [fully shared base examples](../results/wave/theory_bounded.csv), the best sizes are two and one. No upper cutoff on candidate sizes is assumed. The table checks all sizes until the displayed envelope divided by the next size falls below the best value.

## 3. Removing the links can lose the entire logarithmic regime

Assume fixed $\rho<1$, $\sigma^2>0$, no labels, no additional identifiers, and a **uniform independent permutation of all records within each loading**, preserving the two measurements of an individual record. The learner can know the intended event sizes and loading compositions, but cannot see the actual matching. For all predetermined designs,

$$
\operatorname{TV}(\mathcal P_+,\mathcal P_-)
\le C\pi_s\sqrt N,
$$

where $C$ is a finite constant depending on the fixed Gaussian law. Thus no such design can attain nontrivial sign accuracy at $N=O(L/\pi_s)$. Conversely independent singletons work at order $\pi_s^{-2}$, since $X$ has mean $\theta m\pi_s$ and bounded variance. This proves the last line of the table. The constant in the bound may be very large. It is a statement about information loss as prevalence vanishes.

**Step 1. Give extra information without disclosing the row mapping.** Condition on all unshifted latent means $(\sqrt\rho Z_e,U_e+d V_e)$, all event flags and the fixed design. These variables have the same law at both signs. Divide the latent mean plane into unit squares, separately by $d$. Reveal each output row's square and loading. This information is independent of sign. Permutations are still uniform within each resulting bin. Crucially, the event flags known in this comparison are indexed by **source events**. Their row assignments remain hidden.

Within a bin take $g$ to be a normal density centered at the bin center with covariance $3/4$ times the private covariance $\operatorname{diag}(1-\rho,\sigma^2)$. There are constants $\eta>0$ and $C_0<\infty$ uniform across bins such that each common-row density dominates $\eta g$ and every high-row density $f$ at either sign satisfies $\int f^2/g\le C_0$. After whitening, means relative to the center are uniformly bounded. The covariance multiplier is below one for domination and above one half for the integral. Both facts follow by completing squares in the Gaussian exponents.

**Step 2. Bound the effect of the hidden high rows.** In a bin with $M$ total rows and $k$ high rows, independently express each common density as $\eta g+(1-\eta)g_i'$. Reveal the identity and output location of each common row drawn from the residual component. All disclosed values are sign-independent. Among the remaining $D=k+\operatorname{Bin}(M-k,\eta)$ slots the $k$ high observations are placed uniformly without replacement among independent observations from $g$. The case $k=0$ contributes no sign information.

Relative to $g^{\otimes D}$ the likelihood is an average of products of the $k$ high density ratios. In its second moment, only slots shared between two independent placements contribute. Each overlap factor is at most $C_0$ by Cauchy–Schwarz even for different high rows. If $J$ is their intersection size, then

$$
1+\chi^2\le E[C_0^J]\le(1+(C_0-1)k/D)^k
\le \exp((C_0-1)k^2/D).
$$

For the middle inequality expand in binomial moments. The expectation of $\binom{J}{j}$ is $\binom{k}{j}(k)_j/(D)_j\le\binom{k}{j}(k/D)^j$ with falling factorials. By the triangle inequality through the all-$g$ law and $\operatorname{TV}\le\frac12\sqrt{\chi^2}$, the two shuffled laws have distance at most a constant times $k/\sqrt D$. Use the trivial distance bound one when the exponent exceeds one.

For $k\ge1$, $D$ stochastically dominates $1+\operatorname{Bin}(M-1,\eta)$ by replacing all but one of the guaranteed slots by independent Bernoulli trials. Hence $E[1/D]\le[1-(1-\eta)^M]/(\eta M)$. The mean distance is bounded by $C_1 k/\sqrt M$ by Cauchy–Schwarz.

**Step 3. Average over bins and latent means.** Given the latent means alone, bin membership is independent of the high flags, so $E[k\mid\text{means}]=\pi_s M$ even with many records per event. Sum bin distances using the product bound on total variation, omit empty bins, then apply Jensen's inequality,

$$
\operatorname{TV}\le C_1\pi_s\sum_j E\sqrt{M_j}
\le C_1\pi_s\sqrt N\sum_j\sqrt{P_j}.
$$

Here $P_j$ is the marginal probability of the bin for a random design row. The sum of its square roots is uniformly finite by Gaussian tails on a fixed-dimensional grid and just two loadings. The proof requires no independence among the latent means of rows from the same event. It uses a common-density decomposition related to [Balle et al.](https://arxiv.org/pdf/1903.02837#page=19) and an overlap second moment. It makes no claim about the data protection provided by any implementation.

### Two counterexamples to an overbroad reading

1. **A shuffle preserving rare membership can be just as informative as true IDs.** In the matching construction with $\rho=0$, use equal balanced groups. Permute records within $(H,d)$ while preserving each pseudo-event's original $H$ and its loading counts. Even if $H$ is not disclosed, the high groups are still detectable by the same mean of $B$. Their base noises remain independent given the flags. In a balanced group the known-flag statistic is proportional to $\sum_i d_i A_i$ with the same multiplier in every group. Once the flags are recovered, the total high score is invariant under this shuffle. So the same Poisson limit holds. This can happen even when many original station links are broken. At a finite Poisson mean there is also appreciable probability of fewer than two high groups, in which case no cross-event high exchange is possible.
2. **Duplicate identifiers invalidate the argument.** At $\rho=1$ the continuous base score is identical within event. Equality recovers grouping almost surely. The same issue applies to exact common labels if observed, or to other unique event metadata. In the illustrative one-view law the flags already give a cheaper learning route whenever labels are supplied.

The actual [negative control](wave-controls.md) preserves half-magnitude bands aligned at the threshold. It is much closer to the first counterexample than to unrestricted anonymization. Its role is to ask what extra value **exact event correspondence** contributes beyond the preserved information. The lower bound for full shuffling cannot be used to predict an advantage over that control. Moreover, all supervised readouts can use high labels. Hidden-flag rates concern the information available to a label-free stage in isolation.

## What precedents cover

* [Malloy, Tang and Nowak, Theorem 4](https://arxiv.org/pdf/1209.1380#page=6) and [Jamieson, Haas and Recht, Theorem 2 and Corollary 1](https://arxiv.org/pdf/1603.08037#page=6) already show sharp costs for searching rare populations and tradeoffs between breadth and depth. The inverse-square and logarithmic patterns alone are insufficient novelty. Adaptive acquisition is a materially different experiment.
* [Cai and Wu](https://arxiv.org/pdf/1211.2265#page=7) analyze sparse mixture detection via Hellinger distance. [Ditzhaus and Janssen](https://arxiv.org/abs/1709.07264) analyze detection boundaries and likelihood ratios. The change-of-measure and local Gaussian expansions use established techniques.
* [Vandermeulen and Scott](https://arxiv.org/abs/1502.06644) study mixture identifiability with grouped observations. [Ritchie et al.](https://arxiv.org/abs/2006.07459) provide an estimator under related conditions. [Detecting Correlated Gaussian Databases](https://arxiv.org/abs/2206.12011) examines whether a hidden matching induces dependence. [Chen et al.](https://arxiv.org/abs/2612.02241) study unknown assignments between inputs and labels. Our hidden relation is membership of repeated rows in an event. Conditional on the high flag, both signs have the same noise covariance and differ only in the rare mean. Marginally, mixing the flags also changes cross-channel covariance with the sign.

The narrow candidate result is the sharp fixed-confidence transition for the sign shared by two rare mixture alternatives, including the predetermined-design converse, its sensitivity to base correlation and the comparison to unlinked records. The proof assumes a fixed measurement distribution, no extra clues and a known one-parameter ambiguity. An independent mathematical and priority review is still needed.
