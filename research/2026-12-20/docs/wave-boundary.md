# At the threshold, how much evidence can a shuffle leave?

[Definitions and first-order threshold](wave-permutation.md) · [One-station decision](wave-blocks.md)

This is a proof extension of Theorem 2 after reviewing the initial local-assignment calculation. A normal transition is familiar from coding. Here the comparison is with the **most informative possible training experiment** subject to a constraint on joint assignment probabilities. It describes all bounded decision problems with this binary state, including the two expected MAEs. No new empirical model enters.

## 1. Claim

Retain the full common setting of [Theorem 2](wave-permutation.md), including uniform integrability of $h_n^2$. For each true linked pair the law $P_\theta$ has density $K_\theta=1+\theta\delta h+o_{L^2(Q)}(\delta)$ relative to the product of its two marginals $Q$. Here $\delta\to0$, $E_Q h^2=1$ and $h$ has zero conditional mean given either record. The sign $\theta=\pm1$ is the only unknown. The assignment, drawn independently of the values and sign, has known law $\mathcal M$ on $n$-permutations with probability at most $2/(n)_k$ for each prescribed ordered list of $k$ distinct assignments. Assume

$$
\frac{n\delta^2}{2k\log n}\to1.
$$

Put

$$
H=\log (n)_k,\qquad
d_\theta=nE_{P_\theta}\log K_\theta,\qquad
v_\theta=n\operatorname{Var}_{P_\theta}(\log K_\theta),\qquad
q_\theta=\Phi\left(\frac{d_\theta-H}{\sqrt{v_\theta}}\right).
$$

Use the natural log and the falling factorial. These are moments under the **true linked law**, before hiding anything. A three-outcome experiment outputs the true sign with probability $q_\theta$, and a blank otherwise. It never reports the wrong sign. A blank may itself be informative when $q_+\ne q_-$. Keep the exact moments and $H$ in this formula. A relative error that vanishes can still exceed the width of the transition.

**Theorem 3.** For every assignment law as above, the three-outcome experiment simulates the two lists up to vanishing total variation at both signs. If in addition

$$
\log |\operatorname{supp}\mathcal M|\le H+o(\sqrt H),
\tag{1}
$$

then the reverse simulation holds as well. These statements allow arbitrary sequences of the specified laws. The simulator depends on the known laws, without knowing the true state.

The empirical construction of Theorem 2 satisfies (1), since its log support is at most $H+O(\log k+\log\log n)$. Hence the supremum over the allowed laws of TV between the two sign distributions equals $\max(q_+,q_-)+o(1)$. This follows by TV contraction and computing TV of the three-outcome channel directly. Its fair-prior error is $(1-\max(q_+,q_-))/2$. By comparison the full uniform permutation yields vanishing TV by Theorem 1. The supremum concerns the information available under a known assignment law. It is not a claim about the typical law.

## 2. The common part of the data law

Since $\delta\to0$, $k=o(n)$ and $H\sim k\log n\to\infty$. For the next argument fix one sign and drop its subscript. Write $L_\pi=\prod_i K(X_i,Y_{\pi(i)})$ under the reference $Q^{[n]}$ of independent lists. Under the law at the true assignment,

$$
d\sim n\delta^2/2,\qquad v\sim n\delta^2,\qquad
(\log L_\pi-d)/\sqrt v\Rightarrow N(0,1).
$$

Indeed $E_Q(K-1)^2\sim\delta^2$. The normalized squares $(K-1)^2/\delta^2$ are uniformly integrable. The ratios of $K\log K-(K-1)$ and $K\log^2 K$ to $(K-1)^2$ are bounded and approach $1/2$ and 1 respectively at one. The ratio for $K|\log K|^3$ is also bounded. Take the limits at zero. The first two comparisons prove the moment asymptotics and the third gives the Lyapunov condition since $n\delta^2\to\infty$. This CLT is uniform in the threshold via continuity of its limit.

Choose $a\to\infty$ with $a=o(\sqrt H)$, also requiring $\log|\operatorname{supp}\mathcal M|-H-a\to-\infty$ when using (1). Define

$$
T=E_{\pi\sim\mathcal M}\big[L_\pi\mathbf1_{\{\log L_\pi\le H-a\}}\big].
$$

Its integral under the reference is $1-q+o(1)$. We will show

$$
E_{Q^{[n]}}\left[(T-(1-q))^2\right]=o(1).
\tag{2}
$$

Thus the subprobability mass below the cut is reproducible up to vanishing absolute error from independent lists. This needs more than a first-order detection threshold, since $q$ can have any limit in $[0,1]$.

### 2.1 Large overlap

For two independent matchings $\pi,\tau$ let $C_j$ count cycles of length $j$ of $\pi^{-1}\tau$, with $F=C_1$. On the two truncation events the product $L_\pi L_\tau$ is at most $e^{H-a}\sqrt{L_\pi L_\tau}$. We claim the integrated affinity is at most

$$
\int\sqrt{L_\pi L_\tau}\,dQ^{[n]}
\le\exp[-\delta^2(n-F)/8]
\tag{3}
$$

for all sufficiently large $n$.

To see this let $W$ be the integral operator of $\sqrt K=1+D$. The same uniform-integrability argument, or division by $1+\sqrt K$, gives $D=\theta\delta h/2+o_{L^2}(\delta)$. In particular the norms of both conditional expectations of $D$ are $o(\delta)$ and $2E_QD=-E_Q D^2=-\delta^2/4+o(\delta^2)$. The length-two cycle integral is $\operatorname{tr}[(WW^*)^2]$. In its expansion around the constant kernel, the four linear terms sum to $-\delta^2/2+o(\delta^2)$. Adjacent quadratic terms are squared conditional-mean norms, and opposite terms are products of means. All are $o(\delta^2)$. Each longer product of $r$ increments is bounded by $\|D\|_2^r$ by integration along paths or around the cycle. Hence

$$
\operatorname{tr}[(WW^*)^2]=1-\delta^2/2+o(\delta^2).
$$

For $j\ge2$, nonnegative eigenvalues bound $\operatorname{tr}[(WW^*)^j]$ by this expression to the power $j/2$. Fixed points contribute one. This proves (3).

On $F>n/16$, for large $n$ we have
$(n)_k/(F)_k\le\exp(32k(n-F)/n)$
by taking logs term by term. Now $n\delta^2/k\to\infty$. The affinity absorbs the exponential and the contribution of this whole event to the second moment of $T$ is at most

$$
e^{-a}E(F)_k\le 2e^{-a}.
$$

The factorial bound is (5) of [the preceding proof](wave-permutation.md). This step uses a single expectation, without a factor for the number of possible fixed-point counts.

### 2.2 Small overlap

With $r=\|K-1\|_2^2$, the integrated, untruncated product $M_{\pi,\tau}=E_{Q^{[n]}}L_\pi L_\tau$ lies between one and $\exp(\sum_j r^j C_j)$ by the cycle formula. For $F\le n/16$, the expectation of this upper bound including the indicator is at most $1+o(1)$ by the proof of (6) in [Theorem 2](wave-permutation.md). That calculation only requires $nr\le3k\log n$, $k=o(n)$ and $r\to0$.

Call a pair typical if

$$
D_n=\sum_j C_j(16\delta^2)^j\le\epsilon_n
$$

for a suitable deterministic $\epsilon_n\downarrow0$. For $j\le k$, $EC_j\le 2/j$. The rest is bounded by $n(16\delta^2)^{k+1}/(k+1)=o(1)$, splitting at $k=\log n$ as in Theorem 2. Markov's inequality gives a choice with typical probability tending to one. Also $P(F>n/16)=o(1)$ by $EF\le2$. Since $M_{\pi,\tau}\ge1$, the entire contribution of atypical pairs with $F\le n/16$ is $o(1)$ even before truncation.

For a typical pair, $M_{\pi,\tau}=1+o(1)$. Under the joint law proportional to $L_\pi L_\tau\,dQ^{[n]}$ the two log likelihoods, each centered at $d$ and scaled by $\sqrt v$, converge jointly to **independent** standard normals. Section 3 proves this. Consequently the chance of both truncations is $(1-q)^2+o(1)$. The statement holds along every sequence of typical pairs, hence uniformly over the typical set. Continuity of the limiting bivariate CDF gives the assertion also for the moving cut, including subsequences tending to either infinity. Summing gives $E T^2=(1-q)^2+o(1)$ and proves (2).

## 3. Why the pair of log likelihoods separates

This argument only uses characteristic functions under the joint tilt. No moment of a log likelihood under that tilt is assumed to exist. Use the original $d,v$ throughout.

### 3.1 Integrating out one endpoint

At fixed real frequency $t$ set $z=t/\sqrt v$, $m_z=E_Q K^{1+iz}$ and
$P_z=K^{1+iz}/m_z-1$,
with complex power zero at zero. We have $m_z\to1$, $E_Q P_z=0$ and $\|P_z\|_2\le4\delta$ for large $n$. Indeed the derivative of $x^{1+iz}$ has modulus $\sqrt{1+z^2}$ on the positive line and $z\to0$. More importantly,

$$
\|E_Q[P_z\mid X]\|_2+\|E_Q[P_z\mid Y]\|_2=o(n^{-1/2}).
\tag{4}
$$

Subtract $1+(1+iz)(K-1)$ before conditioning. The linear term integrates to zero in either argument. For any fixed $0<\alpha<1/2$, Taylor's theorem bounds the remainder on $|K-1|\le\alpha$ by $C|z|(K-1)^2$, with norm at most $O(\alpha|z|\delta)$. On the complement $B$ the remainder is

$$
K(e^{iz\log K}-1)-iz(K-1).
$$

The second term restricted to $B$ has norm $o(|z|\delta)$ by uniform integrability for nonzero frequency. For the first use $|e^{ix}-1|\le |x|$ and

$$
(E_Q[K|\log K|\mathbf1_B\mid X])^2
\le E_Q[K\mid X]E_Q[K\log^2 K\mathbf1_B\mid X].
$$

The first factor is one. The expectation of the second is $o(\delta^2)$ since $K\log^2 K\le C(K-1)^2$. The proof for $Y$ is identical. Let $\alpha\downarrow0$, remove the unconditional mean and divide by $m_z$. This proves (4) since $|z|\delta=O(1/\sqrt n)$. The assertion at frequency zero follows by double centering.

### 3.2 Integrating the entire graph

The two perfect matchings form a bipartite multigraph with $C_j$ alternating cycles of length $2j$, including the parallel edges when $j=1$. Use frequencies $t,u$ for the two log likelihoods. Factor out the edge means $m_{t/\sqrt v}$ and $m_{u/\sqrt v}$. In the remaining product expand each factor $1+P_z$. Every nonempty edge subset is a disjoint union of paths and whole cycles. Components multiply after integration under $Q^{[n]}$.

Let $\gamma_n/\sqrt n$ bound the endpoint norms in (4) for both frequencies, with $\gamma_n\to0$. A one-edge path has integral zero. For a path of length $\ell\ge2$, integrate both endpoint variables first and bound each of the remaining operators by its Hilbert-Schmidt norm. This bounds the integral in modulus by $\gamma_n^2(4\delta)^{\ell-2}/n$. A full cycle of length $2j$ contributes at most $(4\delta)^{2j}$ in modulus, by the trace bound on a product of Hilbert-Schmidt operators. Both bounds hold for complex kernels using absolute norms.

Orient each cycle once. There are at most $2n$ possible proper paths of any given length. Thus the sum of the absolute component bounds is at most

$$
2\gamma_n^2/(1-4\delta)+D_n=o(1).
$$

Allowing also incompatible sets of components only increases the absolute sum. Multiplying one plus each component bound and subtracting one bounds the nonconstant expansion by the exponential of this displayed quantity minus one. The entire integral of the normalized product is $1+o(1)$.

Finally $e^{-itd/\sqrt v}m_{t/\sqrt v}^n\to e^{-t^2/2}$ by the one-law CLT, and the same holds for $u$. Divide the joint integral by $M_{\pi,\tau}=1+o(1)$ and center. The limiting characteristic function is $\exp(-(t^2+u^2)/2)$, as claimed.

## 4. The two simulations

For either sign, decompose the actual data law into the part with density $T_\theta$ relative to independent lists and the nonnegative discarded part. Simulate the blank by independent lists. On a reveal, draw from the discarded part for the reported sign after normalizing to a probability measure. If it has zero mass use any law. By (2) its mass differs from $q_\theta$ by $o(1)$ and the common part differs from $(1-q_\theta)Q^{[n]}$ in integrated absolute error by $o(1)$. These two errors bound the simulation discrepancy even for vanishing $q_\theta$.

Conversely assume (1). Check both signs and each matching in the support. If any likelihood has log above $H+a$, report its sign, resolving conflicts arbitrarily. Otherwise return a blank.

* Under the independent reference, any crossing has probability at most $2|\operatorname{supp}\mathcal M|e^{-H-a}=o(1)$ by Markov's inequality. Equation (2) therefore makes any crossing on the common subprobability part negligible.
* The actual sign and actual matching cross with probability $q_\theta+o(1)$ by the CLT. Thus the probability of **some** crossing lies between $q_\theta-o(1)$ and $q_\theta+o(1)$.
* For any fixed trial matching $\tau$, average over the true $\pi$. For distinct signs a fixed point in $E_{Q^{[n]}} L_{\pi,\theta} L_{\tau,-\theta}$ contributes $1-\delta^2+o(\delta^2)\le1$ by the expansion of the densities. For $j\ge2$ the cycle factor is at most $1+r^j$ with $r=\|K_\theta-1\|_2\|K_{-\theta}-1\|_2$. This follows by applying the same trace bound to the product of the two different centered operators. For fixed $\tau$, $\pi^{-1}\tau$ obeys the assignment bound by reversing the prescribed maps. Equation (6) of Theorem 2 applied to $j\ge2$ needs no restriction on fixed points. Including the deterministic long-cycle bound yields
$$
E_{\pi}E_{Q^{[n]}} L_{\pi,\theta} L_{\tau,-\theta}\le 1+o(1)
$$
uniformly in the trial. By Markov and a union bound the probability of any wrong-sign crossing under the true data law is at most $(1+o(1))|\operatorname{supp}\mathcal M|e^{-H-a}=o(1)$.

This gives the reverse simulation. When $q_\theta$ depends on the sign, a blank can tilt the posterior and must be retained.

## 5. Interpretation and closest precedents

There are three scales in this calculation. $d_\theta$ measures information in the correctly paired values, the log support is at least $H-\log2$ by the assignment bound, and $\sqrt{v_\theta}$ measures fluctuations. The construction achieves log support at most $H+O(\log k+\log\log n)$, enough at the fluctuation scale. The critical experiment can remain between no information and full information. Uniformity of all the specified small assignment probabilities generally leaves the joint support unresolved.

The normal approximation at a likelihood threshold has precedents. [Watanabe and Hayashi, Theorem 2](https://arxiv.org/pdf/1404.5507#page=2) analyze second-order channel resolvability. [Chen and Cao](https://arxiv.org/abs/2612.05113) study output mixtures of local channel perturbations with random codebooks. The [graph-based comparison](https://arxiv.org/abs/2612.02241) and [broken-sample results](https://arxiv.org/abs/2503.14619) are relevant to the observation model. The proposed contribution here is the comparison of **the entire decision experiment** at the boundary, uniformly over matching laws with an upper bound on local assignment probabilities, and the reverse comparison under the small support condition. The proof uses special properties of the permutation cycles, including the joint limit of the two likelihoods in Section 3. No priority or peer-review claim is made.


### 5.1 Two reductions that narrow the novelty question

We do not claim that the form of the three-outcome experiment, or the existence of a good sparse construction, is new. Both have simple explanations in earlier theory. The following derivations spell out what those explanations cover.

**Independent scores.** Consider $M$ independent standard normal scores, with one uniformly chosen score shifted by $\theta\mu_\theta$ under sign $\theta$. Set $u=\sqrt{2\log M}$ and $\mu_\theta=u+c_\theta$ for fixed constants $c_\theta$. The likelihood is the average of $\exp(\theta\mu_\theta X_i-\mu_\theta^2/2)$. [Kabluchko and Klimovsky, Theorem 4.8](https://arxiv.org/pdf/1201.5098#page=26) give a stronger fluctuation result for the underlying random energy sum. Here is a direct proof of the comparison needed in this special case.

Discard each summand when $\theta X_i>u$. Under the unshifted reference the truncated average has mean $\Phi(-c_\theta)$ by change of measure. Its variance is bounded by

$$
M^{-1}\exp(\mu_\theta^2)\Phi(u-2\mu_\theta)
\le\frac{\exp(-c_\theta^2)}{\sqrt{2\pi}(u+2c_\theta)}
\longrightarrow0.
$$

The inequality is the normal tail bound for sufficiently large $M$. The same subprobability decomposition as in Section 4 simulates the scores from a reveal with probability $\Phi(c_\theta)$. For the reverse, scan both tails at $u$. A crossing by any unshifted coordinate has probability at most $2M\Phi(-u)=o(1)$ over all such coordinates. The shifted coordinate crosses on the correct side with probability $\Phi(c_\theta)$ and on the wrong side with vanishing probability. This already allows an informative blank. In the matching experiment distinct likelihoods reuse the same observations. The displayed variance argument no longer applies.

**A random family of assignments.** Take the uniform random codebook of [Theorem 2, Section 2.3](wave-permutation.md). Regard a permutation as channel input. The conditional output has distribution $W_\pi=(P_{\pi,+}+P_{\pi,-})/2$, where $P_{\pi,\theta}$ is the linked experiment at that permutation and sign. Write $R$ for the marginal under a uniform permutation and $Q_0$ for independent lists. Theorem 1 gives $\operatorname{TV}(R,Q_0)\to0$.

Write $\iota(\pi;x)=\log(dW_\pi/dR)(x)$. With the true index and sign, $\iota=\log L_{\pi,\theta}+O_P(1)$. In fact $dW_\pi/dP_{\pi,\theta}$ on the true support is bounded below by $1/2$ and has expectation at most one, interpreting the derivative as the absolutely continuous part. The remaining log term $\log(dR/dQ_0)$ tends to zero in probability under $Q_0$, hence also under each sign after averaging over the actual permutation. The latter mixtures converge to $Q_0$ separately. All these likelihood statements concern the random codebook before selecting an instance.

Use the threshold $\log N+a$ for $N$ codewords, with $a\to\infty$ and $a=o(\sqrt H)$ at the boundary. The [random coding proof of Shannon's bound](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/83c18c0b0ff3d650e8734b7bc678a2fd_MIT6_441S16_chapter_15.pdf#page=3) bounds the expected chance of any wrong index crossing by $e^{-a}$ under the fair mixture. Each wrong codeword is independent of the output, and integrating $\exp(\iota)$ then gives one. This also gives a vanishing bound for each sign. Conditional on any true permutation, the true crossing probability is the same by relabeling. It tends to one above the transition for $a$ small compared with the information gap, and is $q_\theta+o(1)$ at the boundary. Once the true index is recovered, the aligned pairs admit a consistent sign test by Theorem 1 applied to singleton blocks, since $n\delta^2\to\infty$. Its unconditional error also bounds the probability of an error jointly with a correct index. Return a blank without a unique crossing.

Markov's inequality for the wrong-index probability and the simultaneous concentration of tuple counts in Theorem 2 give a deterministic family satisfying both requirements. This establishes existence. For a prescribed family, the same wrong-index averaging argument is unavailable. [Yagi, Lemma 2](https://arxiv.org/pdf/1701.08362#page=3) also gives a support-size bound for detecting a mixture against a reference. Distinguishing the opposite sign still needs an additional argument. The swap probability condition of [Ghazi et al., Definition 1.2](https://arxiv.org/pdf/2308.14733#page=2) forces full support for finite distortion, whereas here small families are allowed.

**What remains to check independently.** The argument in Sections 2 and 3 gives the common subprobability part for *every* admissible matching law, including large families with dependent scores. Section 4 gives the reverse for *every* such law meeting (1), without selecting a codebook. The two-direction comparison controls all bounded losses, and Section 6 fixes a particular pair of error requirements. These are the narrow claims we would submit for mathematical scrutiny. A literature search cannot certify priority.

### 5.2 A closer precedent with dependent scores

**Critical detection with overlapping scores.** The closest proof precedent we found is [Goswami and Mukherjee, Theorem 2.6](https://arxiv.org/pdf/2605.31583#page=11) (2026 preprint). For a fixed-size elevated Gaussian submatrix they obtain a limiting minimax sum of testing errors of $1/2$ at criticality. Their [Proposition 4.2](https://arxiv.org/pdf/2605.31583#page=15) and [Section 7](https://arxiv.org/pdf/2605.31583#page=27) use a truncated mixture with mean $1/2$ and vanishing variance even though candidate scores overlap.

**Our deduction from their argument.** In an $N\times N$ array of independent standard normals let $S$ be a uniformly chosen $m\times m$ submatrix for fixed $m$. Write $Z_S$ for its sum divided by $m$ and $u=2\sqrt{m\log N}$. Shift the entries of $S$ equally so $E Z_S=\theta(u+c_\theta)$ for fixed $c_\theta$. Retaining likelihood terms with $\theta Z_S\le u$ gives null mean $\Phi(-c_\theta)$. The diagonal contribution to the variance is $O_{m,c_\theta}(1/u)$ by the normal tail bound. For overlap of $a$ rows and $b$ columns with $0<\rho=ab/m^2<1$, the joint Gaussian tilt and the $O_m(N^{-a-b})$ overlap probability bound the contribution by

$$
\exp\{[4m\rho/(1+\rho)-a-b]\log N+O(\sqrt{\log N})\}.
$$

This vanishes since $a+b\ge2m\sqrt\rho>4m\rho/(1+\rho)$. Disjoint scores are independent. The truncated mixture thus supplies the common part. Scanning both signs at $u$ has vanishing null crossing probability, which also bounds wrong-sign crossings under the shift. The true score crosses with probability $\Phi(c_\theta)$, giving the signed reveal experiment by Section 4.

**Scope of Theorem 3.** Independent-coordinate results such as [Choi, Patil and Rinaldo, Eq. (12) and Theorem 4](https://arxiv.org/pdf/2610.41995#page=19) (preprint) reduce the full second moment to support overlap. Here two matchings reuse endpoint observations. For independent fair signs and $K(x,y)=1+\delta xy$, identity and swap on two rows share no links yet their likelihood cross-moment is $1+\delta^4$. The specific claims for review are uniform concentration of the common part under the $k$-link cap and reverse simulation for every admissible family satisfying (1), including control of opposite-sign crossings.

## 6. Consequence for the two MAE targets

Return to the [shifted two-station example](wave-blocks.md). In one high training block the units are independent events with a common high label. Let $\beta\to0$ be the training coefficient, keeping the deployment magnitude response and noise fixed. The sign symmetry implies $q_+=q_-=q$. Denote the weighted achievable excess at posterior mean $w$ by $j_u(w)$ as in the [Gaussian calculation](wave-gaussian.md). For the three-outcome experiment the smallest possible maximum excess among the two expected MAEs in each of the two populations is exactly

$$
V_{\mathrm{rev}}(q)=\max_{0\le u\le1}
\{(1-q)j_u(0)+qj_u(1)\}.
$$

The posterior mean is zero on a blank and a known sign otherwise. The same symmetry, compactness and minimax argument applies. For every $u<1$ we have $j_u(0)>j_u(1)$ by the distinct median cutoffs, and $u=1$ cannot maximize. Thus the function is continuous and strictly decreasing. The weighted excess at $u=0$ vanishes without a reveal and is strictly negative at any positive reveal probability. At zero signal the reference has no strictly better feasible competitor under the overall bound and misses the high requirement. With a known sign both targets are strictly attainable. At the unique crossing, an interior maximizing weight forces every successful rule to meet both limits exactly at both signs.

The [certificate](../results/wave/boundary.csv) gives

$$
0.2043<q_*<0.2047,\qquad -0.827<\Phi^{-1}(q_*)<-0.824 .
$$

Use the [same deployment law and reference](wave-mean.md). The code takes a fixed tilt $\tau=0.248658$ and $\lambda=0.01(e^\tau-1)$, located using exploratory integration to choose proof parameters. For a blank use the tilted median under the equal mixture. For an explicit sign use the corresponding tilted median. The [integer calculation](../experiments/wave_boundary.py) averages over the two context signs and then weights the blank and known cases by the appropriate probabilities. The same single-record integral, jump and midpoint bounds as in the [previous Gaussian calculation](wave-gaussian.md) apply. The chord approximation is unnecessary here.

* At $q=0.2043$, the optimal weighted excess $R-R_0+\lambda(T-0.95T_0)$ exceeds $4.56\cdot10^{-8}$ under the fair prior, ruling out any successful rule.
* At $q=0.2047$, the displayed median policy is symmetric. In each sign world its overall slack exceeds $2.41\cdot10^{-8}$ and its high-target slack exceeds $4.66\cdot10^{-6}$.

**Translation to weak links.** In this example $d_\theta=n\beta^2+O(n\beta^4)$ and $v_\theta\sim2n\beta^2$. Indeed the two independent directions each have log likelihood $\theta\beta Z u'-\log\cosh(\beta u')$. Their first term has expectation $\beta^2$ under correct linking. Use $x^2/2-x^4/12\le\log\cosh x\le x^2/2$ and bounded fourth moments for the second term. For instance, let $H=o(n^{2/3})$ and $n\beta^2=H+t\sqrt{2H}$ for fixed $t$. The exact standardized strength then tends to $t$ and $q\to\Phi(t)$.

For a single block, if $\Phi(t)<q_*$, the two expected requirements are eventually impossible under **every** allowed law. If $\Phi(t)>q_*$, they are eventually possible under the small-support laws in Theorem 3. To see this, clip the predictions to the bounded label interval and use the two simulations. Strict slack survives sufficiently small total variation error. There is no assertion about the exact finite-sample crossing or efficiency of the scans. For two equal blocks with independent hidden matchings of this kind, substitute $1-(1-q)^2$ for $q$ because at least one reveal suffices and the two simulations compose with additive error. The count $n$ in the formula for $t$ then refers to each block separately. At $t=0$ the optimal single-block reveal probability tends to one half, whereas the test on fully uniform permutations remains impossible. The local assignment condition alone would not tell these examples apart.

~~~sh
python -B -S -W error -m experiments.wave_boundary --verify
python -B -W error -m unittest discover -s tests -p test_wave_boundary.py
~~~

The [finite checks](../tests/test_wave_boundary.py) enumerate small observation spaces and independently integrate the policy. The first Mac test attempt raised floating-point warnings on matrix products of positive arrays. Direct summation and explicit tensor contractions passed the same checks with warnings promoted to errors. The numerical certificate uses separate rational and interval calculations. The equivalence result rests on the proof.
