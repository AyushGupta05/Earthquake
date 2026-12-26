# How much local randomness suffices to hide a weak association?

[Study plan](wave-blocks-plan.md) · [Prediction question](wave-blocks.md) · [Computational checks](../experiments/wave_blocks.py)

This working result is about the law of two lists with missing correspondence. There are two distinct problems.

* If a shared key leaves $B$ possible matching blocks, each with uniform correspondence inside it, what could be inferred from the lists? Under weak association, each occupied block has the first-order value of one linked pair, regardless of its size.
* When does knowing that every small group of assignments looks uniform justify treating all the links as hidden? Under a precise condition below, the answer depends on the total information in the **linked** observations. Matching each row's chance of retaining a peer can miss essentially all the evidence available from their joint arrangement.

The results concern optimal statistical decisions with knowledge of the sampling law. They supply no efficient procedure in general. In particular the converse in the second result can involve a very large search.

## Common setting

For each sample size $n$, let $Q_n=\mu_n\otimes\nu_n$ be a product law on standard Borel spaces. One linked pair has these same two marginals and density $K_{\theta,n}$ relative to $Q_n$, for unknown $\theta\in\{-1,1\}$. The learner knows the two alternatives. Suppress $n$ in subscripts. Assume

$$
K_\theta=1+\theta\delta h+o_{L^2(Q)}(\delta),\quad
\delta>0,\quad \delta\to0,\quad E_Q h^2=1,\quad E_Q[h\mid X]=E_Q[h\mid Y]=0.
\tag{1}
$$

Assume uniform integrability of the squares $h^2$ across the sequence of experiments. Bounded fourth moments suffice. The shape $h$, both marginals and the remainder may vary with $n$. The sign is the only unknown. A single-record marginal contains no evidence of the sign.

Draw a permutation $\pi$ from a known law independent of the sign and of all pair measurements. Conditional on $\pi$, $(X_i,Y_{\pi(i)})$, $1\le i\le n$, are independent linked pairs. The observation is the pair of **indexed** lists. With a uniform matching the index order has no meaning. With a constrained assignment it can encode a known design. All risks average over the sampled matching. A statement about this model need not hold for a fixed adversarial permutation or for an exchange chosen after seeing the pair values.

Write $Q^{[m]}=\mu^{\otimes m}\otimes\nu^{\otimes m}$ for the law of independent lists of size $m$. Total variation (TV) is half the integrated absolute density difference. For a fixed permutation write $L_{\pi,\theta}=\prod_i K_\theta(X_i,Y_{\pi(i)})$. Averaging gives the likelihood of the observed lists under the corresponding matching law.

## 1. Independent blocks of arbitrary size

**Theorem 1.** Let the $n$ pairs be divided into $B=B_n$ known nonempty blocks of arbitrary positive sizes, each with an independent uniform hidden matching. Under (1) and uniform integrability of $h_n^2$ the experiment is asymptotically equivalent, in Le Cam distance, to observing

$$
G\sim N(\theta\delta\sqrt B,1).
\tag{2}
$$

Equivalence here means that a randomized transformation in each direction reproduces the other observation law up to TV tending to zero, simultaneously at both signs. The conclusion holds along **every** sequence of block sizes. The analogous result when the links are disclosed takes $B=n$. In a bounded decision problem the attainable risks then differ by a vanishing amount. This statement does not compare the rate of convergence of exponentially small errors.

The tail assumption matters. Let $X$ be zero except for mass $1/(2n)$ at each of $-1,1$, and $Y$ a fair sign. Take $h=\sqrt nXY$, $\delta=1/\sqrt n$ and $K_\theta=1+\theta XY$. Equation (1) holds exactly. With all links disclosed, a single nonzero $X$ reveals the sign. If no such observation occurs, the data are uninformative. The limiting worst-sign error is $1/(2e)$, different from $\Phi(-1)$. This sequence violates uniform integrability.

### Orthogonal expansion

Within one block of size $m$ write $f=K_\theta-1$. Expand the uniform average of $\prod_i(1+f(X_i,Y_{\pi(i)}))$ by the number $j$ of selected edges. The term of order $j$ is

$$
U_j=\binom mj^{-1}\sum_{|I|=|J|=j}
\frac{1}{j!}\sum_{\eta:I\to J\ \mathrm{bijective}}\prod_{i\in I} f(X_i,Y_{\eta(i)}).
$$

Different index-set pairs $(I,J)$ are orthogonal under $Q^{[m]}$ because some variable present in just one has conditional mean zero in its sole factor. Each product has norm $\|f\|_2^j$. Averaging over bijections cannot increase this norm. Counting index sets proves $\|U_j\|_2^2\le \|f\|_2^{2j}$, including $U_0=1$. This uses the classical expansion for uniform broken samples, see [Bai and Hsing, p. 535](https://dept.stat.lsa.umich.edu/~thsing/papers/Link.pdf#page=8).

The degree-one map $H_m(h)=m^{-1}\sum_{i,l}h(X_i,Y_l)$ is an isometry for any kernel centered in both arguments. Hence the block likelihood has the representation

$$
L_{m,\theta}=1+\theta\delta H_m(h)+R_{m,\theta},\quad
E R_{m,\theta}=0,\qquad
E R_{m,\theta}^2
\le \|f-\theta\delta h\|_2^2+
\frac{\|f\|_2^4}{1-\|f\|_2^2}=o(\delta^2)
$$

uniformly in $m$, for large $n$. All expectations in this argument use independent lists.

For a bounded, doubly centered kernel $g$ the fourth moment of $H_m(g)$ is at most $9E_Q g^4$. In the fourth-power expansion a singleton index on either side gives zero. All surviving terms are covered by the three possible pairings on each side, with at most $m^4$ assignments per pair of pairings. Bound each product by Hölder. For $h$ in (1), truncate at a fixed height and subtract the two conditional means, adding the grand mean back. This is the orthogonal projection onto doubly centered kernels. The $L^2$ error can be made uniformly small by uniform integrability. By the isometry the same is true for $H_m$. This proves uniform integrability of $H_m(h)^2$ over the triangular array.

### Limit of the complete likelihood

Suppose first $B\delta^2\to s^2<\infty$. Under independent lists the $B$ block terms are independent. Write $H_j$ for the corresponding degree-one scores. Lindeberg's condition follows from the uniform tail bound just proved. Thus $\delta\sum H_j\Rightarrow sZ$ for $Z$ standard normal, including the degenerate limit by the variance bound when $s=0$. Also $\delta^2\sum H_j^2\to s^2$ in probability by truncation and the variance bound on the truncated sum. The maximum $|\delta H_j|$ tends to zero in probability by the same tail bound. For either sign the sum of squared remainders tends to zero in mean and the sum of the remainders tends to zero in mean square. Taylor expansion of the log on the event of small maximum, with Cauchy-Schwarz on the quadratic cross term, gives jointly

$$
\log L_{\theta}=\theta\delta\sum_j H_j-\tfrac12 B\delta^2+o_P(1).
$$

The two likelihoods converge in distribution under the independent reference to $(e^{sZ-s^2/2},e^{-sZ-s^2/2})$. Their second moments are bounded by $(1+O(\delta^2))^B$ by independence and the expansion. To see that this gives both directions of the decision comparison, couple the two-component likelihood vectors under their reference laws to converge almost surely, hence also in $L^1$. Lift the coupling to the observations by their regular conditional laws. Each conditional simulation in this coupling changes the sign law in TV by at most half the corresponding mean absolute likelihood difference. The normal observation with mean $\theta s$ can be replaced by (2) at vanishing TV cost.

If $B\delta^2\to\infty$, for every fixed $M>0$ retain just $\lfloor M^2/\delta^2\rfloor$ blocks. Their optimal worst-sign error tends to $\Phi(-M)$ by the finite case. Since $M$ is arbitrary, the full data allow consistent sign estimation. So does (2). In either direction estimate the sign and then sample from the other experiment at that sign. The error is at most the probability of a wrong sign. Taking subsequences covers oscillating $B\delta^2$. No bound in the proof depends on the largest or smallest block.

## 2. A sharp threshold for nearly uniform assignment probabilities

In one block let $1\le k=k_n\le n$. Write $(n)_j=n(n-1)\cdots(n-j+1)$. Say the matching law obeys the order-$k$ bound if for **all** distinct input indices $i_1,\ldots,i_k$ and distinct output indices $l_1,\ldots,l_k$,

$$
P\{\pi(i_a)=l_a,\ 1\le a\le k\}\le 2/(n)_k.
\tag{3}
$$

The same bound at lower orders follows by summation. Two can be replaced by any fixed constant larger than one. This controls even very unlikely assignments in relative terms. Matching just the mean number of broken pairs, or having small additive errors in these probabilities, is weaker.

**Theorem 2.** Under (1) and uniform integrability of $h_n^2$ put $b_n=n\delta^2/(2k\log n)$, using natural logarithms.

* If $\limsup b_n<1$, **every** matching law satisfying (3) makes each observed sign law approach independent lists in TV. No sign test can outperform guessing by a nonvanishing amount under the equal prior.
* If $\liminf b_n>1$, there **exist** known matching laws with every probability in (3) between $(1-1/\log n)/(n)_k$ and $(1+1/\log n)/(n)_k$ for all sufficiently large $n$, for which the worst-sign testing error vanishes. The fully uniform law still loses all sign information by Theorem 1.

The threshold concerns what a bound on low-order assignment probabilities can guarantee, uniformly over laws. The [critical regime](wave-boundary.md) requires the exact linked information and its fluctuations. The positive result uses indexed lists with meaningful restrictions on their joint arrangement. If an observer independently randomizes the order of either list completely and discards the key, the second construction loses its advantage.

### 2.1 Truncation when the linked information is small

Fix either sign and write $r=\|K_\theta-1\|_2^2=\delta^2(1+o(1))$. Under the linked distribution a single log likelihood has mean $\delta^2(1+o(1))/2$ and variance $O(\delta^2)$. Indeed for $x\ge-1$, with limits at $-1$,

$$
0\le(1+x)\log(1+x)-x\le x^2,\qquad (1+x)\log^2(1+x)\le C x^2.
$$

The first ratio to $x^2$ tends to $1/2$ at zero. The second is bounded by continuity and its endpoint limits. The squares $((K_\theta-1)/\delta)^2$ are uniformly integrable by (1) and the assumed integrability of $h^2$. Integrate with $x=K_\theta-1$ to get the assertions.

Replace $k$ if necessary by $\min(k,\lceil n/\log n\rceil)$ since this preserves (3) and the strict upper-regime assumption when $\delta\to0$. In particular $k=o(n)$. Fix $\eta>0$ so that eventually $n\delta^2/2\le(1-2\eta)k\log n$. Set $L_{\pi,\theta}$ to zero when its logarithm exceeds $A=(1-\eta)k\log n$. Denote the remaining likelihood by $L_\pi^*$. Conditional on the true permutation the log is a sum of $n$ independent terms. Chebyshev's inequality under the linked law gives $E_{Q^{[n]}}L_\pi^*=1-o(1)$ uniformly in $\pi$. Here $k\log n\to\infty$ even if $k=1$.

For two independent matchings $\pi,\tau$ let $C_j$ count cycles of length $j$ of $\sigma=\pi^{-1}\tau$. The usual cycle identity and a norm bound yield

$$
E_{Q^{[n]}} L_\pi^* L_\tau^*
\le \min\left(e^A,\ \exp\Big(\sum_{j=1}^n r^j C_j\Big)\right).
\tag{4}
$$

The first bound uses $L_\pi^*\le e^A$ and $E L_\tau^*\le1$. For the second remove truncation, relabel and integrate independently around each cycle. If $F$ is the integral operator of $K_\theta-1$ from the right $L^2$ space to the left, the cycle integral is $1+\operatorname{tr}[(FF^*)^j]$. The constant part is orthogonal to $F$ on both sides. As $\operatorname{tr}(FF^*)=r$, this is at most $1+r^j\le e^{r^j}$. This is the likelihood calculation used in the [broken sample literature](https://arxiv.org/abs/2503.14619).

### 2.2 Controlling all short cycles with only (3)

Conditioning on $\pi$ shows that $\sigma$ satisfies (3) as well. Counting ordered collections of $a$ disjoint $j$-cycles gives

$$
E(C_j)_a\le 2/j^a,\qquad 1\le ja\le k.
\tag{5}
$$

There are $(n)_{ja}/j^a$ such collections and each prescribes $ja$ assignments. In particular with $D=\lfloor n/16\rfloor$,

$$
e^A P(C_1>D)\le 2 e^A/(D)_k=o(1)
$$

since $(D)_k\ge(n/32)^k$ for large $n$. This is where truncation yields the constant in the threshold. An unrestricted second moment can be dominated by permutations with many fixed points.

On $C_1\le D$, cycles of length greater than $k$ contribute at most $n r^{k+1}/(k+1)=o(1)$ to the exponent. When $k\ge\log n$ this follows from $r\to0$. For smaller $k$, eventually $nr\le3k\log n$ and $nr^2\to0$.

For $1\le j\le k$, let $h_j=\lfloor k/j\rfloor$, $v_j=(2r)^j$ and $N_j=\lfloor n/j\rfloor$, except $N_1=D$. For $C=C_j,\ h=h_j,\ v=v_j,\ N=N_j$, (5) and the binomial theorem imply

$$
E[e^{vC}\mathbf1_{\{C\le N\}}]
\le 1+2\{\exp((e^v-1)/j)-1\}
 +\frac{2e^{vN}}{j^h(N)_h}.
\tag{6}
$$

Indeed expand $(1+(e^v-1))^C$. At degrees below $h$ apply (5) directly for positive degrees. For $a\ge h$ and $C\le N$ use $\binom Ca\le\binom Na(C)_h/(N)_h$ before summing. The last term vanishes uniformly in $j$. For $j=1$, $vN\le nr/8\le3k\log n/8$ and $(N)_k\ge(n/32)^k$. For $j\ge2$ we have $jh\ge k/2$, $j^h(N)_h\ge(n/2)^h$ for large $n$ since $k=o(n)$, and

$$
vN\le4r^2 n/j\le24r h\log n=o(h\log n).
$$

Since $\max_j v_j\to0$, each right side of (6) is bounded by $1+o(1)$ uniformly. Apply Hölder to the short-cycle product with exponents $2^j$, inserting a factor of one for the remaining reciprocal weight. The factor for $j=1$ carries the indicator $C_1\le D$. This bounds the expected untruncated exponential on that event by $1+o(1)$. Combining (4) with the exceptional event bound gives $E_{Q^{[n]}}[(E_\pi L_\pi^*)^2]\le1+o(1)$. Its first moment tends to one. The average truncated likelihood tends to one in $L^2$ and the discarded part has vanishing $L^1$ norm, proving the TV result.

### 2.3 A sparse law which passes the assignment checks

Now suppose $\liminf b_n>1$. Take
$N=\lceil12(n)_k k(\log n)^3\rceil$
independent uniform permutations and use the empirical law on these permutations, including any repeats. For fixed ordered input and output tuples, the number of matches is binomial with mean $N/(n)_k$. The multiplicative Chernoff bounds give probability at most $2n^{-4k}$ of a relative deviation exceeding $1/\log n$. There are at most $n^{2k}$ constraints. Hence a law satisfying the two-sided bounds exists on at most $N$ permutations. Fix it in advance and let the observer know it. We have
$\log N\le(1+o(1))k\log n$ uniformly for $k\ge1$.
The learner has no oracle for which permutation was drawn.

Choose $0<\epsilon<1/6$ small enough that $(1-3\epsilon)^2\liminf b_n>1$. Choose a uniformly bounded, doubly centered $g$ with $\|g-h\|_2\le\epsilon$ and $\|g\|_2\le1$. The truncation and projection used above give such kernels. For every permutation $\tau$ in the support form

$$
S_\tau=\sum_{i=1}^n g(X_i,Y_{\tau(i)}).
$$

Choose the sign of the score with largest absolute value, breaking ties arbitrarily. Conditional on the actual matching $\pi$, the mean of $\theta S_\pi$ is at least $n\delta(1-\epsilon-o(1))$ by (1). Its variance is $O(n)$, so it exceeds $n t$ with probability tending to one for $t=(1-3\epsilon)\delta$. We used $n\delta^2\to\infty$.

For every trial $\tau$, the mean of $\theta S_\tau$ is nonnegative. Each correct edge has positive signed expectation and a wrong edge joins independent observations. Uniformly in $\tau,\pi$ and the sign, we show

$$
E_{\pi,\theta}\exp(-t\theta S_\tau)\le
\exp\{(1+o(1))nt^2/2\}.
\tag{7}
$$

This gives $P_{\pi,\theta}(-\theta S_\tau\ge nt)\le\exp\{-(1-o(1))nt^2/2\}$. The union bound over at most $N$ candidates tends to zero by the choice of $\epsilon$, even with dependent scores. This proves consistency.

### 2.4 Proof of (7) with dependent edges

Treat each true pair as an independent unit. Each summand uses the units at $i$ and $\pi^{-1}\tau(i)$. The dependence graph is a union of cycles with at most two neighbors per term. Each term has variance at most $1+o(1)$ uniformly. The covariance of distinct neighbors is $o(1)$ uniformly. Under independent lists the two terms use disjoint coordinates, with zero covariance, and at most three independent pair laws change. Each law changes in TV by $O(\delta)$ by (1), and the terms are uniformly bounded.

Take an integer $L\to\infty$ with $tL\to0$. On each cycle of length $d\ge L$, remove $\lfloor d/L\rfloor$ indices as evenly spaced as possible under a uniformly random rotation, independently of the observations. The largest spacing is at most $2L$. Keep all of each shorter cycle. The retention probability $w_i$ of every term is at least $1-1/L$. For fixed observations, replacing each retained term by that term divided by $w_i$ and summing gives the original score in expectation over removals. Jensen bounds its exponential by the average of those of the reweighted sums.

Conditional on the removals the reweighted sum separates into independent components of at most $2L$ terms each. Its signed mean is nonnegative term by term. The sum of the component variances is at most $(1+o(1))n$ by the neighbor bounds and the weights. For a centered component $D'$, $|tD'|=o(1)$ uniformly, so Taylor's formula gives

$$
E e^{tD'}\le 1+\tfrac12 t^2 e^{\|tD'\|_\infty}E[(D')^2].
$$

Multiply and average over removals to obtain (7). The bound uses the correct leading variance without assuming that edges from a wrong matching are independent.

### 2.5 What if the probabilities must be exact?

The impossibility proof still applies with exact uniformity on every $k$-tuple. For a general $k$ we can give a factor-two bound on the opposite side. Represent a permutation by its matrix of indicators for mappings of ordered $k$-tuples. The uniform matrix is in the convex hull of these matrices in dimension at most $(n)_k^2$. By Carathéodory it is realized by a probability distribution on at most $(n)_k^2+1$ permutations. This classical small-support argument appears in [Alon and Lovett, p. 4 of the PDF](https://toc.ilab.sztaki.hu/articles/v009a015/v009a015.pdf#page=4). The same maximum-score argument now succeeds if $\liminf b_n>2$, choosing $\epsilon$ small enough that $(1-3\epsilon)^2\liminf b_n>2$. This leaves a gap for arbitrary exact $k$.

For $k=1$ use a uniform cyclic shift on $n$ symbols. For $k=2$ on a prime number of symbols use all maps $x\mapsto ax+b$ modulo that prime with $a\ne0$. There is exactly one affine map for each prescribed pair of distinct images of two distinct symbols. For $k=3$ and $n$ one more than a prime use the [fractional linear maps on the corresponding projective line](https://abel.math.harvard.edu/~elkies/M122.23/proj.html). Each ordered triple of distinct symbols can be sent to $(0,1,\infty)$ by such a map. For finite entries $(u,v,w)$ use $(x-u)(v-w)/((x-w)(v-u))$ and use limits for an infinite entry. Only the identity fixes all three canonical symbols. Hence prescribing any ordered triple of images determines one map. In each construction the support size is $(n)_k$, which gives the constant one on these size sequences even with exact uniformity.

## 3. Scope

When assessing a negative control, ask which arrangements remain possible. Theorem 2 compares laws of hidden permutations given the available indices. A procedure that permutes actual training groups and fits a particular learner presents a different statistical experiment. Model restrictions, exposure to magnitudes or station context, multiple records per station, the eligibility screen, and the sampling of entire earthquake sequences all matter. These bounds do not measure the strength of the actual empirical shuffle.

For related work, [Bai and Hsing](https://doi.org/10.1007/s00440-004-0384-5) and [Jiao, Wu and Xu](https://arxiv.org/abs/2503.14619) treat broken samples. [Bi, Schmitzer and Stier](https://arxiv.org/abs/2602.09833) study parametric estimation over independent batches, with rates uniform in the common batch size. [Gong, Wu and Xu](https://arxiv.org/abs/2611.29186) study detection and estimation of hidden linear dependencies. [Elimelech and Huleihel](https://arxiv.org/abs/2302.03380) and [Paslev and Huleihel](https://arxiv.org/abs/2311.05874) analyze detection in unlabelled databases. The single-block Fisher information at independence is classical in the Gaussian case, as recorded by [Chan and Loh, p. 1039](https://www3.stat.sinica.edu.tw/statistica/oldpdf/A11n45.pdf#page=9).

**Closest supervised comparison.** [Chen, Gentile, Kaplan and Koren](https://arxiv.org/abs/2612.02241) describe a candidate graph, with effective sample size given by the energy of a minimum flow. Each complete balanced block contributes exactly one, also for unequal block sizes. Their [unequal-block argument](https://arxiv.org/pdf/2612.02241#page=75) uses the corresponding chi-square calculation. We do not claim the count itself. The present limit compares both directions of the full binary decision experiment. In Theorem 2 even the entire candidate graph can be identical between the two examples. The learner knows a distribution over **joint matchings**. These examples do not contradict a guarantee based on the graph alone.

**Overlap and thresholds.** [Wu, Xu and Yu](https://arxiv.org/pdf/2008.10097#page=20) already control fixed points by a conditional second moment in correlated graph testing. [Niles-Weed and Zadik](https://arxiv.org/pdf/2007.11138#page=4) study a related twice-log-support threshold in Gaussian estimation. [Romanov, Bendory and Ordentlich](https://arxiv.org/pdf/2007.11482#page=10) derive a sharp cyclic template threshold. The small support examples here exploit a related search cost. The converse needs a bound that applies to every law obeying (3), including those with very large support.

Small-support permutation families, likelihood expansions, truncation and the decision comparison framework all have precedents. The specific claims for review are the local comparison in Theorem 1 under arbitrary block sizes and the threshold in Theorem 2 under the relative assignment bound. Priority is unresolved.
