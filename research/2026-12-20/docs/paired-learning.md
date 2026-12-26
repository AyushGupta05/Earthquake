# Estimating a change in extreme error without estimating either absolute risk

[Study plan](protocol-249.md) · [Mixtures and the shortfall band](paired-shortfall.md) · [Earthquake application](class-results.md)

When a forecast changes by at most .05 magnitude, its absolute error changes by at most .05. The original error might occasionally be 3 or 4. Can uncertainty about the **change in the mean of the worst 1%** depend only on .05? The records in that 1% can change, so taking an ordinary confidence bound on the differences restricted to yesterday's worst cases is unsafe.

We propose that the answer is yes, including when both standalone tail risks are infinite. The key is to follow **the ranking of the losses along the whole path from one to the other**. Below are explicit bounds for a fixed comparison, simultaneous comparisons and a continuum of prediction rules. The simultaneous bound has conservative constants. We do not attach it retrospectively to the repeatedly reused earthquake panels.

## A contrast defined before taking any expectations

Let A and B be nonnegative, finite almost surely, on a common probability space and $|A-B|\le d$ almost surely. We use upper tail mass $0<p\le1$, so p of .01 gives the worst 1%. For the lower generalized inverse $Q_X$ of a loss distribution define
\[
 C_p(A,B)=\frac1p\int_{1-p}^1 (Q_A(u)-Q_B(u))\,du .
\]
The integrand has magnitude at most d. Indeed $B-d\le A\le B+d$ and quantiles preserve order and translation. This is a difference of expected shortfalls when both are finite, and a specified extension otherwise. Common upper clipping at K gives a difference of finite shortfalls converging to this contrast by dominated convergence. No subtraction of infinite numbers is needed.

There is a useful threshold formula. Define
\[
 F_X(t)= t+\frac1p E[(X-t)_+-B], \qquad X\in\{A,B\},\quad t\ge0.
\]
The centered integrand is bounded by $d+t$. Then $C_p(A,B)=\min_t F_A(t)-\min_b F_B(b)$. For bounded losses this follows by cancelling the common term. For general losses clip both at K, also using the clipped B as the center. A finite threshold for each loss with $P(X>t)\le p\le P(X\ge t)$ minimizes both the original and, for large K, the clipped objective by the one-sided derivatives. Pass to the limit at those thresholds. This argument also covers p = 1 with t = 0.

For finitely many populations and every mixture of them, one can choose a common compact threshold interval for all $p\ge l>0$. Take the upper endpoint so far out that each population has less than l above it for both losses. Thus the [paired support theorem](paired-shortfall.md#formulation) survives this extension using the centered functions. The centering is linear in the population law and cancels in each comparison.

## Follow the upper ranks

Set $V=A-B$ and $Z_s=B+sV$, $0\le s\le1$. Let $T_s$ be a selector for the top p fraction of $Z_s$. It equals 1 strictly above an upper quantile, 0 strictly below it and a common fraction in $[0,1]$ on ties, so $E T_s=p$. Then
\[
           C_p(A,B)=\int_0^1 \frac{E[V T_s]}{p}\,ds .                    \tag{1}
\]

To see this, use the centered threshold formula for $Z_s$ as well. Its minimum is convex in s by joint convexity in the threshold and s. It is d-Lipschitz by the quantile comparison. At an optimal threshold the selector is a valid slope of the positive part, with mean p. The supporting inequality in the two variables gives a subgradient in s of $E[V T_s]/p$ because the coefficient of the threshold vanishes. A convex Lipschitz function on a compact interval equals its initial value plus the integral of its derivative. The subgradient agrees with that derivative almost everywhere. This proves (1) with or without atoms. For measurability one can always take the lower quantile, with zero fractional part when no mass is tied, and zero threshold at p = 1.

Here is an example of why ranks must change. For two equally likely records take $B=(2,1)$, $A=(1,2)$ and $p=1/2$. The old worst observation improves by one unit. The new worst observation deteriorates by one unit. Their upper-tail contrast is zero. Along (1) the active record changes halfway.

## A bound for one fixed comparison

For one population observe independent random probability measures $P_g$, with fixed positive weights $w_g$ summing to one, $\widehat P=\sum_g w_gP_g$ and $P=E\widehat P$. A group may contain an entire earthquake sequence, with arbitrary dependence between stations. The measures concern the **paired** observations. Put $W=\max_g w_g$. Assume a deterministic bound d on the paired loss difference under P. Both the functions and weights are fixed independently of the evaluation groups. We can condition on independent training.

**Claim.** For a fixed p, with probability at least $1-\delta$,
\[
 |\widehat C_p-C_p|\ \le\
 2d\min\left\{1,\sqrt{2WL/p}+WL/(3p)\right\},
 \qquad L=\log(4/\delta).                                             \tag{2}
\]
For an upper bound alone use $L=\log(2/\delta)$. There is no quantile density, marginal loss range or moment condition in this inequality.

**Proof.** Assume $d>0$, writing $h_\pm=(1\pm V/d)/2$. At a fixed s let T be the population selector and $\widehat T$ its empirical counterpart. Both are functions of the same scalar score $Z_s$, so they are pointwise ordered, even at fractional ties. With $\Delta=\widehat P-P$,
\[
 \begin{split}
 |\widehat P(\widehat T V)-P(TV)|
 &\le |\Delta(TV)|+d|\Delta T|\\
 &=2d\max\{|\Delta(Th_+)|,|\Delta(Th_-)|\}.                            \tag{3}
 \end{split}
\]
Indeed $\widehat P|\widehat T-T|=|p-\widehat PT|$. For an upper bound use $\max\{\Delta(Th_+),-\Delta(Th_-)\}$ on the right without the absolute values. Each fixed signed difference is a sum of independent centered variables bounded in absolute value by W. The sum of variances is at most $W P(Th_\pm)\le Wp$, because a group average is in $[0,1]$.

The log moment generating function of each such sum is at most $\lambda^2Wp/[2(1-\lambda W/3)]$ for $0\le\lambda<3/W$ by Bernstein's moment generating function inequality. Exponentiating a maximum of four terms costs at most a factor four in expectation. Integrating that maximum over s costs **no extra factor** by Jensen applied to the exponential, then Tonelli. Apply (1), (3), and the exponential bound with $\lambda=\sqrt{2L/(Wp)}/(1+\frac W3\sqrt{2L/(Wp)})$. Finally both contrasts belong to $[-d,d]$. For one direction there are two terms. This proves (2).

The leading factor $2d$ has a reason. Take an upper group of probability q just below p with $B=4d,A=5d$ there and $B=2d,A=d$ elsewhere. With empirical upper share $\hat q$, the contrast is $-d+2d\min(\hat q/p,1)$. For independent singletons and fixed $q<p$, its asymptotic standard deviation times $\sqrt n$ is $2d\sqrt{q(1-q)}/p$. Letting q approach p and then p approach zero gives a ratio arbitrarily close to one relative to $2d/\sqrt p$. This is a variance comparison, not a claim about optimal confidence constants.

## Simultaneous control for every population mixture and tail fraction

Allow M population designs as above, possibly dependent across populations. Use W for the largest weight **within** any design. Each of J fixed loss pairs has a known bound $d_j$ on its paired change across all populations. A mixture $\pi$ applies the same weights to the two loss distributions and uses the same weights to compare empirical and population contrasts. Write $C_{jp}(\pi)$ and $\widehat C_{jp}(\pi)$ for those two contrasts. Use $0<l\le1$.

**Claim.** Put $L=\log(8MJ/\delta)$. With probability at least $1-\delta$ simultaneously for every pair, every mixture and every $p\in[l,1]$,
\[
 |\widehat C_{jp}(\pi)-C_{jp}(\pi)|
 \le d_j \min\left\{2,\ 
      16\left[\sqrt{\frac{2WL}{l(1+l)}}+\frac{WL}{3l}\right]\right\}.       \tag{4}
\]
In particular the error in the maximum paired contrast over any subset of this domain obeys the same bound for that pair. The sample size enters through W. There is no logarithmic factor in sample size, number of quantile levels or loss range.

### A normalized threshold calculation

Consider one population, a fixed scalar score Z and mark $h\in[0,1]$, measured together. Write T for any upper ray, open or closed. Define
\[
 U=\sup_T\frac{|(\widehat P-P)(h1_T)|}{l+P(T)}.
\]
Treat a fractional tie as a convex combination of the two rays, so the same bound holds with its corresponding denominator. We prove, for $0\le 4\lambda<3l/W$,
\[
 E\exp(\lambda U)\ \le\
 4\exp\!\left(\frac{(4\lambda)^2 W}{2l(1+l)(1-4\lambda W/(3l))}\right).   \tag{5}
\]

1. **One point per group.** Draw one point conditionally and independently from each random group measure. By Jensen for the exponential of a supremum of absolute linear forms, the moment for the original measures is at most the moment for these singletons. Their laws $P_g^*$ can differ, with $\sum w_g P_g^*=P$. Open and closed rays can be obtained by monotone limits of rational cuts, so there is a countable version for the suprema.
2. **Symmetrize.** Introduce independent copies of these points as a ghost sample and use Jensen again. Independent random swaps of each pair have the same joint law. The triangle inequality followed by Cauchy–Schwarz bounds the moment by the moment at $2\lambda$ of
   \[
   \sup_T\frac{|\sum_g \epsilon_g w_g h_g1_{\{Z_g\in T\}}|}{l+P(T)}
   \]
   with independent signs $\epsilon_g$. Indeed the two sample norms in the triangle inequality have the same distribution, even though they share signs.
3. **Order by the score.** Put $G(z)=P(Z\ge z)$ and sort in decreasing Z. Let $S_k$ be the first k terms in this order of the sum of $\epsilon_g w_g h_g/(l+G(Z_g))$. For a prefix corresponding to T, the factors $l+G(Z_g)$ are nondecreasing and at most $l+P(T)$. Partial summation bounds the displayed supremum by $2\max_k|S_k|$. Tied scores may be kept in any fixed order. Only complete tied blocks need to be compared.
4. **Remove the maximum.** Conditional on the points the terms are independent and symmetric. By reflection at the first crossing, $P(\max_k|S_k|\ge x)\le 2P(|S_n|\ge x)$, where n is the group count. More explicitly, after a crossing, at least one of the two possible signs of the remaining sum leaves the endpoint outside the open interval. Integrate the tail with the exponential. Bounding the exponential of the absolute endpoint by the sum of the positive and negative exponentials costs another factor of two. The total bound so far is $4E\exp(4\lambda S_n)$.
5. **Control the endpoint without sorting.** The endpoint does not depend on the order. Its unconditional terms are independent, centered and bounded by $W/l$. Their variance sum is at most
   \[
   W E_P\frac1{(l+G(Z))^2}\ \le\
   W\int_0^1\frac{du}{(l+u)^2}=\frac{W}{l(1+l)}.
   \]
   The inclusive upper rank $G(Z)$ is stochastically at least uniform, by placing a uniform variable within each tied rank interval. This is why the inclusive mass appeared in step 3. Bernstein's moment bound proves (5).

### Finish the proof of (4)

At each s use (5) separately in each population for score $Z_s$ and the two marks $h_\pm$ of each pair. Let $U_s$ be the maximum of these $2MJ$ normalized suprema. A common selector T with mixture mass p then satisfies
\[
 |(\widehat P_\pi-P_\pi)(T h_\pm)|\le U_s\sum_i\pi_i(l+P_iT)
 =U_s(l+p).
\]
No individual $P_iT$ has to be near p. Equations (1) and (3) now bound the absolute contrast error for every $\pi,p$ by $4d_j\int_0^1 U_s\,ds$. This is a pathwise domination. It does not require one null set in s on which every mixture has a derivative. For each mixture one integrates its own identity and uses the same measurable upper function. The trivial upper bound is $2d_j$.

The moment generating function of the integral is bounded using Jensen and (5), with leading factor $8MJ$. The same exponential calculation as in (2), accounting for the factor four in (5), proves (4). This also explains why a fine union bound over interpolation points, bin thresholds or mixture weights would overstate the price of these choices.

### What if the two predictions came from different samples?

Pairing is essential for dependence only on d. Suppose A and B have the same fair Bernoulli distribution multiplied by an arbitrarily large constant K. There exists a coupling with $d=0$ and the true difference vanishes. If we use two independent one-point samples, at any p the estimated change has magnitude K with probability one half. Our claims use the joint law to generate the empirical **pair**. Computing each empirical shortfall separately on these same paired observations is valid.

## Why the main statistical rate cannot be improved in general

Let $n=1/W$ be an integer. Each population supplies n independent records, each with J independent binary coordinates. The incumbent loss is zero. Candidate j has loss d times coordinate j. Let $K=MJ$ and $q=l/2$. In the null experiment every coordinate in every population has probability q. In each of K alternatives exactly one population-coordinate pair has probability $q+\eta$, $0<\eta\le l/4$. All groups and coordinates are independent. At $p=l$ the estimand for that pure population changes by $d\eta/l$. So does the maximum across coordinates and populations. In fact the maximum over all mixtures and $p\ge l$ has the same change.

The chi-square divergence of the uniform alternative mixture of experiments from the null is
\[
 \frac{(1+\eta^2/[q(1-q)])^n-1}{K}
 \le \frac{\exp(4n\eta^2/l)-1}{K}.
\]
Distinct likelihood ratios have cross moment one under the null. Take
\[
 \eta=\min\{l/4,\tfrac12\sqrt{(l/n)\log(1+K/4)}\}.
\]
The divergence is at most $1/4$ and total variation at most $1/4$. An estimate of the maximum with error strictly less than $d\eta/(2l)$ would distinguish the experiments by thresholding halfway between their values. At least one experiment must have failure probability at least $3/8$. Uniform estimation implies estimation of this maximum, so the obstruction applies to both.

For confidence dependence use just one coordinate and take
\[
 \eta=\min\{l/4,\tfrac12\sqrt{(l/n)\log(1/(8\delta))}\},\qquad 0<\delta<1/8.
\]
Relative entropy of the alternative with respect to the null is at most $4n\eta^2/l$ by bounding the single-record relative entropy by chi-square and adding it n times. The sum of the two testing errors is at least half the exponential of minus that entropy. For completeness, the affinity $\int\sqrt{dP\,dQ}$ is at least $\exp(-D(P\Vert Q)/2)$ by Jensen. Total variation is at most the square root of one minus squared affinity by Cauchy–Schwarz. This gives the claimed testing inequality. The error sum is at least $4\delta$, enough to rule out simultaneous failure probabilities at most $\delta$.

Together these show the minimax scale, up to universal constants for e.g. $\delta\le1/16$, is
\[
                 d\min\{1,\sqrt{W\log(MJ/\delta)/l}\}.
\]
This also holds for the resulting maximum. The construction uses simple binary data. A special nested family or identical populations may be easier. No lower bound proportional to the maximum weight for **every** specific weight vector is claimed.

## Choosing a continuous correction using the same groups

Suppose a deterministic family of losses $\{A_u\}$ contains $A_0=B$ and satisfies $|A_u-A_v|\le D(u,v)$ everywhere, for a metric of finite diameter R. Assume a separable family and finite covers at every positive radius. This permits unbounded common shocks. Keep the same statistical assumptions as in (4). Let $E(u)$ be the empirical minus population paired contrast of $A_u$ with B, as a function of $\pi,p$, with supremum norm over those indices. By additivity of quantile contrasts $E(u)-E(v)$ is the error for the pair $(A_u,A_v)$. Thus (4) gives a bound proportional to their distance. Replacing its coefficient by $28\sqrt{WL/l}$ is valid by considering $WL/l\le1$ and its complement.

Choose nets $N_k$ in the parameter set of radius $R2^{-k}$ for $k\ge1$ and $N_0=\{0\}$. Use (4) for every pair of neighbors in successive nets at distance at most $3R2^{-k}$ with failure allocation $\delta 2^{-k}$ to level k. The path formed by approximating any u in each net uses only those pairs. Since $\|E(u)-E(v)\|\le2D(u,v)$ deterministically, the limit of the telescoping sum gives, with probability at least $1-\delta$,
\[
 \sup_u\|E(u)\|\le
 84 R\sqrt{W/l}\sum_{k=1}^\infty 2^{-k}
 \sqrt{\log(8 M\,2^k |N_k||N_{k-1}|/\delta)} .                         \tag{6}
\]
One may also cap the right side at $2R$.

For example let the forecast be $r(x)+v(x)^\top u$, with $u\in[0,1]^b$ and $\sum_i|v_i(x)|\le R$ for all x. For absolute error take $D(u,v)=R\|u-v\|_\infty$. Dyadic coordinate nets of size at most $(2^k+1)^b$ give a bound of order $R\sqrt{W(b+\log(M/\delta))/l}$. Thus fitting the coefficients on the data covered by (6) need not cost a factor of $\sqrt{\log n}$ or a factor for each tested tail fraction. With the segmented movements of [P243](protocol-243.md), the sum of absolute basis values equals the length of the proposed move. R must be a genuine uniform limit, not the largest observed movement.

A direct use is to optimize retention under an empirical shortfall constraint with a margin equal to the right side of (6), allowing the unchanged incumbent separately. Every feasible nonzero correction then passes in the population on the specified event. For a finite library an individual margin proportional to each $d_j$ in (4) suffices. Adding the original incumbent does not spend probability since its comparison is identically zero. Analogous cuts for the signed all-record and high-label changes can be bounded as ordinary means. Absolute high MAE improvement requires positive population high mass.

This result conditions on the waveform networks, price candidates **and the map making the proposal**. The P248 waveform experiment refits a tree after cross-fitting and has used the same results in many research decisions. The fixed-family argument alone cannot certify that experiment. The constants may also leave only the unchanged incumbent when calibration has few independent sequences. Direct paired uncertainty is most useful with a small prespecified list, locked models, small moves and a large new evaluation sample.

## Prior work and scope

* [Acerbi and Tasche](https://arxiv.org/abs/cond-mat/0104295) explain the importance of handling ties in expected shortfall. [Tasche](https://arxiv.org/abs/math/0104190) derives quantile and shortfall sensitivities under regularity conditions. The path argument here uses the threshold representation and convexity, and integrates a choice of subgradient through possible ties.
* [Thomas and Learned-Miller](https://proceedings.mlr.press/v97/thomas19a.html) and [Liang and Luo](https://arxiv.org/abs/2306.07059) give concentration and confidence results for individual risks. [Lee, Park and Shin](https://arxiv.org/abs/2006.08138) treat optimized certainty equivalents. [Leqi et al.](https://proceedings.mlr.press/v162/leqi22a.html) study uniform convergence through loss distributions. [Levy et al.](https://arxiv.org/abs/2010.05893) study stochastic optimization and statistical approximation for distributionally robust objectives.
* [Holland and Haress](https://proceedings.mlr.press/v130/holland21b.html) and [Mulumudi et al.](https://arxiv.org/abs/2602.18053) address heavy-tailed risk learning. Here no moment of the baseline loss is needed because the estimand has changed and there is a deterministic bound on the paired change. If the actual target is an absolute risk, or the difference itself is uncontrolled, (2) and (4) do not solve that problem.
* [Learn then Test](https://arxiv.org/abs/2110.01052) and [Pareto Testing](https://arxiv.org/abs/2210.07913) provide a wider framework for selecting under risk requirements. [Joshi et al.](https://arxiv.org/abs/2605.06479) study agreement with a baseline under a chance constraint. [Cen et al.](https://arxiv.org/abs/2402.02698) consider learning under stochastic dominance. Choosing a corrective policy subject to risk constraints is established work.
* We use standard symmetrization, partial summation, maximal inequalities and chaining. The narrow proposed contribution is a **paired increment bound in the size of the change**, simultaneous in a continuum of tail masses and shared population mixtures, with arbitrary internal dependence in independent groups and a matching rate obstruction. We have not established priority over every result on weighted ranks, integrated quantile differences or stochastic programming.
