# Comparing the worst errors when the population mix can change

[Plan](protocol-240.md) · [Why this matters for the earthquake experiment](regret-results.md)

A new estimator and the previous one each make occasional large mistakes. In every calibration population, the average of the worst 1% of mistakes may decrease. Pooling populations in different proportions can **reverse** this result. The two sets of worst cases can have different compositions even though the underlying population mixture is the same.

We propose a way to check **every** mixture and an interval of tail fractions. In the scalar case there are just two kinds of worst case.

1. A single population, evaluated at some tail fraction in the interval.
2. A mixture of at most two populations, evaluated at **an endpoint** of the interval.

This leads to a finite search with a witness. For d distinct tail fractions moving together, both population counts increase to d and $d+1$ respectively. Neither support bound can be reduced in general. The results below are proposed mathematical results. The guarantees compare distributions supplied to the procedure. They do not imply that a new sequence of earthquakes is sampled from those distributions.

## Formulation

Use bounded nonnegative losses A for the candidate and B for the reference. For each population i we are given the two marginal laws, for instance from the two forecasts on the same calibration examples. A mixture with weights $\pi_i\ge0,\sum_i\pi_i=1$ applies **the same weights to both laws**. Let $g_{Xi}(z)=E_i(X-z)_+$ for X equal to A or B. For an upper tail with probability p, define the expected shortfall
\[
 S_p(X;\pi)=\min_z\left[z+\frac1p\sum_i\pi_i g_{Xi}(z)\right].
\]
This is the mean of the largest p fraction of errors, using fractional mass at a tie. The conventional CVaR confidence level is $1-p$. Use $0<l\le p\le u\le1$. The target is
\[
 D=\max_{\pi,p}\big[S_p(A;\pi)-S_p(B;\pi)\big].
\]
We say the candidate passes if $D\le0$. The case $[l,u]=[.01,.05]$ is our residual check. This is a second goal, different from MAE on labels known to be large.

## A common threshold for each reference threshold

For every reference threshold b choose a single candidate threshold t. Then
\[
 \boxed{D=\max_b\min_t\max_{i,\,p\in\{l,u\}}
 \left[t-b+\frac{g_{Ai}(t)-g_{Bi}(b)}p\right].} \tag{1}
\]
In particular, a common t for each b that makes every displayed term nonpositive **exactly** characterizes the desired comparison. Enforcing $t=b$ is sufficient and can be too strong on a restricted band.

For a proof, write $\lambda_i=\pi_i/p$. The transformed feasible set is the convex polytope
\[
 \Lambda=\{\lambda\ge0:1/u\le\textstyle\sum_i\lambda_i\le 1/l\}.
\]
Recover p by taking the reciprocal of the total and $\pi=p\lambda$. Subtracting a minimum over b gives a maximum. For fixed b we now maximize over $\Lambda$ the minimum over t of
\[
 t-b+\sum_i\lambda_i[g_{Ai}(t)-g_{Bi}(b)].
\]
Both thresholds can be confined to a common compact interval containing the loss range in its interior. The expression is affine in $\lambda$ and convex continuous in t. The convex minimax theorem permits interchanging those two operations. A linear function attains a maximum at a vertex $e_i/l$ or $e_i/u$. This proves (1). Moving the maximization back before the minimization **without allowing mixtures** would be unjustified.

### Why checking only the populations can fail

Consider two populations. In the first, A is zero and B equals 1 with probability .01, zero otherwise. In the second, A is always 1 and B equals 1 with probability .05, zero otherwise. Both populations individually pass the band [.01,.05]. With mixture weights .95 and .05, at tail mass .05 the worst fraction of A averages 1. For B it averages only .24. This is also an example where pairing the same row across forecasts does not prevent the effect.

### Why checking only the two tail fractions can fail

One population suffices. Give A value 2 with probability .025 and zero otherwise. Give B value 3 with probability .01, value .6 with probability .04 and zero otherwise. At mass .01, A loses 2 and B loses 3. At mass .05 the averages are 1 and 1.08. At mass .025 they are 2 and 1.56. The largest deterioration is strictly inside the band.

### Why a common strike for A and B can be too restrictive

Let A be 10 with probability .001 and zero otherwise, and B be the constant 1. The mean of the worst p fraction is at most 1 throughout the band, but at the reference's only value 1 its own stop-loss is zero, while A's is positive. The certificate (1) can use different thresholds.

## A support theorem that covers several tail fractions

Take positive weights $w_j$ summing to one, positive multipliers $a_j$ and a common scale $p\in[l,u]$ with $u\max_j a_j\le1$. Here p is a scale and may exceed 1 as long as each actual probability stays within the unit interval. Consider
\[
 D_d=\max_{\pi,p}\sum_{j=1}^d w_j
 [S_{p a_j}(A;\pi)-S_{p a_j}(B;\pi)] .
\]
This covers one shortfall and finite weighted averages of shortfalls, including a family of such averages parametrized by p.

**Claim.** Some worst case has either at most d populations and arbitrary p, or at most $d+1$ populations and $p\in\{l,u\}$. In particular the two cases at the top of the page suffice for a single shortfall. The result makes no assumption about the number of observations per population.

**Proof.** Repeat the preceding argument with threshold vectors t and b. At a maximizing b the saddle objective is
\[
 \sum_j w_j(t_j-b_j)+\sum_i\lambda_i H_i(t,b),
 \quad H_i(t,b)=\sum_j\frac{w_j}{a_j}[g_{Ai}(t_j)-g_{Bi}(b_j)].
\]
Let $(t,\lambda)$ be a saddle point. For every i,j select
\[
 h_{ij}\in [P_i(A>t_j),P_i(A\ge t_j)]
 \quad\text{with}\quad \sum_i\lambda_i h_{ij}=a_j .
\]
Such choices exist by one-dimensional convex optimality for each threshold. One may take a wider compact interval so the optimizing thresholds used for this argument are interior. The minimum is always attainable within the original loss range, including for the largest possible tail fraction.

Only indices with $H_i=\max_k H_k$ can have positive mass. For a positive maximum the total mass is $1/l$, and for a negative maximum it is $1/u$. At a zero maximum either endpoint or an interior total may be used. Keep the selected h fixed and intersect the maximizing face of $\Lambda$ with the d displayed equalities. This is a nonempty compact polytope. Use any vertex. The new weights preserve both the maximum at the chosen thresholds and the minimizing conditions in t. Hence they achieve the same value with this b. Maximizing over b cannot improve the global optimum, so this is a worst case for the original problem too.

At an interior total a vertex has at most d positive coordinates. With an active total constraint it has at most $d+1$. Otherwise the positive columns of the d equations, together with a possible row of ones, are linearly dependent and one can perturb the weights in both directions. This proves the claim, including nondifferentiable cases. For a single level, any genuinely mixed worst case that is necessary can be witnessed at one of the two endpoints.

## Sharpness, including a case where an interior tail scale is necessary

Let $1>a_1>\cdots>a_d>0$. Use a small interval of p around 1 with $u a_1<1$. For A supported on the integers $0,\ldots,d$, represent population i by its vector $T_{im}=P_i(A\ge m)$ for $m=1,\ldots,d$. These vectors may be chosen freely close to $a=(a_1,\ldots,a_d)$, since a is strictly decreasing and interior. Write $T=\sum_i\pi_i T_i$. Then
\[
 \sum_j w_j S_{p a_j}(A;\pi)=\sum_{m=1}^d f(T_m/p),\qquad
 f(x)=\sum_j w_j\min(1,x/a_j).
\]
This follows by adding the contributions of the d unit height increments to each worst fraction. The concave piecewise-linear f has a strict kink at each $a_m$. Choose $c_m$ strictly between its two slopes there.

Put $K=\sum_j w_j/a_j$. Choose $0<q<l a_d$. For B in population i take the value $c\cdot T_i/(qK)$ with probability q and zero otherwise. Its nonzero values are always all contained in the worst fraction. The weighted shortfall of B in the mixture is $c\cdot T/p$. Thus the difference is
\[
 \sum_m [f(T_m/p)-c_m T_m/p].
\]
It has a unique maximizing **vector of arguments**, given by $T=p a$.

* Choose $d+1$ population vectors at the vertices of a small full-dimensional simplex with the vector a strictly inside. Make the range of p sufficiently narrow that the entire segment $pa$ stays strictly inside. Every optimum requires all $d+1$ populations, even if p is fixed in advance.
* Choose d vertices of a simplex of relative dimension $d-1$ centered at a in the hyperplane $\sum_m T_m=\sum_m a_m$. Now the scale must be 1 at the optimum. Every optimum uses all d populations. For $d=1$ this reduces to a singleton population with a strictly interior maximizing probability.

All loss values may be rescaled together to a bounded interval. The construction demonstrates the need for the two support limits. The reference law varies across populations, a central feature of this comparison.

## A finite procedure for one shortfall

For a single population the tail integral $pS_p$ is piecewise linear between successive cumulative masses of sorted losses. The difference divided by p is monotone or constant between their joint knots. Check the two endpoints and the knots inside the band.

For a pair of populations only the two endpoint masses are needed. Fix p and write
\[
 A_i(t)=t+g_{Ai}(t)/p,\qquad B_i(b)=b+g_{Bi}(b)/p.
\]
For each b minimize the larger of $A_i(t)-B_i(b)$ and $A_k(t)-B_k(b)$. Only b at reference loss values need be examined. Between consecutive values the two $B_i$ are affine, hence the joint objective is convex in $(t,b)$ on that strip. Partial minimization in t yields a convex function of b, with maximum at an endpoint. Values outside the reference range cannot be better.

Order the two candidate minimizers $t_i\le t_k$. Between them the difference $A_i-A_k$ is nondecreasing. For each b find where it reaches $B_i(b)-B_k(b)$ and clip to either endpoint if necessary. Piecewise affine interpolation on the union of candidate loss values suffices. At an interior crossing a weight on the two populations makes zero an aggregate subgradient. At an active endpoint one may use a single population. Comparing all such values and all pure cases gives D. Because b and the mixing weights are both maximized, the final witness has a valid optimum for the reference too. Numerically we can verify the original shortfalls directly at that mixture.

This gives a pairwise procedure of order $O(M^2 n\log n)$ for M populations with at most n entries each. Sorting can be shared. For a continuous distribution the same reasoning permits approximate grids. If all reference stop-loss curvatures are bounded by L, linear interpolation on a grid of spacing h overestimates each by at most $Lh^2/8$. Thus the maximum on the reference grid underestimates D by at most $Lh^2/(8l)$ with exact candidate minimization. Indeed replacing the stop-losses by their secants gives the finite-endpoint property on every interval, and perturbs the objective uniformly by that amount. Include atom locations as extra knots before applying a density bound on the remaining pieces.

## What the certificate buys when fitting a forecast

If A is absolute error of a convex combination of candidate reports, each expected shortfall for a fixed population mixture and tail mass is convex in the combination weights. This follows by joint convexity in the report and its strike. The paired comparison is convex as a supremum of those differences. At a violated constraint we can recover a mixture and a tail mass, take the worst fractional records under that mixture, and use the weighted signs of the errors on those records for a separating subgradient. The reference subtracts a fixed number. Along any line from a feasible forecast the feasible portion is an interval, allowing bisection.

The guarantee is conditional on the chosen family of calibration laws. Dependence within an earthquake sequence, imperfect neural predictions and changes to station coverage can all invalidate a population interpretation.

## A finite-sample bound with independent groups

This part requires a **different design** from adaptive reuse of the calibration sequences. Condition on a fixed list of J bounded losses in $[0,R]$ including the reference, and M population sampling designs. For each population, a weighted empirical law averages independent random probability measures with fixed nonnegative weights summing to one. One such measure could contain all recordings of one earthquake sequence with arbitrary dependence inside the sequence. The target law is the expectation of that weighted law. Use W for the largest single group weight across populations. The populations need not be independent of each other. Loss choices must be fixed independently of the corresponding evaluation sample, or covered by the simultaneous list.

Choose a deterministic grid including both endpoints of $[0,R]$, with K points and maximum spacing h. Set $L=\log(2JMK/\delta)$ and $v=RW L$. Then with probability at least $1-\delta$, for every listed candidate and every population mixture, simultaneously at all $p\ge l$,
\[
 \left|[S_p(A)-S_p(B)]-[\widehat S_p(A)-\widehat S_p(B)]\right|
 \le \frac{2}{l}\left[\sqrt{2v(lR+h)}+\frac{8v}{3}+h\right]. \tag{2}
\]
The same holds for the worst paired difference over the band. The grid here is for a statistical bound, separate from the exact empirical optimization.

For a fixed stop-loss threshold, write g for its expectation and $\hat g$ for its empirical value. The variance of the weighted sum is at most $RWg$ since each within-group average lies between 0 and R. Every centered increment is bounded by RW. Bernstein's inequality and a union bound give
\[
 |\hat g-g|\le\sqrt{2vg}+v/3
\]
on the grid simultaneously. This persists under arbitrary mixing by concavity of the square root. Inverting the bound gives $|\hat g-g|\le\sqrt{2v\hat g}+8v/3$. Indeed, when $e=g-\hat g>v/3$, squaring $e-v/3\le\sqrt{2v(\hat g+e)}$ gives $e^2\le(8v/3)e+2v\hat g$. The other direction is immediate.

At a true optimal threshold the true stop-loss is at most pR. At an empirical optimum its empirical counterpart is at most pR. Compare the two minima by evaluating each objective at the other's optimal threshold. The nearest grid value has the relevant g or $\hat g$ at most $pR+h$. The difference of the two stop-losses changes by at most h between the threshold and its grid neighbor since both curves have slopes in $[-1,0]$. This proves the one-loss bound divided by p. Add two bounds and use monotonicity in p to obtain (2).

The rate for a fine grid is of order $R\sqrt{W L/l}+R W L/l$ up to constants. The estimate can easily exceed the trivial range in a small, dependent sample. This is a sufficient bound under stated assumptions. It is not used as an uncertainty claim for the adaptively selected earthquake methods.

## Closest prior work

* [Rockafellar and Uryasev](https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf) supply the threshold formulation. [Bello et al.](https://www.mdpi.com/2227-7390/8/7/1181) study a partial order on upper tail values at risk. [Cen et al.](https://arxiv.org/abs/2402.02698) study practical learning with stochastic dominance.
* [Zhu and Fukushima](https://www.amp.i.kyoto-u.ac.jp/tecrep/ps_file/2005/2005-006.pdf) study worst-case CVaR including mixture uncertainty. [Huang et al.](https://www.sciencedirect.com/science/article/pii/S0377221709005104) study relative robust CVaR against an optimized portfolio risk. [Peng and Delage](https://optimization-online.org/wp-content/uploads/2020/12/8173-1.pdf) and [Mei, Liu and Chen](https://arxiv.org/abs/2101.00838) develop robust stochastic dominance constraints. For the full range of all tail masses, ordinary stop-loss dominance of each population already survives mixing by linearity.
* [Mao, Wang and Wu](https://arxiv.org/abs/2201.06370) construct aggregate models for risk evaluation. [Gao et al.](https://arxiv.org/abs/2610.29652) study variational formulations of worst-case spectral risk. [Thomas and Learned-Miller](https://proceedings.mlr.press/v97/thomas19a.html) and [Soma and Yoshida](https://arxiv.org/abs/2002.05826) give earlier results on CVaR concentration and learning.
* The common threshold follows from a classical minimax exchange. The support argument is a basic solution argument for a linear program. Our proposed contribution is the **paired, restricted-band decomposition**, the sharp support changes when the tail scale can vary, and the resulting finite algorithm. The prior-art search has not established priority. A field expert should check related results on robust risk comparisons and restricted stochastic orders.
