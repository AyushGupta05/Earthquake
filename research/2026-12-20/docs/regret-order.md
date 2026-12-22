# Which robust forecasts move up when large misses become costlier?

[Question](protocol-234.md) · [Forecast experiment](protocol-235.md) · [One probability model](regret-proxy.md) · [Closest work](#relationship-to-previous-work)

Suppose three plausible models disagree about tomorrow's outcome. A decision maker measures the excess loss of issuing one number instead of the best decision for each model. One conservative rule would minimize the **average of the two largest excess losses**. Raising the cost of missing the upper part of the outcome range can make this decision move **down**. The following proposes a classification of when that cannot happen.

The forecast question is pointwise. For one signal, compare different costs using the same set of plausible conditional label distributions. The result does not concern an estimated gain over a reference or a learned threshold for triggering an alert.

## A reversal with just four possible labels

Take absolute error, and use three scenarios. Multiply each scenario's excess by a fixed positive number. This is part of the aggregation rule.

| Scenario | Label law | Multiplier | Excess after multiplication at report zero | Slope there |
|---|---|---:|---:|---:|
| A | 6 for sure | .5 | 3 | −.5 |
| B | −2 for sure | 1 | 2 | 1 |
| C | −10 with probability .75, 1 otherwise | .5 | 2.5 | .25 |

Initially the cost of each label is one. Summing the two largest excesses gives slope −.25 at zero, so **every** minimizing report is positive. Now halve the cost of just the lowest label. This doubles the cost of every higher label relative to it. The optimal action in C is still −10 but its multiplied excess at zero becomes .625. Now A and B count, and the slope is +.5. Every minimizing report is negative. The same reversal holds if each law's weighted loss is divided by its own new total weight. Then C's excess is 1. Using a common multiple of all new costs gives the example with the lowest price unchanged. Translating every magnitude and the report by 10 gives nonnegative labels. The risk is convex throughout.

## Setup

Let $0<\tau<1$ and write $a=1-\tau$, $b=\tau$. Use quantile loss
\[
 \ell(x,y)=a(x-y)_+ + b(y-x)_+ .
\]
At one half it gives half absolute error. Take a nondegenerate compact outcome interval with reports in this interval, and $n\ge2$ probability laws $P_i$ there. They may coincide. Every label weight $w(y)$ is positive, measurable, bounded and bounded away from zero. The bounds may depend on the schedule. Let $g$ be any positive finite function on the positive reals. Define
\[
 Z_i=E_i w(Y), \quad
 L_i(x)=E_i[w(Y)\ell(x,Y)],\quad
 R_i(x)=g(Z_i)\,[L_i(x)-\min_u L_i(u)].
\]
Use the same norm $N$ on the nonnegative vector $R(x)$ at every price. It need only be coordinatewise nondecreasing there. The objective $N(R(x))$ is convex. We never evaluate the norm at vectors with negative entries.

Say that a change from $w_1$ to $w_2$ favors high labels if $w_2(y)/w_1(y)$ is nondecreasing. This includes equality and constant rescalings. We ask that both the smallest and the largest optimal report be nondecreasing for **all** such changes and all scenario distributions. Choosing either endpoint consistently then gives an ordered path.

## Proposed characterization

The requirement holds exactly under the following two conditions.

1. The normalization is $g(z)=Cz^{-\alpha}$ for $C>0$, with
\[
 -\min(a/b,b/a)\le\alpha\le1 .
 \tag{1}
\]
For absolute loss the range is $[-1,1]$. Raw loss and normalization by total weight correspond to zero and one.
2. For **two** scenarios every norm satisfying the monotonicity assumption works. With **three or more**, on the positive orthant it must have one of the forms
\[
 N(r)=\left[\sum_i(c_i r_i)^p\right]^{1/p},
 \quad 1\le p<\infty,\qquad\text{or}\qquad
 N(r)=\max_i c_i r_i,\qquad c_i>0 .
 \tag{2}
\]

The [necessity argument](regret-converse.md) uses only laws with at most two support points each. It does not assume differentiability of the norm, symmetry between scenarios or regularity of the normalization. We also explain an independence property linking the optimization problem to the classification of norms. Here we prove sufficiency.

The price order itself is necessary for any class containing equal scenarios. If the price ratio decreases between two labels, put the same probability law on them in every scenario. Choose the prior odds so that the normalized probability of the lower point crosses $\tau$ strictly upwards. Each scenario has the same unique optimal report at either price, and it decreases. The result is universal over laws. For a fixed collection of models other schedules can of course work.

## A local derivative inequality

Drop i for the moment, take $C=1$ and let $D_w(z)$ denote the derivative of the normalized loss in report z. Away from atoms it is
\[
 D_w(z) = Z^{-\alpha} E[w(Y)s_z(Y)],\qquad
 s_z(y)=\mathbf{1}_{y\le z}-\tau .
\]
Write $h=\log(w_2/w_1)$ and $w_u=w_1 e^{u h}$, $0\le u\le1$. Put $\mu=E[w_u s_z]/E[w_u]$, which lies in $[-b,a]$. Differentiating in u gives
\[
 \frac{dD_{w_u}(z)}{du}-(1-\alpha)h(z)D_{w_u}(z)
 = Z_u^{-\alpha}E[w_u(Y)(s_z(Y)-\alpha\mu)(h(Y)-h(z))]\le0.
\]
The inequality holds because (1) is precisely the condition that $\alpha[-b,a]\subseteq[-b,a]$. Thus the middle factor is nonnegative for $Y\le z$ and nonpositive for $Y>z$. The last factor has the opposite signs. Boundedness permits differentiation. The same proof works with either one-sided derivative. Consequently
\[
 D_2(z)\le c(z) D_1(z),\qquad
 c(z)=[w_2(z)/w_1(z)]^{1-\alpha}.
 \tag{3}
\]
The function c is positive and nondecreasing. Crucially it is common to all the scenarios even when they disagree on their total weight.

At report x split the regret of each law into two directional parts. Write $D^+=\max(D,0)$ and $D^-=\max(-D,0)$. For outcome interval $[l,u]$,
\[
 A(x)=\int_l^x D^+(z)\,dz,\qquad
 B(x)=\int_x^u D^-(z)\,dz.
\]
Convexity gives $R=A+B=\max(A,B)$. A is the possible saving from moving left, B the saving from moving right. At most one is positive. Integrating (3) gives the common-scale inequalities
\[
 A_2(x)\le c(x) A_1(x),\qquad B_2(x)\ge c(x) B_1(x).
 \tag{4}
\]
The use of **positive and negative parts** is important. An arbitrary fixed comparator on one side need not satisfy the same inequality.

### Worst case

Let $A_*=\sup_i c_i A_i$ and $B_*=\sup_i c_i B_i$. The worst regret is the larger of these two functions. The first is nondecreasing and convex with value zero at the left endpoint, the second nonincreasing and convex with value zero at the right endpoint. Each is strictly monotone where positive by convexity. The minimizers are exactly the solutions of $A_*=B_*$. The difference at the new prices is at most c(x) times the old difference by (4). Strictly negative stays strictly negative, and strictly positive at the new price implies strictly positive at the old. Both endpoints of the equality interval therefore move weakly right. The argument also covers an arbitrary nonempty family of laws with uniformly bounded positive scenario multipliers, since the two suprema are uniformly Lipschitz in the report.

### Finite powers

For $p>1$ use the increasing transformation $\sum (c_iR_i)^p$ of the objective. Its derivative is the sum of terms $p c_i^p R_i^{p-1}D_i$. Each term at the new price is at most $c(x)^p$ times its old value. For a term positive at both prices use the A inequality. For a negative term at the old price it must remain negative, and use the B inequality. A change from positive to negative already has the desired sign. At a zero derivative where the regret is minimized the new derivative is nonpositive. For $p=1$ apply (3) directly. These comparisons hold outside the union of the two sets of atoms.

For two convex objectives on the line, such a comparison almost everywhere implies ordering of both endpoints of their minimizer intervals. For instance if the new smallest minimizer lay strictly to the left of the old smallest minimizer, between them the new derivative would be nonnegative and the old strictly negative. The other endpoint follows in the same way.

### Two scenarios with any monotone norm

Take an interior x where all four individual losses and both aggregate objectives are differentiable. Write $d_i$ for the old derivatives and $d_i'$ for the new. To order the endpoints it suffices to show that a strictly negative aggregate derivative stays strictly negative and a positive new one requires a positive old one.

A negative old derivative requires at least one negative individual derivative, say $d_2<0$. Then $d_2'<0$. If $d_1'\le0$, the new aggregate derivative is strictly negative. Indeed every strictly positive regret has negative derivative in this case. A subgradient of the norm can be chosen nonnegative, and by homogeneity it must give positive weight to some positive regret. A zero derivative of a differentiable convex regret means zero regret.

Otherwise $d_1\ge d_1'/c(x)>0$. Here the ratio of first to second regret can only decrease by (4). As the ratio t decreases, the first coordinate of a supporting gradient of the norm at $(t,1)$ weakly decreases and the second weakly increases. To see this use the upper envelope of lines $u t+v$ for supporting vectors $(u,v)$. The earlier active slope is no smaller and its intercept no larger. At equal ratios choose the same gradient. By homogeneity these gradients also apply to the actual pairs. Combining the two signs with $d_i'\le c(x)d_i$ proves the desired strict negativity. Reflecting outcomes and interchanging prices proves the other direction. Reflection exchanges a and b and preserves condition (1). This completes sufficiency for the exceptional dimension.

## Relationship to previous work

* [Christensen, Moon and Schorfheide](https://arxiv.org/abs/2011.03153) develop robust forecasts using minimax risk and regret. [Hssaine and Sinclair](https://arxiv.org/abs/2412.01763) characterize decisions and unavoidable excess loss with censored newsvendor data. Minimax regret itself is classical. [Baak et al.](https://arxiv.org/abs/2308.08522) study ordered weighted aggregation for robust optimization including regret. The three-scenario example concerns changes in the optimal action when label costs shift.
* [Quah and Strulovici](https://www.johnquah.com/uploads/7/5/6/7/75676677/scp-agg.pdf) study when single crossing survives aggregation. Monotone likelihood ratios and single crossing have a substantial earlier literature. Our proposed link is the common derivative scaling for excess quantile risk, with different probability normalizations across scenarios, and the converse for the whole norm.
* [Gorman](https://news.fbc.keio.ac.jp/~hayami/pdf/consumption/Gorman1959.pdf) treats separability and restrictions on rates of substitution. [Aubrun and Nechita](https://arxiv.org/abs/1102.2618) characterize permutation-invariant power norms by multiplicativity under tensor products. The proof here derives a restriction on marginal ratios from a one-dimensional forecasting experiment. It concerns fixed dimension and allows unequal weights.
* [Karlin and Rubin](https://doi.org/10.1214/aoms/1177728259) already connect monotone rules and Bayes procedures. The fact that a suitably ordered rule can have a Bayesian interpretation is not the main proposed contribution.

I searched for work on comparative statics of minimax regret, model ambiguity, distributionally robust quantiles, likelihood ratio order, regret aggregation, ordered weighted averages, separable utility and characterizations of power norms. I did not find this precise joint classification. The result needs external mathematical review and a broader check of attribution.
