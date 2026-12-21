# How much can a withheld batch safely borrow from the observed one?

[Question](protocol-113.md) · [Proposed test](protocol-114.md) · [Bounds](../experiments/ray_bounds.py) · [Decisions](../experiments/ray_policy.py) · [Enumeration](../results/rays/witness.csv)

Suppose two fixed predictors disagree about how large an earthquake is. We want to move up toward the second when that helps large earthquakes. Taking the whole step can raise overall error. Can we use the labels of some earthquakes to choose the fraction and put an error bound on **the actual remaining earthquakes**? Correlation between nearby earthquakes, shared stations and unequal numbers of records should be allowed.

The result below reduces a search over every step size and every allowed set of gain curves to one extremal probability for a weighted subset sum. The labels, all predictions and even their errors are fixed. The **only** randomness is which groups are revealed. This is a finite-batch statement. A second, separate result for a future population needs stronger assumptions.

## One family of corrections

For each recording take a reference $r$, proposal $v$ and high-label cutoff $T$. Fix the available distance $d=\max(0,\min(B,v-r,T-r))$, with $B>0$. A forecast at fraction $s$ is $r+sd$, $0\le s\le1$. Requiring unchanged threshold decisions can further reduce $d$. A high label $y\ge T$ saves exactly $sd$ in absolute error. All other labels can lose up to $sd$. Write savings with the positive sign. The gain **per unit of step** is

$$
A(s)=\frac{|y-r|-|y-r-sd|}{s}
=2\min\{d,(y-r)_+/s\}-d.
$$

At zero use the right limit, $d$ if $y>r$ and $-d$ otherwise. The raw gain can rise and fall. The normalized gain can only decrease. This is the secant-slope property of convex loss along a line.

**Why a common fraction?** Suppose two rules propose distances $u(x),v(x)\ge0$ from the same reference $r(x)$. Require that under *every* joint law of the covariates and labels, whenever the $v$ correction has nonnegative mean gain the $u$ correction also does. Assume the label range includes both endpoints and everything between them for each rule. This requirement holds exactly when $u=c v$ pointwise with **one constant** $c\in[0,1]$.

* A multiple works by convexity. Put the entire mass at one covariate and $y=r+v/2$. The gain from $v$ is zero, so $u\le v$ there. In particular both movements vanish where $v=0$.
* Take any two covariates with positive $v$. Assign labels at the upper endpoint $r+v$ for the first and at $r$ for the second. Choose the probabilities inversely proportional to $v$. Again the gain from $v$ is zero. The gain from $u$ forces $u_1/v_1\ge u_2/v_2$. Interchanging the roles of the labels gives the reverse inequality.

This is a characterization of **universal nesting**. A useful locally adaptive displacement can be learned before the audit. The claim only concerns how to trace a universally nested path once that direction has been fixed. There is no claim that arbitrary covariate-specific shrinkage is inferior.

## A sharp result for a random split

Combine records in groups $i=1,\ldots,m$ with any fixed positive row weights. Let $D_i$ be their total weighted available movement. A group's total normalized gain $a_i(s)$ is nonincreasing in $s$ and lies between $-D_i$ and $D_i$. These properties will suffice. Write $z_J=\sum_{i\in J}z_i$.

Choose the observed groups $S$ by **any fixed distribution** on subsets. Write $H$ for the remaining groups. Choose $0\le b\le\sum_iD_i$ before drawing the split. Approve only a positive step satisfying $a_S(s)>b$. Returning zero is always allowed. Approval can use any selection among passing steps.

**Theorem.** Over all nonincreasing gain paths in the box, the worst probability of there existing an approved step with strictly negative savings on $H$ is exactly

$$
\max_{-D\le w\le D,\ \sum_iw_i=b}
\Pr_S\{w_H<0\}. \tag{1}
$$

The maximum is attained. It is unchanged if the adversary is restricted to gains achievable by absolute errors with upward movements. A rule taking the largest passing point on any grid containing one has the same worst probability. This statement allows arbitrary dependence within and across the groups.

**Proof of the upper bound.** Order the vectors $a(s)$ componentwise. They form a chain. Insert the two ends $D,-D$. Where the total passes $b$, choose a vector $w$ of sum $b$ between the upper and lower sides of the crossing. More precisely, take the componentwise infimum of chain elements of total at least $b$ and the supremum of those of total at most $b$. The former dominates the latter, and their sums bracket $b$ by finite-dimensional monotone convergence. Interpolate. This works with jumps, ties and unobserved endpoints. In particular $w$ is determined independently of $S$.

If a bad step has $a(s)\ge w$, its negative held-out sum forces $w_H<0$. If it has $a(s)\le w$, then $w_S\ge a_S(s)>b$ also forces $w_H<0$. The argument is simultaneous in $s$ and uses a **single witness**. It does not multiply the level by the number of tested steps.

**Sharpness.** Take any feasible $w$. For a row of group $i$ set $y=r+\tfrac12 d(1+w_i/D_i)$ when $D_i>0$. At step one the group's gain is $w_i$. Zero-exposure groups are immaterial. Whenever $w_H<0$ we have $w_S>b$, so step one passes and is harmful on the withheld set. All labels used are between the reference and the capped proposal, wherever there is positive movement. Another construction uses two rows per group, one gaining and one losing the full available distance, giving constant gain rates and allowing a high endpoint. These worst cases allow arbitrary row labels. At step one, even a common continuous real label across all rows of a group can realize any such total. Vary it from below the smallest reference to above every capped proposal and use continuity. Limits on the range or rounding of allowed labels can restrict this construction. The upper bound still holds. There are finitely many split outcomes, so only finitely many values of the probability occur, and the largest is achieved.

**Reuse both halves.** For a symmetric split the two directions have the same worst error. The probability of *any* bad direction is bounded by twice (1). The same step-one construction attains this doubled value, since $w_S<0$ and $w_H<0$ cannot both hold. In those cases the opposite side can only return zero at step one. With constant gain rates it must return zero throughout. Thus the example also shows the risk of the combined correction on all records. The gain test is strict. When there are no movable groups, a zero cutoff prevents all action.

### A necessary price for a dominant group

Draw an independent fair coin for each of $m$ positive-exposure groups. If $b$ is smaller than the sum of the $k$ largest exposures, give those $k$ groups small enough positive gains summing to $b+\epsilon$. Give the rest strictly negative gains summing to $-\epsilon$ for sufficiently small $\epsilon>0$. If all $k$ are observed and at least one other group is withheld, the transfer fails. Thus every uniformly valid cutoff at one-sided error level $p$ must cover the sum of the largest $k<m$ exposures whenever

$$
2^{-k}(1-2^{-(m-k)})>p.
$$

At $p<1/4$ and $m\ge2$ it must be at least the largest exposure. With a single movable group there can be no such transfer error, but no observed improvement can then be transferred to another movable group. More generally $\sum D_i-\min_{D_i>0}D_i$ is always sufficient. A harmful withheld sum requires at least one withheld positive exposure.

### Practical upper cutoffs

With fair coins, $w_H<0$ at total $b$ is equivalent to $\sum_i \epsilon_i w_i>b$ for independent random signs $\epsilon_i$ positive on the observed set. Equation (1) retains the total constraint. For larger populations we drop it only when computing the following conservative bounds.

1. An upper bound on the log moment generating function at $t>0$ is $\sum\log\cosh(tD_i)$. Therefore $(\log(1/p)+\sum\log\cosh(tD_i))/t$ is sufficient. The elementary sub-Gaussian version is $\sqrt{2\log(1/p)}\|D\|_2$.
2. Keep the nine largest exposures as exact independent signs. Replace the rest by a centered independent Gaussian with variance equal to their summed squared exposures. Write $Z$ for that sum of signs and Gaussian. For any $u$, a sufficient cutoff is $u+(\mathbb E[(Z-u)_+^3]/p)^{1/3}$.
3. Use the smallest of these deterministic sufficient cutoffs and the deterministic bound above. They all bound the **same** monotone extremal problem. For example, if more total is required, an offending vector can be decreased coordinatewise to the smaller total without removing a negative subset. No optimization uses observed labels or the actual allocation.

For (2), averaging a convex function at $x\pm a$ increases with $a\ge0$. This permits replacing magnitudes by $D_i$. To replace a sign by a Gaussian, the function $q\mapsto[(x+\sqrt q)_+^3+(x-\sqrt q)_+^3]/2$ is convex on $q\ge0$. It is linear or zero up to $x^2$, and above it its second derivative is $3(q-x^2)/(8q^{3/2})$ with matching first derivative at the join. Apply Jensen to the Gaussian squared magnitude, then use independence and Markov's inequality. This is a special case of classical [normal comparison for moments](https://doi.org/10.1214/EJP.v11-371). The implementation uses a finite grid for the exponential bound and scalar minimization for the cubic. It pads thresholds against roundoff. It does not supply a machine-checked interval enclosure.

### How to read a positive high-label result

The cap alone protects every high label regardless of the split. **Strict** improvement additionally requires a positive step and a movable high record on the target side. Under fair coins, observing at least $k$ groups with movable high labels while none remain has probability at most $2^{-k}$ unconditionally. Indeed the entire fixed set of $K\ge k$ such groups would have had to land on the observed side. This is an additional diagnostic with a separate error budget. A count in one direction can be small, especially when the large events are concentrated in a single sequence.

## A different guarantee for prospective sampling

For a fixed model and direction, suppose now that calibration units come independently from a common population. For equal-weight sequences take $X_i(s)$ to be the mean of the sequence's per-row normalized savings divided by $B$. It lies in $[-1,1]$ and is nonincreasing. For a recording-weighted population target, one could instead divide the **sum** by a known almost sure bound on sequence size times $B$. A maximum seen only in the sample is insufficient. The two targets can differ materially.

Under $\mathbb E X_i(s)\le0$ the product $\prod_{i\le n}(1+\lambda X_i(s))$ is a nonnegative supermartingale for any fixed $0\le\lambda\le1$. Average over a prespecified set of bets. Require this average to exceed $1/p$ before approving a step. In the optional synchronized version, use a **common step** across a fixed set of deadlines and require the test to pass at all of them.

If any positive fractions are unsafe in population, take the first boundary of nonpositive expected gain, using the right limit at zero. With finitely many deadlines one deterministic deadline attains that boundary. Its test is valid there by continuity and is nonincreasing in the tested fraction. Approving any unsafe fraction at any time entails crossing the same test's boundary. Ville's inequality bounds that event by $p$. This explains why a continuous search and a synchronized conjunction can avoid paying for many tests here. It does not justify using this argument on a random finite complement, whose true boundary depends on the observed split.

Power has a cost. Let one deadline have mean normalized initial gain $\mu>0$. In the unrestricted class of bounded gains mix its law with probability $\rho>\mu/(1+\mu)$ of a unit losing one at every step. Every positive step then loses in expectation. A level-$p$ procedure cannot approve a positive step by sample $n$ on the original law with probability above $p(1+\mu)^n$. This follows by conditioning the mixture on drawing no contaminating units and taking the limit in $\rho$. The losing unit must be admissible for this converse. In particular four independent calibration units cannot give deterministic approval on even the best constant path at 5% error in that class.

## What was checked and what is new

The [enumerator](../experiments/ray_enumeration.py) checked 57,710 three-step integer paths with up to four groups. The extreme transfer counts and the static subset counts agreed in all 52 comparisons for both independent coins and fixed sample sizes. With bounds 1, 1, 1 and 2 and cutoff two, the worst count on that lattice was two of 16 for fair coins and one of six for fixed size two. The [cutoff tests](../results/rays/cutoffs.csv) separately checked 42 finite sign problems. These are diagnostics, not proofs over real values.

Repeat the checks with the following commands from the study directory.

~~~sh
python -m unittest discover -s tests -p 'test_ray*.py'
python -m experiments.ray_enumeration
~~~

[Learn then Test](https://arxiv.org/abs/2110.01052), [Pareto testing](https://arxiv.org/abs/2210.07913), [conformal risk control](https://arxiv.org/abs/2208.02814) and [conformal policy control](https://arxiv.org/abs/2603.02196) already study statistical safety of tuning. [Confidence sequences for finite populations](https://arxiv.org/abs/2006.04347) and [newer intervals for sampling without replacement](https://arxiv.org/abs/2603.14423) already handle unknown totals. [Betting for means](https://arxiv.org/abs/2010.09686), [sequential forecast comparison](https://doi.org/10.1287/opre.2021.0792) and [anytime-valid conformal risk control](https://arxiv.org/abs/2602.04364) are substantial prior art for the prospective test. Sign concentration and [extremal subset inequalities](https://arxiv.org/abs/1111.6332) are established topics.

The proposed contribution is narrower. It links the universal shape of a relative-improvement path to the **exact worst split error for tuning on one side and benefiting the other**, with a matching construction and an obstruction from dominant groups. The concentration bounds and betting recipes are tools. A priority claim requires a wider search for equivalent order and sampling results. The [empirical audit](ray-results.md) shows the cost of the worst-case requirement.
Further close work includes [PAC Reasoning, Appendix F](https://arxiv.org/pdf/2510.09133), which gives transductive control for the fixed pool. The random remainder alone can lose even when that pool improves. [Active, anytime-valid risk controlling prediction sets](https://papers.nips.cc/paper_files/paper/2024/file/6eb05d8bc6bd7bb6868c64b5802125bd-Paper-Conference.pdf) and [Adaptive Learn-then-Test](https://proceedings.mlr.press/v267/zecchin25a.html) address adaptive collection and selection. [Nonnegative k-sums](https://arxiv.org/abs/1104.1753) is particularly relevant to fixed-cardinality observations. These links narrow the priority question to the specific complement event, the gain-path characterization and its sharp reduction.
