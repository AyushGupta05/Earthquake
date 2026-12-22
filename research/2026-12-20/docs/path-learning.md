# Learning one robust forecast for every tail price

[Question](protocol-221.md) · [Algorithm](../experiments/path_learning.py) · [Population tests](path-population.md) · [Finite theorem](universal-rank.md) · [Single-price result](rank-learning.md)

A user may decide later how much extra weight to give large events. We want to give them **one forecast distribution at each new signal**. Their ordinary weighted median should compete with the best robust policy at whichever price they choose. The price can depend on all training results.

The following is a proposed statistical result. It combines the order in the [finite reduction](universal-rank.md) with the physical variation bound in the [one-price analysis](rank-learning.md). The important step is to measure how accurate an entire set of surrogate atoms is by looking at **only ordered prefixes of the signals and pure ranks**. That test itself is learnable.

## Statement

Use the class intervals and CDF windows from the finite reduction with no private mass. Each interval has length at most 1 after scaling. Each independent observation provides the reference A, all maps Q, and the class masses $b_c$ between zero and one. These are properties of a signal and a fixed probability model. Conditional on class, the same unknown marginal law of ranks must hold across signals. The CDF bands are fixed in advance. Use two classes, or an ordered likelihood-ratio family in which the order is known from a scalar score T, lower scores indicating greater relative chance of higher classes. Equal T must give equal ratios. With two classes we can take $T=p_0/p_1$, including the value infinity. Assume integrable references. Each action can be restricted to the overall label interval.

For a policy x define its worst class gain $G_c(x)$ as in the finite reduction with sums over signals replaced by population expectations. Let $V(\lambda)=\sup_x\sum_c\lambda_cG_c(x)$ with all $\lambda_c>0$ and $\sum_c\lambda_c=1$. The following bound is for **the original coupled gain**, not just the value in a surrogate model.

**Proposed theorem.** From $2n$ independent signals one can learn the surrogate distributions below. For the resulting weighted medians $x_\lambda$,
$$
E_{\rm train}\sup_\lambda\left[V(\lambda)-\sum_c\lambda_cG_c(x_\lambda)\right]\le C/\sqrt n
$$
for two classes. There is no factor for the number of ranks, windows, signal types or prices. For K ordered classes the elementary proof gives $CK/\sqrt n$. The rate in n cannot improve uniformly even with two positive class probabilities, two ranks in each interval and high prices at least one. The bound makes no claim that the fixed prior model is correct, nor that the guarantee holds after estimating the maps and priors on these same rows.

### A check on a proposed table of atoms

Fix a class and project A onto it, calling the result a. Work in coordinates within this class. The omitted term $E b|A-a|$ adds the same constant to every gain in the argument. For one window W and prefix S of the score order put
$$
C_S(r)=E b[(a-Q(r))_++1_S(Q(r)-a)],\qquad
h(S)=\min_{r\in W}C_S(r).
$$
Include both sides of every threshold and the empty and full prefixes. Define
$$
\begin{aligned}
A_S(y)&=2h(S)+E[b(1-2\,1_S)(y-a)],\\
g(y,r)&=E b[|a-Q(r)|-|y-Q(r)|],\qquad g_W(y)=\min_{r\in W} g(y,r),\\
D_W(z)&=\sup_S A_S(z)-g_W(z).
\end{aligned}
$$
Here z denotes the atom of an arbitrary proposed rule on this window. Use one such atom per window, ordered by the window probability coordinate for every signal. The discrepancy $D_W$ is nonnegative because $g_W(y)\le A_S(y)$ for all S. This last inequality follows by bounding the negative absolute value with either signed branch according to S. No unknown labels enter this computation.

For the other direction the triangle inequality gives $g_W(y)\ge g_W(z)-E b|y-z|$. The latter is separable in the signals. Use the window probability weights $\omega_W$ from [the band decomposition](universal-rank.md#step-1-reduce-a-band-to-windows) and put $\Delta_c=\sum_W\omega_W D_W(z_W)$. Then **for every price**
$$
0\le V(\lambda)-\sum_c\lambda_cG_c(x_\lambda)\le\sum_c\lambda_c\Delta_c.
\tag{1}
$$

To see this, take a probability coordinate v in W and the prefix where the conditional median coordinate $t_c(X)$ in [Step 4](universal-rank.md#step-4-why-one-order-works-for-all-prices) exceeds v. At mass zero ignore the signal in this class. In each class the likelihood-ratio order makes this set a prefix, up to zero-mass entries. For any competitor y,
$$
g_W(y)\le A_S(z)+E[b(1-2\,1_S)(y-z)].
$$
After integrating over v and summing classes with prices, the coefficients on y cancel at every signal. Thus in this last affine term we may replace y by the median $x_\lambda$. Since z is ordered across windows, its signed difference from the median is $-|x_\lambda-z|$ almost everywhere in v. Now use $A_S(z)\le g_W(z)+D_W(z)$ and the triangle inequality. This proves (1), including ties, and bounds the gap to the separable lower objective too.

### A zero-discrepancy population rule exists

Randomize the position of each tie using a fresh uniform U within its score group. More precisely let $s=P(T'<T\mid T)+U P(T'=T\mid T)$ for an independent copy $T'$. Then s is uniform on the unit interval. Use fractional prefixes $s\le t$. Each $C_t(r)$ is Lipschitz in t since the added contribution is bounded by one. For every t take the smallest minimizing rank $r(t)$ in W. As t increases this rank cannot increase, by the fact that $C_t(r)-C_t(l)$ is nondecreasing for $r>l$. Across windows for the same t it cannot decrease, because both endpoints move right.

Set $Z=Q(r(s))$ and use $z=E[Z\mid X]$ to remove tie randomization. For almost every t, the derivative of the minimum h is the derivative of its selected branch. Indeed all finitely many branches and their minimum are differentiable off a null set and a touching difference has derivative zero there. Integrating the derivative of the conditional integral gives
$$
E[b(Z-a)1_{\{s\le t\}}]=h(t)-h(0).
$$
So $A_S(Z)=h(0)+h(1)$ for each fractional prefix, and $A_S(z)$ has this value for the original score prefixes. For any pure rank r choose the fractional prefix where $r(s)>r$. On this prefix $Z\ge Q(r)$ and on its complement $Z\le Q(r)$. Expanding the absolute value gives
$$
g(Z,r)=2C_S(r)+E[b(1-2\,1_S)(Z-a)]\ge h(0)+h(1).
$$
Jensen gives the same lower bound for z. Hence $D_W(z)=0$ simultaneously for all windows. This is also a direct population proof of the simultaneous representation. It avoids a limiting interchange of policies and prices.

## Learning the check

Split the observations in half. Learn each class separately, scaling its physical interval to $[0,1]$ for the algorithm and returning atoms in the original units.

1. Use the first n observations to compute the empirical score CDF, mean $\widehat q(r)$ of each Q coordinate, and $\widehat h_W(S)$ for all prefixes ending at an observed score and the empty prefix. All ties enter together. For each window set up two independent **maximizing** trees. One has pure choices of a rank in its allowed interval. The other has pure choices of a score prefix. Use the dyadic construction in [the single-price result](rank-learning.md#3-a-policy-that-transfers), on $\widehat q$ and the empirical prefix probability respectively.
2. At each of the next n steps let $P_W$ be the current rank distribution in each window. Let $\tau_W(X)$ be the probability under its prefix distribution that X belongs to the selected prefix. Both distributions are fixed **before** seeing that observation. Choose the ordered actions $z_W(X)$ minimizing
$$
\sum_W\omega_W\left[(1-2\tau_W(X))z_W+ E_{r\sim P_W}|z_W-Q(r)|\right].
$$
The same b multiplies every window at that signal, so it does not change the minimizer.
3. Give the rank player reward $b(|z_W-Q(r)|-|a-Q(r)|)$ and the prefix player reward $2\widehat h_W(S)+b(1-2\,1_S)(z_W-a)$. Each updates all nodes as in the single-price argument, adding the projected gradient for maximization. The step sizes at depth j are $1/(2\sqrt{n2^{-j}})$ for rank and $1/(4\sqrt{n2^{-j}})$ for prefix.
4. Average each of the n **physical atoms as functions of X**. Retain the window probabilities. For a new signal this gives a distribution even before the price is known.

**Computing step 2.** Between consecutive grid values, the derivative at window W is $2\omega_W(F_W(r)-\tau_W)$ where $F_W$ is the cumulative rank probability. The windows whose actions are to the left form a prefix. Choose the prefix maximizing the sum of these derivatives, since keeping them to the left avoids paying that sum. As r increases the shortest maximizing prefix cannot shrink. This follows because the difference in favor of any longer over any shorter prefix is nondecreasing. Thus these choices specify ordered minimizing ranks simultaneously across physical gaps. Restrict them to the respective allowed windows by clipping, which preserves order and cannot raise any individual objective. Duplicate grid values do not affect the result.

The selected indices depend on the score range, rank probabilities and prefix probabilities. They are independent of the gaps' physical lengths. The [implementation](../experiments/path_learning.py) accumulates their frequencies into a lookup table so that deployment requires only a score lookup and a weighted sum of the new Q values. A single call uses one signal. The statistical rate is dimension free for two classes. Memory and arithmetic still depend on grid sizes and training size.

## Error bound

First, uniformly over prefixes and ranks, the error of $\widehat C_S(r)$ is $O(1/\sqrt n)$ in expected supremum. The term $b(a-Q(r))_+$ is an ordered list. For the product $bQ(r)1_S$, use an auxiliary independent uniform per observation to replace the first factor by a nested indicator. Jensen reduces the expected error to a bivariate empirical CDF over lower rectangles, indexed by the score and the first crossing rank. The same argument works for $ba1_S$. Apply the bounded [VC empirical process inequality](https://arxiv.org/abs/1504.00143) for rectangles of fixed dimension. Taking minima gives a bound on all $\widehat h_W$ at once. The same argument handles uniform DKW errors for scores with atoms.

Let $D_0,D_1$ be supremum absolute errors of the two empirical score CDFs. Use separate notation for the corresponding rank-mean errors. For the two maximizing players compare total reward with the best fixed pure choice in hindsight.

* **Ranks.** The rank player obeys exactly the physical variation bound and therefore the expected $O(\sqrt n)$ regret proof of [P211](rank-learning.md).
* **Prefixes.** In a node of width w the empirical prefix probabilities differ by at most w, as do the empirical minima $\widehat h$. The single-step reward spread is at most $2w+2\,1_B(X)$, where B is the score interval between the extreme prefixes in that node. Its count in the second sample is at most $n(w+2D_0+2D_1)$. Thus the sum of squared spreads is at most $16n(w+D_0+D_1)$ for $w\le1$. The same projected-gradient path sum is $O(\sqrt n)$ in expectation. Every actual prefix has an empirical representative with the same membership on the first sample. For any two with identical membership there, the second-sample count of the difference is bounded by $2n(D_0+D_1)$. This also covers tails beyond the observed scores and strict thresholds. The resulting extra expected cost is $O(\sqrt n)$.
* **Population transfer.** For ranks apply the uniform martingale argument in [P211](rank-learning.md#from-realized-payoffs-to-the-population). For prefix comparisons the term involving $\widehat h$ cancels after centering. The remaining differences are bounded by twice an indicator of a score interval. Use the identical fourth-moment proof with the true prefix probability as the dyadic coordinate. It suffices to cover the finite list of original first-sample representatives conditional on the first sample, with the last-bin remainder controlled by $D_1$. The other prefixes are within $2D_0$ in population probability of that list. The expected error is $O(\sqrt n)$ for each window. Integrating by the fixed weights incurs no multiplicity factor.

At every step, replacing the learned response by the zero-discrepancy population rule can only increase the opponents' total mixed reward by step 2. In population this comparison rule gives nonpositive combined reward against every pair of pure choices after replacing $\widehat h$ with h. The expected cost of that replacement over n steps is $O(\sqrt n)$. Apply the preceding regret and transfer bounds, then replace the empirical minima by the population ones also for the hindsight competitors. This bounds the expected sum of the per-window maxima of the **cumulative population rewards**, weighted by $\omega_W$, by $O(\sqrt n)$. Convexity of each discrepancy in z and averaging the actions give $E\Delta_c=O(1/\sqrt n)$. Inequality (1) proves the theorem.

### Positive two-class lower bound

Use two types, donor and recipient, with reference 1 and 0 respectively. Low labels can be 0 or 1 at a shared unknown rank. The high label is known to equal 1, a labelled copy of the common boundary. Low masses are both $1/2$. High masses are $1/8,3/8$. These are valid positive probabilities after dividing each row by its total and using that total as its bounded signal weight. At equal prices each signal's low class is dominant, so projecting into $[0,1]$ helps.

If the donor frequency is p, movements l down and r up have normalized gain
$$
\tfrac14[-pl/4+3(1-p)r/4-|pl-(1-p)r|].
$$
Balancing the two amounts and saturating the smaller gives $\min(p,1-p)/8$. For $p=1/2+h$, choosing $l\ge r$ loses at least $5h/8$ when $h\le1/16$. For $p=1/2-h$, choosing $r\ge l$ loses at least $h/8$. Both follow by maximizing the displayed expression on the incorrect half of the unit square. Take $h=1/(16\sqrt N)$ for N observations. The two product laws have KL divergence at most $8Nh^2/(1-2h)$, so their testing error is bounded below by a positive constant. Any method returning an entire price path can be queried at equal prices and therefore inherits this lower rate.

## Choosing a rule with held-out inputs

For a fixed candidate, evaluating $\Delta_c$ on independent validation inputs has expected absolute error $O(1/\sqrt n)$. Use the preceding argument for h, the nested prefix lemma for $b(z-a)$ after splitting signs, and the ordered bound on rank variation or the identity $|z-Q|=z+Q-2\min(z,Q)$. A supremum over ranks and prefixes commutes with a uniform bound. Sum **expected** errors by window probabilities. With values restricted to a unit interval, one validation input changes the estimate by at most a constant divided by n. Bounded differences and integration of a union bound over M training-dependent candidates give expected uniform error $O(\sqrt{\log(2M)/n})$ conditional on training.

For two classes and normalized high price $t\in[1/2,1]$, the maximum of $(1-t)\Delta_0+t\Delta_1$ is $\max((\Delta_0+\Delta_1)/2,\Delta_1)$. Select the smallest validation estimate of this number. Its expected true worst-price regret is no larger than the best candidate's expected **discrepancy bound** plus twice the uniform error. It inherits the learning rate for a fixed list containing the tree learner. A loose bound can rank good policies badly. [P224](price-aggregation.md) minimizes validation regret itself.

## Position relative to earlier work

* [Okoroafor, Kleinberg and Kim](https://www.cs.cornell.edu/~mpkim/pubs/optimal-omni.pdf), [Garg et al.](https://arxiv.org/abs/2307.08999) and [Noarov and Roth](https://arxiv.org/abs/2606.20557) study simultaneous prediction for many losses, including via calibration. [Lu, Roth and Shi](https://arxiv.org/abs/2502.12564) develop downstream decision regret for nonlinear losses. [Panprediction](https://arxiv.org/abs/2510.27638) broadens the downstream task family. Simultaneous downstream decisions are a well-developed objective.
* Here the benchmark is the unrestricted policy solving a **coupled robust game**, the unknown object being sampled is the distribution of forecast designs, and the surrogate distribution may lie outside the label ambiguity set. It makes no calibration claim about the labels. The new proposal is the rank-and-prefix discrepancy, its zero witness with tied scores, and its use to learn one ordered atom table at a sharp rate.
* Online-to-batch arguments, empirical minimizer failures and minimizing worst constraints by playing a game are established ideas. See [Sridharan](https://arxiv.org/abs/1204.4145) and the [single-price discussion](rank-learning.md). Independent mathematical and literature review remain necessary.
