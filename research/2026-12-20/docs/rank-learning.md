# It can be easy to estimate the gain and hard to issue the forecast

[Question](protocol-211.md) · [Rank game](rank-game.md) · [Implementation](../experiments/rank_learning.py) · [Numerical results](rank-population.md) · [Whole path question](protocol-221.md)

Suppose the probabilities, order, range of magnitudes and possible errors in the rank law are all specified correctly. The only sampling uncertainty here is **which types of signals we will see and how often**. A rule can exploit very precise cancellations among the types present in training. A small change in their frequencies on new signals can turn these cancellations into systematic losses.

Here are three proposed results for the same game.

1. The empirical optimal **value** is uniformly accurate to order $1/\sqrt N$ in mean absolute error with N independent signals.
2. Every exact empirical **policy** can have a constant regret on a sequence of growing problems, even allowing the best imaginable handling of signal types missing from training.
3. A different algorithm issues a policy with expected regret of order $1/\sqrt N$, uniformly in the number of ranks and types. This rate cannot be improved on the full class, even with just two types and two ranks.

This is an accuracy statement for the specified decision problem. The observations required by this result are independent copies of the entire forecast design at one price. They need no labels. Using the same observations to fit the design, making the probability band data dependent or treating millions of correlated recordings as independent would need further analysis.

## Setup

Write a signal as $X=(Q,a,c,e,b)$, with $0\le Q(0)\le\cdots\le Q(m)\le1$, action x and reference a in the span of Q, $|c|\le1$, $0\le e,b\le1$. The payoff at rank k is

$$
f_X(x,k)= b[c(a-x)-e|x-a|+(1-e)(|a-Q(k)|-|x-Q(k)|)].
$$

Use a fixed nonempty band of CDFs on the ranks. For a measurable policy $\pi$ let $J(\pi)=\min_H E_X E_{k\sim H} f_X(\pi(X),k)$ and $V=\sup_\pi J(\pi)$. The same H is used throughout the expectation over new signals. For a fitted policy we take this minimum **after seeing training**. Regret is $V-J(\pi)$. The baseline always gets zero. The number of ranks is finite with no relation required to the sample size.

The elementary facts driving the bounds are $|f|\le2$ and, for any feasible x and $l\le r$,

$$
|f_X(x,l)-f_X(x,r)|\le 2[Q(r)-Q(l)] .
$$

The variability bound is independent of the choice of x. It also holds for choices made in response to observations.

## 1. The value

Let $v_j=1-2H(j)$ for $j=0,\ldots,m-1$. Define $d_j,r_j$ as the gap lengths below and above a. By the [one-signal calculation](rank-game.md), the maximum expected payoff against H is
$$
D(X,v)= b\sum_j d_j[c-e-(1-e)v_j]_+ + b\sum_j r_j[(1-e)v_j-c-e]_+ .
$$
A measurable maximizing response is obtained by taking the positive movements and splitting tied movements in half. We have $V=\min_v E D(X,v)$. For example, take the closure in finite-dimensional space of all vectors of expected pure-rank payoffs and their mixtures. This gives a compact convex game with H. Finite-dimensional minimax applies. Randomizing policies adds no value by pointwise concavity, and taking the closure does not change the supremum. The same equality holds for an empirical distribution.

**Nested means lemma.** For any finite ordered list of random variables $Z_j\in[0,1]$ nondecreasing in j on each row, the expected supremum error of their N sample means is $O(1/\sqrt N)$. Draw an independent uniform on each row and replace all its entries by indicators of exceeding that uniform. Jensen's inequality bounds the original error by that for the indicators. They are the empirical CDF of the first crossing indices, allowing a sentinel past the last index. Integrating the [Dvoretzky–Kiefer–Wolfowitz bound](https://doi.org/10.1214/aop/1176990746) proves the claim. Complements cover decreasing lists.

Start with D at the all-minus-one vector. Integrate its coordinate derivatives along each coordinate up to $v_j$ and exchange the finite sum and the level integral. At a level u the coordinates with $v_j\ge u$ form one prefix. Each derivative is the difference between nonnegative contributions from upward and downward movement. The sum of each part over any prefix is bounded by one and increases with prefix length. The nested means lemma controls the expected supremum over prefixes for each u. Integration over $[-1,1]$ and the scalar error at the starting point give
$$
E\sup_v |(\widehat P-P)D(X,v)|\le C/\sqrt N.
$$
The absolute difference of the minima is no larger. This argument does not require any margin between score and sign. Such margins matter for transferring the best response.

## 2. A failure shared by every empirical optimum

Use m pairs of types with $N=6m$. For pair j both maps equal $\mathbf 1\{k\ge j\}$, for $j=1,\ldots,m$. Set $b=1,e=0$ and allow every rank law. A donor has reference 1 and a recipient reference 0. Each donor type has probability $5/(6m)$ and each recipient type $1/(6m)$. Write
$$
\gamma_j=-j/(2m),\quad \delta=1/(8m),\qquad
c_{jD}=\gamma_j+\delta,\quad c_{jR}=\gamma_j-\delta .
$$

Let d and r denote the two sample counts at a pair. Let p be the donor movement down and q the recipient movement up. Against sign v on this gap the unnormalized payoff is
$$
dp(c_{jD}-v)+rq(v-c_{jR}).
$$
Choose $v=c_{jD}$ if $d\ge r$ and $c_{jR}$ otherwise. This gives the upper bound $2\delta\min(d,r)$, attained against every rank by $dp=rq=\min(d,r)$. The m chosen signs are strictly decreasing and strictly interior. Hence the opposing law has **positive mass at every rank**. Every optimizing policy must have equal empirical payoffs at adjacent ranks, forcing $dp=rq$ separately at each pair. Equality of the total upper bound then forces saturation at every pair. These statements include pairs with one missing type. One can even allow separate moves on identical observed rows and use their mean.

At population frequencies the same calculation gives $V=\delta/3$. Now evaluate a fitted policy just at rank m. Even giving every missing donor zero movement and every recipient unit credit in the unfavorable term, every exact empirical optimizer satisfies
$$
J(\widehat\pi)\le B_m=\delta-\frac1{6m}\sum_{j=1}^m (1-\gamma_j)(5F_j-1),
\qquad F_j=\frac{\min(d_j,r_j)}{\max(1,d_j)}.
$$
Indeed its actual contribution before the common denominator is $(\gamma_j-1)(5p_j-q_j)+\delta(5p_j+q_j)$, with $p_j\ge F_j,q_j\le1$.

For fixed j the joint counts converge to independent Poisson variables of means 5 and 1. A finite lower bound on the limiting expectation of F is
$$
S=e^{-6}\sum_{d=1}^{12}\sum_{r=1}^{6}
\frac{5^d}{d!\,r!}\min(1,r/d)>0.2377.
$$
Consequently $\limsup E B_m\le-1.25(5S-1)/6<-0.039$. Replacing one sampled signal changes at most two F values and changes B by at most $2.5/m$. Bounded differences give $P(B_m-E B_m\ge t)\le\exp(-2mt^2/37.5)$. Thus, with probability tending to one, **every** empirical optimum has population gain below $-0.02$ while the reference gets zero. This is a uniform failure on growing problems. It does not assert pointwise inconsistency for one fixed finite population.

## 3. A policy that transfers

Take $N=2n$, ignoring a last observation if necessary. The algorithm uses the first n rows to estimate $q(k)=E Q(k)$, giving $\widehat q_0$. Set $L=\lfloor\log_2\sqrt n\rfloor$ and use nested dyadic bins of widths $w_j=2^{-j}$ through depth L. Include 1 in the last bin. The [window representation](universal-rank.md#step-1-reduce-a-band-to-windows) expresses any adverse law as a mixture with fixed masses of choices inside rank intervals.

* For each interval, build a binary tree by intersecting its ranks with the bins of $\widehat q_0$. Collapse single-child nodes. Retain the smallest rank in each final bin. A branching node at depth j starts with right-child probability one half.
* At step t the trees give a law $H_t$ before the next signal is seen. Use a pointwise best response $\pi_t$ against this law. On seeing signal $X_t$, evaluate the resulting payoff at all retained ranks.
* Propagate the payoffs up using the old shares. At every branching node subtract $\eta_j$ times the right-minus-left payoff from its right share, projecting back to $[0,1]$, with $\eta_j=1/(2\sqrt{nw_j})$. This player minimizes.
* Issue the **average of the best-response actions** on the future signal. The code stores sorted sign values at each retained gap and evaluates tie shares by two binary searches. Only the order statistics per gap matter.

### The tree's cost

Let $D_i=\|\widehat q_i-q\|_\infty$ for the first and second sample means, $i=0,1$. Both have expectation $O(1/\sqrt n)$ by the nested means lemma. At any node at depth j with extreme ranks l,r, the sum over the second sample of $Q_t(r)-Q_t(l)$ is at most $n(w_j+2D_0+2D_1)$. Differences of child payoffs are bounded by twice this physical span per step, so the sum of squared differences is at most four times the sum of spans.

Comparing projected gradient descent to either child costs at most $1/(2\eta_j)+(\eta_j/2)\sum_t g_t^2$ for gradients $g_t$, by expanding the squared distance before and after projection. This is at most
$$
2\sqrt{nw_j}+2\sqrt{n/w_j}(D_0+D_1).
$$
Telescope along the path of **any** comparison rank. The final bin costs at most $2n(w_L+2D_0+2D_1)$. The bounds hold simultaneously for every path. The geometric sums and the mean bounds on D give expected total cost $O(\sqrt n)$, including after mixing the trees with their fixed probabilities. There is no union over windows.

### From realized payoffs to the population

Write $M(k)=\sum_t(f_{X_t}(\pi_t(X_t),k)-E_{t-1}f_{X_t}(\pi_t(X_t),k))$ on the second sample. Conditional expectation is over the new signal. We need $E\max_k |M(k)|=O(\sqrt n)$, since the rank can be chosen after training.

Use dyadic covers through depth L again, this time based on **true** q, taking one rank in each occupied bin. The root contributes $O(\sqrt n)$ by the second moment. Between child and parent representatives at depth j the centered martingale increment $\xi_t$ is bounded by 4 and has conditional variance at most $4d$ for $d=2^{1-j}$. For the partial sum T before that step expand $(T+\xi_t)^4$ and use $4|T||\xi_t|^3\le2T^2\xi_t^2+2\xi_t^4$. With $E T^2\le4(t-1)d$ and $E\xi_t^4\le64d$, summation gives
$$
E\left|\sum_t\xi_t\right|^4\le64 n^2d^2+192nd.
$$
Bound the maximum over at most $2^j$ edges by the fourth root of the sum of fourth moments. Its expectation is $O(\sqrt n\,2^{-j/4})$ since $2^j\le n$. This sums geometrically. The remaining difference from a rank to its last representative is at most $2n(2w_L+2D_1)$ by the physical variation bound on both realized and mean terms. This proves the uniform claim, including adaptive responses.

Each conditional expected payoff against $H_t$ is at least V by the best response. The tree comparison and the uniform martingale bound show that the expected minimum over H of the **sum** of the population payoffs is at least $nV-O(\sqrt n)$. Concavity in x ensures the issued average does at least as well as the average of these payoffs for every H. Division by n proves the rate.

### Matching lower rate

Take just two types with common map $(0,1)$, references $(1,0)$, scores $(1/2,-1/2)$, $e=0,b=1$, unrestricted ranks. If the donor probability is p, movements l,r give value
$$
\tfrac12(pl+(1-p)r)-|pl-(1-p)r|,\qquad V=\min(p,1-p).
$$
Use $p=1/2\pm h$ with $h=1/(8\sqrt N)$. Under the plus law any $l\ge r$ loses at least h. Under the minus law the reverse ordering does. So the average regret of any fitted policy over the two cases is at least h times the best equal-prior testing error. The product KL divergence is $2Nh\log[(1+2h)/(1-2h)]\le 8Nh^2/(1-2h)\le1/6$. Pinsker's inequality keeps the testing error above 0.35. This proves a constant times $N^{-1/2}$ even for randomized learners. The [exact binomial check](../results/rank_learning/two.csv) computes the sharper testing factor for five N values.

## How this relates to earlier results

* [Zhang et al.](https://proceedings.mlr.press/v130/zhang21a.html) study empirical saddle points under several regularity conditions. [Nguyen, Westerhout and Guo](https://arxiv.org/abs/2604.25153) study sample averages without smoothness. [Carmon et al.](https://proceedings.mlr.press/v238/carmon24a.html) show why dimension matters for empirical optimization in stochastic convex learning. Our separation concerns a specific ordered absolute-loss game, with the same maps and uncertainty set for training and deployment.
* The algorithm uses established ideas from [online learning with stochastic adversaries](https://arxiv.org/abs/1104.5070), [algorithmic chaining](https://proceedings.mlr.press/v65/cesa-bianchi17a.html) and [hybrid online learning](https://arxiv.org/abs/2401.15520). A recent [sequential covers result](https://arxiv.org/abs/2611.00788) studies binary VC classes with unknown input law. Here physical distances bound every action's variation across ranks. This permits an elementary construction with no dimension factor in the statistical bound. Arithmetic and storage costs still depend on the grid.
* [Agarwal and Zhang](https://arxiv.org/abs/2202.05436) optimize worst regret over distribution shifts. Our comparator is a given point reference and the uncertainty is a shared law of ranks. No guarantee covers arbitrary shifts in the signal population.

The proposed contribution is the separation and its remedy under these assumptions. The general learning tools and the distinction between value and policy have substantial precedents. Independent review is still needed.
