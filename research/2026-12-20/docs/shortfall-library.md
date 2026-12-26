# Auditing a fixed prediction against an optimized reference

[Plan](protocol-253.md) · [Why one or two populations suffice](paired-shortfall.md) · [Which curves can one comparator generate?](shortfall-inverse.md)

An earthquake study may compare a new report against one pool of 15 networks. A tougher question gives the reference its **best blend for each population mix and tail size**, chosen even after seeing the errors. Reoptimizing that blend for every scenario would appear to require an infinite family of fits. We show how to use only the shape of the *candidate's* losses to select a finite set of scenarios. For a bounded-loss model we can also characterize exactly what any finite collection of optimized reference values says about worst regret.

We give proposed proofs below. The question is about optimizing against specified laws. New earthquakes need not follow them. The target here is the mean of the worst fraction of errors, separate from the primary MAE on labels above a magnitude cutoff.

## Setting

Let $A_i$ be a candidate's loss under population i, with $1\le i\le m$. Each available reference action b gives a loss $B_{bi}$ under each population. All these losses lie in $[0,H]$ with $0<H<\infty$. Cross-action dependence is unrestricted. For a probability vector $\pi$ use the same weights for the candidate and all actions. Write
\[
 \lambda_i=\pi_i/p,\qquad
 \Lambda=\{\lambda\ge0:1/u\le \textstyle\sum_i\lambda_i\le1/l\},
 \qquad 0<l\le p\le u\le1 .
\]
The expected shortfall for each loss family X at tail mass p is
\[
 S_X(\lambda)=\min_{0\le z\le H}
 \big[z+\textstyle\sum_i\lambda_i E(X_i-z)_+\big].
\]
This convention takes fractional mass at ties. Write $F=S_A$ and $V=\inf_b S_{B_b}$ on $\Lambda$. Our target is the signed maximum
\[
 D=\max_{\lambda\in\Lambda}\{F(\lambda)-V(\lambda)\}.
\]
With the candidate included in the library this is nonnegative. An action can itself be a fitted predictor. For instance use any convex combination of a menu of point estimates with absolute loss. Each mixture and p requires a distinct optimization of one common combination for that scenario. The oracle returns only $V(\lambda)$.

## Theorem 1. Candidate knots alone

For finite candidate laws, form the set E below, deleting duplicate points. Then
\[
 \boxed{D=\max_{\lambda\in E}\{F(\lambda)-V(\lambda)\}.}
\]

* Include each pure population with p equal to l or u. Along its line of inverse masses $q=1/p$ add $q=1/a$ at each strictly interior break, where a is the cumulative probability of a descending prefix of distinct candidate losses.
* For each $p\in\{l,u\}$ and each population pair, put mass $1-s,s$ on them. Between successive distinct candidate loss levels their survival probabilities are constants $a,b$. When $(1-s)a+s b=p$ has a unique solution strictly between zero and one, include that mixture.

The number is at most of order $m^2 n$ for at most n candidate atoms per population. This does not involve the number, complexity or support sizes of the reference actions. It does involve the cost of optimizing one reference value per query.

**Proof.** The reference is concave as an infimum of affine functions. All slopes are bounded, giving continuity even for an infinite library. Since the maximization in the target commutes with the supremum over b, the [single-reference support result](paired-shortfall.md#a-support-theorem-that-covers-several-tail-fractions) restricts the search to the listed lines. This remains true without a best action by taking suprema, and continuity gives a maximizing scenario. Equivalently one may maximize against one fixed reference supporting plane at a time. A saddle point then needs to preserve only one threshold derivative, so an extreme maximizer has one nonzero coordinate or two at a fixed total.

For any nonnegative bounded X we have the identity
\[
 S_X(\lambda)=\int_0^H \min\{1,\textstyle\sum_i\lambda_i P(X_i>t)\}\,dt. \tag{1}
\]
Indeed the survival sum is decreasing. Splitting the integral at its crossing of one gives the threshold formula, with the endpoints allowed. On every line above, the empirical candidate is piecewise affine with changes only at the specified points. On each affine segment $F-V$ is convex and takes a maximum at an endpoint. This proves the claim.

One immediate consequence concerns fitting. If $A_i$ is a convex loss in new forecast parameters, D is convex in these parameters by the jointly convex threshold formula. At a current iterate, recompute its candidates for E and find a maximizing scenario. A subgradient of the candidate's shortfall there is a subgradient of D. This gives a separation procedure. Reusing the first iterate's E forever could miss a new maximum.

## Theorem 2. A sharp range from finitely many oracle replies

Suppose we have queried any points $x_j\in\Lambda$ and received values $v_j$. Even interior queries are allowed. Keep H fixed. Define
\[
  K=\{(z,g):0\le z\le H,\quad 0\le g_i\le H-z\},\qquad
  L_k(x)=z+x\cdot g,\quad k=(z,g).
\]
A function V arises from **some library** of bounded losses if and only if it is a nonempty lower envelope of such planes, capped above by H. To prove necessity, use the threshold formula, including $z=H$. For sufficiency take one action per plane. Under population i it has loss H with probability $g_i/(H-z)$ and loss z otherwise. For $z=H$ take a constant. Equation (1) gives $\min(H,L_k(x))$ exactly. One can couple all these losses by using a common uniform variate within each population.

Define the feasible sets of planes
\[
 K_*=\{k\in K:L_k(x_j)\ge v_j\text{ for every }j\},\qquad
 K_j=\{k\in K_*:L_k(x_j)=v_j\}.
\]
The replies are jointly possible exactly when $0\le v_j\le H$ and each $K_j$ is nonempty. For necessity take the closure of the generating planes in K. Compactness gives a touching plane for every query. For sufficiency take a plane from each $K_j$ and the constant H.

For compatible replies, set $d_H=\max_{x\in E}(F(x)-H)$ and
\[
 \begin{split}
 D_{\rm hi}&=\max_{x\in E}\left[F(x)-\min_{k\in K_*} L_k(x)\right],\\
 D_{\rm lo}&=\max\left(d_H,\ \max_j \min_{k\in K_j}
                            \max_{x\in E}\{F(x)-L_k(x)\}\right). \tag{2}
 \end{split}
\]
Omit the j term with no observations. **The possible values of D are exactly this closed interval.** All the optimizations in (2) are linear programs, using an additional scalar bound for the inner maximum in the second line.

For the upper endpoint, every comparator plane belongs to $K_*$. Add one plane attaining the displayed maximum gap to any family of touching planes. It preserves every reply and realizes $D_{\rm hi}$. For the lower endpoint any compatible library has a touching plane at every query, and its value is bounded by H. Minimize each touching plane's worst gap separately. Using those minimizers together with H realizes $D_{\rm lo}$. Both constructions use at most the number of replies plus one nonconstant actions. For any two finite attainable value functions their convex combination is also attainable. Take the lower envelope over the corresponding pairs of planes combined with those same weights. K is convex and both sets of planes include the constant H. The maximum over E varies continuously, so every intermediate regret occurs.

These sharpness statements allow a new arbitrary collection of bounded losses consistent with the answers. They need not be sharp for a *specified* neural architecture, a finite known set of calibrated forecasts or a shared parameter model. They use exact responses. Certified numerical intervals can be handled conservatively by keeping the lower bound on every plane and requiring a witness no higher than the upper bound at each query. An unverified optimization estimate can mislead the audit.

## Theorem 3. Optimal value queries on a line

On one pure line parametrize by inverse tail mass, and on one pair line by s. Write f for the known candidate shortfall and b for the unknown optimal reference value. Assume both endpoints must be queried. A one-point domain only needs one query. For a sample $x_0<\cdots<x_k$ let I denote straight-line interpolation and put
\[
 M=\max_j(f(x_j)-b(x_j)),\qquad
 \Delta=\max_x\{f(x)-If(x)\}.
\]
Then the largest signed excess on this line lies in $[M,M+\Delta]$. More tightly it is at most $\max_x(f(x)-Ib(x))$. These follow from concavity of b. On either line the tighter upper bound is **attainable by a library for any feasible data**.

* On a pure line $q\ge1$, every value curve is increasing in the weak sense, concave, bounded by H, and has supporting lines with nonnegative intercept. The interpolant has these properties too. Extend the first segment back to 1 and the last queried value horizontally to infinity. This polygon equals a nonnegative combination of $\min(1,q/c)$, $c\ge1$. Use height equal to c times the drop in slope at c and put the initial intercept at 1. These heights sum to the last value. Take a survival function equal to $1/c$ on successive intervals of those lengths, ordered by increasing c, and zero afterwards. Equation (1) gives exactly this polygon for **one** loss law.
* On a pair line each supporting plane of a realizing library has both extrapolated endpoint values in $[0,H/p]$. Each secant over two observations has its extrapolated values at least the corresponding observed endpoint values, by concavity. The extrapolation to zero is bounded above by an active supporting line at the right observation, evaluated at zero. Use the left observation for the other endpoint. Thus the secant values $a,b'$ at zero and one are also in $[0,H/p]$. Take the two losses to equal H with probabilities $pa/H,pb'/H$, zero otherwise. This realizes the secant capped at H. The lower envelope over segments gives the whole interpolant. A single pair of laws can require more care, as the [inverse result](shortfall-inverse.md) shows.

Here is the exact adaptive statement. With at most $k+1$ value queries, let the aim be an interval guaranteed to contain the maximum **on this line**, minimizing worst possible interval length over unknown reference libraries. For a deterministic strategy knowing f in advance, the optimum is
\[
 e_k(f)=\min_{x_0<\dots<x_k}\max_x(f(x)-If(x)). \tag{3}
\]
No adaptive strategy improves on an optimal fixed partition. For the lower bound, answer every query with the value of f itself. A comparator identical to the candidate gives zero regret. Another library realizing If gives regret $\Delta$ with exactly the same answers, even if queries depended on the earlier replies. Both can include the original candidate. For the upper bound use the interval already proved. A guaranteed two-sided point estimate has half this minimax error. Repeated points can be discarded. Continuity and compactness with coincident points allowed give an optimizer, and spare points can be added.

An equivalent way to choose points for a tolerance is to extend each chord as far right as feasible and start the next chord there. Restricting a chord to a smaller interval and joining the new endpoints of f can only decrease the maximum gap. By induction no partition with the same number of chords can have reached farther. This greedy argument works on a fixed finite set of admissible sample locations as well, provided the gap is checked over the entire domain. With an empirical candidate, only its knots in the interval need checking. On several lines, the maximum of the per-line upper bounds remains safe. The one-line lower bound is **not** an assertion of optimality for sums of separate query budgets. Values on different lines may help one another under a common library.

The [sharp worst-case constants](shortfall-complexity.md) quantify the value of knowing the candidate shape before choosing the reference queries.

## Prior work and limits on priority

* The shortfall formula is classical, including [Rockafellar and Uryasev](https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf). [Tselishchev](https://arxiv.org/abs/1910.00640) proves concavity under distribution mixing. [Huang, Zhu, Fabozzi and Fukushima](https://doi.org/10.1016/j.ejor.2009.07.010) explicitly compare CVaR with an optimal portfolio chosen for each distribution. The regret criterion itself has precedent. See also [Fiechtner and Blanchet](https://arxiv.org/abs/2504.10796) for distributionally robust regret with Wasserstein uncertainty.
* [Reid and Williamson](https://www.jmlr.org/papers/v12/reid11a.html) derive detailed integral representations of risk curves in binary experiments. [Regret-based utility elicitation](https://ijcai.org/proceedings/2005/19) uses constraints and minimax regret to guide questions. [Gavrilović](https://www.sciencedirect.com/science/article/pii/0022247X75900955) studied optimal linear approximation to a given convex curve, and [Rote](https://page.mi.fu-berlin.de/rote/Papers/pdf/The%2Bconvergence%2Brate%2Bof%2Bthe%2BSandwich%2Balgorithm%2Bfor%2Bapproximating%2Bconvex%2Bfunctions.pdf) studied adaptive convex approximation. Neither the generic lower-envelope argument nor greedy chord selection is a priority claim.
* The proposed results to check for overlap are the **candidate-only scenarios for the joint mixture and tail interval**, exact bounded shortfall realizations of the endpoint problems in (2), the difference between one law pair and an optimized library, and the associated sharp oracle costs. A literature search cannot establish first publication. The legal set of reference actions matters to every sharpness assertion.
