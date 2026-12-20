# How much of an early prediction can be revised safely under a model?

[Fixed settings](protocol-12.md) · [one-record algorithm](../experiments/online.py) · [scan](../experiments/viability.cpp) · [comparison](../experiments/online_audit.py) · [linear-program checks](../tests/test_online.py)

The offline [P11 decision](quantile-budget.md) can overspend its modeled budget on a different population. Here the forecasts arrive one at a time at a station. No future station, magnitude or input is available. We can keep the budget at **every** step. There is also a precise limit to how much of an omniscient rule's improvement any online method can promise at that station. The proposed decision computes the entire set of current actions that leave this limit attainable. It chooses the member closest to a desired forecast.

Two cautions are central. The mean budget uses a model of the conditional CDF. It can be wrong on real earthquakes. The comparison to an oracle concerns predicted improvement under unknown ordered large-event rates. It does not assert how often large earthquakes occur. The theorem requires neither distributional assumption as a statement about *the mathematical allocation problem*.

## One sequential problem

An arrival at time \(t\) brings the following information.

* There is one priority \(q_t\in\{1,\dots,m\}\). Lower numbers have higher priority. All priorities are known categories. No ordering of arrivals is required.
* There is nonnegative credit \(b_t\), immediately usable. Set \(B_t=\sum_{i\le t} b_i\). Unused credit carries forward without a cap. No borrowing is allowed.
* A step of length \(x\) incurs convex piecewise linear cost \(C_t(x)\). Purchase the first \(x\) units from successive capacities \(d_{tk}\ge0\) at prices \(0<c_1<\dots<c_K\), with \(0\le x\le\sum_k d_{tk}\). Any capacities and credits can occur, including zero. Horizons can end after any arrival.

For [P12](protocol-12.md), first take the whole movement through nonpositive prices in P11. This contributes estimated saving \(G_t\) relative to the baseline median. Set \(b_t=G_t/4\). Only **additional** positive-price movement enters the problem. Every feasible decision obeys
\[
 \sum_{i\le t}[-G_i+C_i(x_i)]\le -\tfrac34\sum_{i\le t}G_i
\]
at every time. If the quantile assumptions hold conditional on all information used to act, the left side bounds the sum of those one-step conditional expected changes in absolute error. It is not a pathwise bound on observed losses. The original protection against increasing any high-label error and the three decision boundaries hold regardless of these assumptions.

Let \(X_j(t)=\sum_{i\le t:q_i\le j}x_i\). Take \(R_j(t)\) to be the maximum of this quantity in hindsight using the **same sequence of credit constraints at all prefixes**. We seek \(X_j(t)\ge \beta R_j(t)\) for every \(t,j\). This is equivalent to attaining that fraction of optimal paid gain for *every* nonnegative priority value vector \(p_1\ge\dots\ge p_m\). Write \(p\) as a nonnegative combination of prefix indicators. Its oracle cannot exceed the same combination of the prefix oracles. Necessity follows by choosing the indicators themselves. Probabilities constant within these classes are one interpretation. Pointwise membership in a large-outcome set does not necessarily obey the ordering. Adding the same mandatory free gain to both sides preserves the lower fraction, although the sharpness claim applies only to paid gain.

## Computing the offline optimum without knowing the future

Use \(1/c_{K+1}=0\), \(c_0=0\), \(a_k=1/c_k-1/c_{k+1}\), and \(\delta_k=c_k-c_{k-1}\). Start \(W_{jk}=0\), then at arrival \(t\) update
\[
 W_{jk}\leftarrow\min\big\{ B_t,\ W_{jk}
          +\mathbf1\{q_t\le j\}\sum_{\ell\le k} c_\ell d_{t\ell}\big\}.
\]

**Lemma 1.** At every time, the exact optimum is \(R_j=\sum_k a_k W_{jk}\).

**Proof.** Treat each price piece in a history as a separate item of currency capacity \(u_i\), arriving at time \(\tau_i\). One can ignore the order of pieces within an arrival, since any desired total movement can afterwards be purchased at its cheapest cost. The most currency spendable on any subset \(S\) is
\[
 r(S)=\min_{0\le h\le t} \left(B_h+\sum_{i\in S:\tau_i>h} u_i\right)
\]
with \(B_0=0\). This follows either by spending as much as possible on \(S\) at every arrival or by unrolling the minimum recursion above. The feasible nonnegative currency vectors are exactly those satisfying the subset bounds. Singleton and time-prefix subsets recover the individual and cumulative constraints.

This rank function is normalized, monotone and submodular. If the minimizing cuts for \(S,T\) satisfy \(h_S\le h_T\), use \(h_S\) for their intersection and \(h_T\) for their union. Itemwise summation gives \(r(S)+r(T)\ge r(S\cap T)+r(S\cup T)\). Swap the sets for the opposite ordering. Now take all items with priority at most \(j\), in ascending price order. Assign each the marginal increase in rank upon adding it to that list. It is feasible since the increments on any subset sum to at most that subset's rank by diminishing returns. Every price prefix attains its rank, precisely \(W_{jk}\). Weighted summation by parts gives the stated movement and upper bound. \(\square\)

## Exact reserve for arbitrary continuation

Let \(A=B_t-\sum_{i\le t} C_i(x_i)\) be actual cash. Define
\[
 V_{jk}=\frac{B_t}{c_k}+\sum_{\ell<k} a_\ell W_{j\ell}
       =R_j+\sum_{\ell\ge k} a_\ell(B_t-W_{j\ell}),\qquad
 L=\sum_{j=1}^m\sum_{k=1}^K\delta_k [\beta V_{jk}-X_j]_+.
\]
Here \(V_{jk}\) is the oracle value after adding a sufficiently long, purely price-\(k\) opportunity at priority \(j\), without any new credit. For fixed \(j\), \(V_{jk}\) decreases with \(k\), and \(V_{j,K+1}=R_j\).

**Theorem.** With \(H=\sum_k \delta_k/c_k\), the sharp universal fraction is \(1/(mH)\). For any \(0\le\beta\le1/(mH)\), a history meeting all obligations so far permits a feasible policy against **all** continuations if and only if
\[
 X_j\ge \beta R_j\quad(\text{every }j),\qquad A\ge L .
\]
The history must have met the past credit constraints. The state cannot repair earlier violations.

**Necessity.** Give no more credit. Present ranks in the order \(m,m-1,\ldots,1\), and at each rank present single-price offers in order \(K,K-1,\ldots,1\), each of length \(B_t/c_k\). For rank \(j\), earlier offers in this continuation at larger rank indices count neither toward \(X_j\) nor toward its oracle. After the price-\(k\) offer the oracle is exactly \(V_{jk}\). The cumulative additional movement in this block must therefore be at least \([\beta V_{jk}-X_j]_+\). Multiply these requirements by the successive price differences and sum. The sum is a lower bound on cash needed in that block. The blocks do not share any paid movements for this lower bound. Adding over blocks yields \(L\). In particular, after one pure credit \(B>0\) without movement, \(L=m\beta BH\) cannot exceed \(B\). This proves the upper bound, also for randomized actions required to achieve the fraction in expectation on every fixed input prefix, by applying the same argument to expected actions and costs.

**Sufficiency.** Process the new credit first. It increases \(V_{jk}\) by \(b/c_k\) with no change to \(W\) or \(R\). Hence the reserve increases by at most \(m\beta H b\le b\). Next process each positive-price piece, provisionally treating it as a separate single-price arrival. Consider a piece of price \(c_i\), size \(d\) and priority \(q\). Use primes for oracle values after the piece, before a decision. For \(j\ge q\), put
\[
 z_j=\min\{\beta(R'_j-R_j),\, [\beta V_{ji}-X_j]_+\},\qquad
 z=\max_{j\ge q} z_j.
\]

The oracle increment is at most \(d\), either from the recurrence or by deleting this offer from a hindsight plan. Also \(R'_j\le V_{ji}\). Thus \(0\le z\le d\) and \(X_j+z\ge\beta R'_j\). For \(k\le i\) the saturated value has not changed. For \(k>i\), \(V'_{jk}-V_{jk}\le R'_j-R_j\) and \(V'_{jk}\le V_{ji}\). Increasing \(X_j\) by \(z\) therefore prevents **any** reserve term for this rank from increasing. When \(z>0\), a rank achieving the maximum has \(\beta V_{jk}-X_j\ge z\) at every \(k\le i\). These terms alone release \(\sum_{k\le i}\delta_k z=c_i z\), enough to pay for the decision. Other ranks are unchanged. This preserves viability inductively.

After processing all pieces, buy their total movement at the cheapest possible cost at the same arrival. This cannot cost more. The oracle update and rank gains are unchanged. The initial zero state is viable, proving attainability and the theorem. \(\square\)

**Variants.** One can use a separate nonnegative \(\beta_j\) for each prefix with \(H\sum_j\beta_j\le1\), replacing \(\beta\) inside each rank by \(\beta_j\). The same proof gives the sharp region for simultaneous prefix guarantees. The upper bound uses unrestricted streams of prices, capacities and credits. It may be loose for a narrower family of forecasts from a particular physical model.

## Decision available now

After adding the credit and updating the oracles, but before paying for the new movement, retain all \(x\in[0,\sum_k d_{tk}]\) satisfying
\[
  x\ge \max_{j\ge q_t}[\beta R_j-X_j]_+,\qquad
 C_t(x)+\sum_{jk}\delta_k[\beta V_{jk}-X_j-\mathbf1\{j\ge q_t\}x]_+
       \le A_{\rm previous}+b_t .
\]
This is a nonempty closed interval by convexity and the theorem. The nearest member to any desired movement minimizes current deviation subject to all possible future obligations. It need not minimize a global sum of deviations over time. An implementation needs \(O(mK)\) persistent memory per stream. The piecewise linear boundary can be obtained by sorting the knots and scanning slopes. The Python reference enumerates knots and evaluates the bill at each for clarity. The compiled scan instead cuts off infeasible points using supporting lines until it hits the nearest boundary. Checks on small histories [solve LPs for the entire saturating continuation](../tests/test_online.py), independently maximizing and minimizing the current move. Including extreme rates or credits in arbitrary units requires numerical care.

**Simpler conservative comparison.** Keep \(L_0=\beta\sum_{jk} c_k a_k(B_t-W_{jk})\) and mandate \(x\ge\beta\sum_j\Delta R_j\) after a new arrival. This suffices since \(m\beta\sum_k c_k a_k=m\beta H\le1\). Give weight \(\beta c_k a_k\) to each specialist \((j,k)\) that buys at least \(\Delta W_{jk}/c_k\) at cost no greater than \(\Delta W_{jk}\). Convexity of the actual bill and the change in \(L_0\) fund the mandatory average. Unused weight buys nothing. The comparison spends up to the desired movement when possible while preserving \(L_0\) and the mandatory minimum. It does not recover cash for excess priority coverage.

## Prior work that materially narrows the claim

The price-only bound is classical. With one initial endowment, one rank and fixed return rates \(1/c_k\), the reciprocal sum is the multi-fare protection ratio of [Ball and Queyranne](https://doi.org/10.1287/opre.1080.0654), also presented explicitly in [single-leg revenue management](https://iora.nus.edu.sg/wp-content/uploads/2021/02/On-Policies-for-Single-leg-Revenue-Management-with-Limited-Demand-Information.pdf). The continuous-price analogue and consistency trade-offs are related to [online conversion](https://proceedings.neurips.cc/paper/2021/file/55a988dfb00a914717b3000a3374694c-Paper.pdf), [online knapsack](https://openreview.net/attachment?id=AhumZOmTDf&name=pdf) and [performance profiles](https://arxiv.org/abs/2408.04122). Replenishment is established in [incremental-capacity knapsack](https://portal.fis.tum.de/en/publications/the-online-knapsack-problem-with-incremental-capacity/), [online allocation with replenishable budgets](https://arxiv.org/abs/2401.04340) and [a black-box approach for exogenous replenishment](https://arxiv.org/abs/2507.14812). In particular LA-OACP already projects a learned action under a reserve relative to a robust policy. [Time fairness in online knapsack](https://arxiv.org/abs/2305.13293) poses another kind of simultaneous obligation.

The candidate theoretical contribution here is the **necessary and sufficient history-dependent reserve** against all the nested hindsight oracles with arbitrary new credits, and thus the *full* interval of permissible predictions, linked to quantile bounds for relative absolute loss. A paper should make the comparison with the closest online-allocation proofs prominent. The separate rank bound, projection idea, general resource problem and submodular greedy argument are not credible standalone novelty claims. The model can also be too restrictive. Empirical value must be assessed against ordinary clipping and the original static rule.
