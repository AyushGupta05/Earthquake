# Can one probability distribution implement all the robust point decisions?

[Why the points can be ordered](regret-order.md) · [Original question](protocol-234.md)

Yes for a finite ordered menu, with a caveat about ties. For an unbounded sequence of prices with a sharp class boundary the answer can be **no**. The proxy constructed below can be different from every mixture of the plausible laws. It encodes decisions and need not have calibrated probabilities.

[Karlin and Rubin](https://doi.org/10.1214/aoms/1177728259) already connect monotone procedures to Bayes rules under likelihood-ratio structure. In particular their paper gives Bayes representations for monotone strategies under additional assumptions on the losses and likelihoods. This note provides an explicit construction specialized to quantile decisions with weak inequalities. The main proposed result here is the [classification of regret aggregation](regret-converse.md).

## Finite input and a nonnegative linear system

Fix $0<\tau<1$. Let $x_1\le\cdots\le x_n$ be any chosen reports and $w_i(y)>0$ any schedules with nondecreasing successive ratios in y. Use distinct reports $y_1<\cdots<y_m$ as support points. The case of one distinct report is immediate. For each boundary i between consecutive distinct reports let k be the last schedule index with report $y_i$. Define
\[
 B_i(j)=\sqrt{w_k(y_j)w_{k+1}(y_j)} .
\]
Neighboring ratios $B_i/B_{i-1}$ are nondecreasing with j. Require masses $p_j\ge0$ of sum one such that
\[
 \sum_j B_i(j)(\mathbf1_{j\le i}-\tau)p_j=0,\qquad 1\le i<m.
 \tag{1}
\]
This makes the weighted cumulative probability at each boundary exactly $\tau$ at the corresponding intermediate schedule. At any given schedule, the cumulative probability below its report is at most $\tau$, and up to and including the report is at least $\tau$. This follows by comparing it with the preceding and following intermediate schedules. A nondecreasing density ratio moves every weighted cumulative probability weakly down, by cross multiplying sums over the two sides of the cut. Thus **each issued report is a weighted quantile of one fixed proxy law**.

To see existence and uniqueness for (1), multiply the rows $B_i$ by positive constants to obtain $C_i$ with $C_i(i)=C_{i-1}(i)$ for $2\le i<m$. Let $A_{ij}=C_i(j)(\mathbf1_{j\le i}-\tau)$ with rows 0 and m zero. Define
\[
 G_{ij}=A_{i-1,j}-A_{ij},\qquad 1\le i,j\le m.
\]
Each column sums to zero. Off the diagonal all entries are nonnegative by the ratio order and the choice of scales. In particular the first and last rows have positive entries everywhere off their own diagonals. For sufficiently small positive h, $I+hG$ is a column-stochastic matrix with exactly one closed communicating class. Every state can reach both endpoints. A finite Markov chain with this property has a unique stationary probability vector, possibly with zeros at transient states. Equivalently $Gp=0$, just (1). A direct solution of (1) with the last row set to ones avoids computing h. The fixed choice of intermediate rows and support makes this solution unique. Other proxies can implement the same choices.

With strict likelihood-ratio changes between schedules the finite proxy has positive endpoint masses, the inequalities at each original price are strict at all relevant internal cuts, and every issued weighted quantile is unique. With weak order, ties can be unavoidable. If all weights are identical and there are two different desired actions, one distribution can implement both only through a tie. The code checks the quantile inequalities, including such cases.

For continuous positive weights in the outcome on a common compact interval, the representation extends to an arbitrary ordered collection of schedules. Each desired report imposes closed conditions on probability measures under weak convergence, namely weak inequalities on weighted masses of the two **open** tails after normalization. Every finite subcollection has a solution by (1). Compactness gives a joint solution. This argument does not apply directly to a discontinuous weight at a cutoff.

## A sharp cutoff and all positive prices

Let low labels satisfy $y<T$ and all other labels be high. Use weight one on low and k on high, $0<k<\infty$. Let $x(k)$ be nondecreasing and let $b=\tau$, $a=1-\tau$ as before. The following formula is for a continuous range of **prices** and permits atoms in the label distribution. Suppose $k_*=\inf\{k:x(k)\ge T\}$ lies strictly between zero and infinity. Set
\[
 p=\frac{a}{a+b k_*},\qquad q=1-p.
\]
Draw U uniformly in $(0,1)$. Use a nondecreasing function Q of U as the label, specifying the relevant two intervals by
\[
 Q(u)=
 \begin{cases}
 x((u/b-q)/p) & bq<u<q,\\
 x(aq/(q+bp-u)) & q<u<q+bp .
 \end{cases}
\]
Take the lowest allowed label below these intervals, and the highest above. The single boundary points do not affect the probability law. All values with $u<q$ are strictly low except possibly at an immaterial singleton. All with $u>q$ are high. The high probability is p. Up to price $k_*$ the weighted quantile uses the unweighted rank $b(q+kp)$, and above it uses $q+bp-aq/k$. Substitution gives the required report. At any jump of Q or the price path use the quantile interval. At $k_*$ this interval contains the specified point by monotonicity, whichever class that point belongs to.

If all reports are high, putting masses b and a at the two extremes of the high interval suffices. If all are low and their supremum is strictly below T, use the lowest allowed label and that supremum in the same way. If all are low **and their supremum equals T**, no such probability model exists for all prices. In fact a strictly positive high mass would eventually force the quantile into the high class, while with zero high mass all weighted quantile sets are identical and bounded strictly below T. The latter follows because the CDF already exceeds b somewhere below T.

This exception occurs even for two point masses, one at zero and one at $T=1$. With absolute loss and raw minimax regret the unique action is $k/(1+k)$. All actions are strictly low, but they approach 1. Even for just two different finite prices a single mixture of the **two original atoms** cannot implement both internal reports, as the price producing equality of their weighted masses is unique. Finite price ranges with the usual two classes permit a proxy on additional physical labels. For example, extend a path on a closed finite price interval monotonically outside it, starting with a low report and eventually reaching a high one. Then apply the construction above.

The surrogate in [P216](universal-rank.md) solves a different question involving gains against a fixed reference under a shared rank model. Here only the minimizing actions are represented. Their achieved regret values, model probabilities, and any subsequent gain estimates have separate meanings.
