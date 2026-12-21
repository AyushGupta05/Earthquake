# One cutoff needs one distribution. K can need K.

The [representation theorem](posterior.md) is about one fixed predictive law across every upper-tail price. Here we ask how many laws suffice. This distinction matters to the proposed earthquake paper. The main large-earthquake MAE goal has only one fixed cutoff in each catalogue. The representation obstruction by itself cannot justify an extra fitted model for that goal.

## Decision interface

A service is told a cutoff \(s\) and selects a predictive distribution Q at a given input. A user then specifies a price multiplier \(\lambda\ge1\). The service can change that multiplier without changing Q. It multiplies mass for labels at or above s by \(\lambda\) and reports any median. Allow the service to choose different distributions for different cutoffs, and even to assign cutoffs differently at each input. Count the distributions needed at one input. This is a restriction on *how a price is processed*. An unrestricted procedure could solve the constrained decision problem anew each time.

**Result for finite menus.** When optimal point predictions can be selected in nondecreasing order of price within each cutoff, K distributions suffice for K cutoffs. This holds, for example, for the optimal selections of the [sublattice classes](class-order.md) under the stated assumptions. In the worst case K are necessary. This lower bound holds at one input in a two-input convex class containing every constant. It allows all median ties and **any** prescribed upper bound \(L>1\) on prices. For a suitable construction on [0,1], K remain necessary even with a uniform absolute action tolerance strictly below \(1/(2K)\). This is an approximation claim for decisions. The proof does not assert a comparably large regret when prices are close together.

## Constructing the law at a single cutoff

At a fixed input take ordered actions \(x_j\) at strictly increasing prices \(\lambda_j\ge1\). Choose a positive c strictly between the last price with \(x_j<s\) and first with \(x_j\ge s\), using a value before or after all prices if the corresponding side is empty. Allocate upper-tail mass \(p=1/(1+c)\). Split the unit quantile interval at \(1-p\). Place each action at level
\[
 u_j =
 \begin{cases}
 [1+(\lambda_j-1)p]/2 & x_j<s,\\
 1-[1+(\lambda_j-1)p]/(2\lambda_j) & x_j\ge s .
 \end{cases}
\]
The first expression is below the split and the second above it, and the levels strictly increase. On each side, partition its interval at midpoints between consecutive levels. Give each action the length of its cell as mass, merging identical actions. On an unused side put its whole mass at a supported point on that side. This gives the required p. Each level lies strictly inside the probability jump at its chosen value. After weighting, that value is the unique median. The cutoffs are interior or at the upper endpoint, so both sides of the split have available labels. An always unweighted query can be included at price one.

This argument uses a finite menu. In particular it does not require the price responses between queries to follow any chosen interpolation. It concerns representability at each input, without distributional calibration, parsimony or continuity across inputs.

## A two-input construction attaining the bound

Use [0,1] as the range. Set \(s_j=j/K\) and \(m_j=(j-1/2)/K\) for j from 1 to K. We will obtain responses
\[
 x_1(a)=0,\quad x_1(b_j)=x_1(c_j)=m_j
\]
at every threshold. For \(a=(1+L)/2,\ R=(a+1)/(a-1)\), define
\[
 \delta_j=(L-a)/(4R)^{K+1-j},\quad
 b_j=a+\delta_j,\qquad c_j=a+2R\delta_j .
\]
The prices are strictly ordered from a through \(b_1,c_1,\ldots,b_K,c_K\) to L. In particular
\[
 (a-1)(c_j+1)>(a+1)(b_j-1).
\]
Using small spacings in this construction is intentional. A uniform cap on the prices is different from a minimum separation between queries.

Give input 1 true label zero and input 2 true label one, with equal probabilities. At every cutoff in the list the priced objective is equivalent to maximizing \(\lambda x_2-x_1\). Choose an increasing concave piecewise linear H with knots \(0,m_1,\ldots,m_K,1\), anchored by \(H(1)=1\). On the segment ending at \(m_j\), give H slope \(1/d_j\), where \(d_j\) lies strictly between \(c_{j-1}\) and \(b_j\) and \(c_0=a\). On the last segment choose \(d_{K+1}\) strictly between \(c_K\) and L. The slopes are positive, decreasing and less than one, so \(H(x)\ge x\) throughout. Use the class
\[
 C=\{(x_1,x_2)\in [0,1]^2:x_2\le H(x_1)\}.
\]
This set is compact, convex and closed under coordinatewise minimum and maximum. It contains every constant. At an optimum \(x_2=H(x_1)\), so the objective slope on segment j is \(\lambda/d_j-1\). Its changes of sign give exactly the unique responses claimed above, including the initial zero at price one.

Now suppose one distribution served two thresholds \(s_i<s_j\) at input 1. Apply the [three-price obstruction](posterior.md#a-test-with-no-fitted-distribution) to \((s_i,a),(s_j,b_j),(s_j,c_j)\). The first answer is zero, the second and third are \(m_j\). The required correction in maximum norm is at least
\[
 \min(s_i,\ m_j-s_i,\ s_j-m_j)\ge 1/(2K).
\]
Thus no two thresholds can share a law. Every threshold may offer the same finite list of price choices in this example. The numerical checks in [exact rational arithmetic](../experiments/law_construct.py) cover caps 1.01, 2 and 20 and sizes through 25. The [tests](../tests/test_law_groups.py) also check the LP result on small examples.

## Computing the minimum on real menus

For any subset of cutoffs, include all of their prices and the common unweighted forecast. Use the [CDF test](menu-law.md) to check if one law serves all those queries at one input. Feasibility is hereditary when a cutoff is removed. To find the minimum, fix a remaining cutoff and enumerate feasible blocks that contain it. For each block pay one law plus the minimum for the complement. Cache by subset, and stop at two if the entire subproblem already failed the test for one. An infeasible singleton is marked separately. This method is exponential in the number of cutoffs. The price menus here have at most 13. We reuse solutions across identical orders of the act intervals and cutoffs. Numerical acceptance uses the same tolerance as P86 and allows ties.

[Experiment specification](protocol-87.md) · [Partition search](../experiments/law_groups.py) · [Held decisions](../experiments/law_count.py)
## Extension to the whole price interval

The upper bound actually holds for a continuum of prices in [1,L]. Take a nondecreasing action curve \(x(\lambda)\) at one input and threshold s. Let c be the supremum of prices with action below s when both sides occur. Use c above L if the whole curve is below s and a positive c below 1 if it is always at or above s. Choose \(p=1/(1+c)\) as before. The displayed levels u increase strictly with price. Both formulas give \(1-p\) at the crossing price.

Treat these as assignments \(G(u(\lambda))=x(\lambda)\) to a monotone quantile map. At other arguments below \(1-p\), use the supremum of preceding assigned values, defaulting to the bottom endpoint. This stays below s. Any later assigned lower value bounds that supremum, and lower levels approach the crossing or include it as their only member if both sides occur. An entirely lower path has a final value. Above \(1-p\) use the same supremum with a floor at the least label at or above s in the compact label set D. At \(1-p\) use the assigned value when present and any compatible choice otherwise. The pushforward of a uniform draw by G has upper mass p, and the CDF brackets the required quantile level at every selected action. This allows the ties needed for jumps.

This gives a second exact characterization under the assumptions of the [partition theorem](posterior.md). Suppose the representing law at each input may now depend on the cutoff, before the user chooses the price. Such a representation exists at **every** cutoff for **every** finitely supported joint law if and only if the compact class containing all constants is closed under coordinatewise minimum and maximum.

Necessity follows from step 1 of the partition proof. There we use only the base price and one positive price increase at a common threshold. For sufficiency, let P and R be the risks at prices \(\lambda<\lambda'\) for the same s and write \(k=\lambda'/\lambda\). Take corresponding minimizers a,b. Split the motion from b to a on each inverted coordinate \(b_i<a_i\) at the least element of D at or above s, clipped into the interval. Denote the total lower and upper portions of the risk changes by \(P_-,P_+\) and \(R_-,R_+\). Lattice closure with constants permits the split as well as exchanging the entire inverted coordinates. Optimality gives \(P_+\le0,\ P_-+P_+\le0,\ R_-+R_+\ge0\). Moving up the lower portions helps all priced labels, so \(R_-\le P_-\). Moving up the upper portions hurts all unpriced labels, so \(R_+\le kP_+\). Thus
\[
 0\le R_-+R_+\le P_-+kP_+\le P_-+P_+\le0.
\]
The exchanged vectors remain optimal. Least optimal vectors exist by compactness and additivity on the lattice and are therefore ordered. Apply the quantile construction at each input. The sharp distinction is between closure under minima and maxima when the cutoff is known, and equality within fixed groups when a single common distribution must work across all cutoffs.
