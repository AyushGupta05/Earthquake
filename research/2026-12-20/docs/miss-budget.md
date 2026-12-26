# How much error can be traded for fewer missed high values?

[Definition and limits at zero allowance](continuum.md) · [Algorithm plan](protocol-102.md) · [Application](protocol-103.md) · [Code](../experiments/miss_budget.cpp) · [Exact checks](../experiments/miss_examples.py)

Exact protection at every threshold resulted in tiny movements. Relaxing that protection by a fixed amount of magnitude would depend on the chosen units. Here is a dimensionless relaxation. It compares a possible increase in absolute error with how much the original forecast has **underestimated** outcomes, in the very same units, with the same weights. A separate comparison on the original units protects mean absolute error in calibration.

## 1. A dimensionless tradeoff parameter

Use the [continuous setting](continuum.md) with internal, radially consistent, K-Lipschitz predictions \(r_i\le f_i\le u_i\). For each permitted price p, transformation g, exposure multiplier q and contaminated label law, let
\[
\begin{split}
 R_g(f)&=\sum_i w_iq_i E\!\left[p(Y_i)\left|g(f_i)-g(Y_i)\right|\right],\\
 U_g(r)&=\sum_i w_iq_i E\!\left[p(Y_i)\left(g(Y_i)-g(r_i)\right)_+\right].
\end{split}
\]
For \(\eta\ge0\) require
\[
                      R_g(f)-R_g(r)\ \le\ \eta\, U_g(r).               \tag{1}
\]
This formulation also covers zero underprediction. It implies the weaker relative requirement \(R_g(f)\le(1+\eta)R_g(r)\). For the unperturbed threshold loss with price one it permits an extra false positive for each recovered missed outcome, plus a fraction \(\eta\) of all the original misses. At zero allowance even that last term vanishes.

A positive allowance in (1) **does not guarantee untransformed MAE nonincrease**. Even on calibration data, this needs an additional test. We specify that test in Section 4.

**Threshold equivalence.** Use contamination probability at most \(\epsilon\) independently bounded for each conditional distribution. Write \(\alpha=1-2\epsilon>0\). For z define
\[
\begin{split}
 A(z,q;f)&=\sum_{i:\ r_i<z\le f_i} w_iq_i
                  [\mathbf1\{y_i<z\}-\alpha\,\mathbf1\{y_i\ge z\}],\\
 B(z,q)&=(1-\epsilon)\sum_{i:\ r_i<z\le y_i} w_i q_i .
\end{split}
\]
Then (1) for all permitted p, g, q and contaminations is equivalent to
\[
                    A(z,q;f)\le\eta B(z,q)\quad\text{for all }z,q.       \tag{2}
\]

**Proof.** At a threshold with a unit price, a crossing contributes +1 at a low label and \(-1-\eta\) at a high label to the difference between the two sides of (1). A noncrossing row with baseline below z contributes zero at a low label and \(-\eta\) at a high label. Other rows have zero contribution. The worst replacement in all cases can be chosen at or below the smallest baseline. Using the largest permitted replacement probability gives exactly \(A-\eta B\). This proves necessity. For any nondecreasing nonnegative price every positive term is multiplied by at most \(p(z)\) and every negative term by at least \(p(z)\). The same threshold decomposition and uniform approximation as for zero allowance prove sufficiency. ∎

**Important detail.** A row with \(u_i=r_i\), or one on which the correction stops before z, can still contribute to B. Removing such rows changes the answer. For two records with zero baselines, upper limits 1 and 0, labels 0 and .5, weights 1 and 4, no replacement and ordinary weights, the first row can increase to .5 at \(\eta=.25\). Below .25 it cannot move at all. This follows from the positive first charge and the second row's missed half-unit. Ignoring the second row would rule out all positive movement.

## 2. Greatest rule at a given allowance

Because B is independent of f, the [continuous sweep](continuum.md#4-a-sweep-across-a-continuum) still applies. At each new baseline start its credit if the label is higher. At that label end the credit even if the move has expired. Use the support of the **difference** between the charge and the scaled credit at the current exposure, rather than choosing separate adverse exposures for the two parts. Every violation still forces all remaining rules to exclude at least the least supported tied rows from further movement. A zero correction remains feasible. Thus the answer \(F_\eta\) is greatest on all pairs and increases pointwise with \(\eta\). The same dynamic hull bound applies, with an extra linear number of credit events.

The implementation keeps a heap of expiration times. On a violation it sorts the live records by the fraction they require, deletes the smallest possible leading groups in descending order and rebuilds the heap on surviving rows. With n rows and d distinct count classes the worst case takes \(O(n^2\log(n+1)+nd)\) time and \(O(n+d)\) memory. This implementation aims for transparent computation at the scale of a single calibration panel. Time quoted for the theoretical hull algorithm is not a measured bound on this code.

## 3. How many different rules can this path contain?

**Theorem.** For a fixed finite calibration problem of n rows, the entire path \(\eta\mapsto F_\eta\) has at most \(O(n^2)\) distinct rules, even counting differences at inputs outside the calibration set. A matching \(\Omega(n^2)\) are necessary in the worst case, even at K equal to one, with no replacement and a single recording per event. The changes can be confined to an arbitrarily small positive range of allowances.

**Upper bound.** At each z, consider every row with \(r_i<z\le u_i\), \(d_i=u_i-r_i>0\). Sort the affine functions \(a_i(z)=(z-r_i)/d_i\) on these rows. Under a common crossing fraction the crossed rows are a prefix of this list, with ties taken together. A prefix has a minimum required allowance
\[
       \max\{0,\sup_q A/B\},
\]
with a strictly positive numerator over zero requiring infinity, and nonpositive numerators over zero imposing no lower bound. The value depends only on the prefix set, the charge signs, the set of incumbent misses, and fixed weights. For fixed z and these sets it is one number even for uncountably many exposures.

The static endpoints \(r_i,u_i,y_i\) divide the line into \(O(n)\) regions. Start each with at most \(n+1\) prefix values. Static boundary points can be counted separately at the same order of cost. Inside a region two lines cross at most once, and each pair can have such a crossing in at most one region over the whole line. Exchanging two adjacent positions creates at most one new prefix set. For simultaneous ties, use any sequence of adjacent exchanges implementing the order reversal. This only overcounts. At the exact tie the permitted whole-group prefixes already occur in neighbouring orders. Identical lines may be kept in fixed order. Therefore at most \(O(n^2)\) distinct required amounts suffice for **every possible threshold and profile**.

Any proposed rule is feasible if its realized prefix requirements all hold. The set of feasible rules is constant from any one finite critical amount, including that amount, until the next. The greatest rule is unique, so it too is constant there. In particular, arbitrary continuous extrapolation to unseen pairs cannot cause further path changes. This proof uses the standard kinetic sorting observation about line order, as in [Abam and de Berg](https://research.tue.nl/en/publications/kinetic-sorting-and-kinetic-convex-hulls/).

**Lower bound with rational weights.** Set \(n=2m+1,\ m\ge2\). Use D and K equal to one, \(\epsilon=0\), and equal exposure multipliers. All baselines are zero. For \(1\le i\le m\), take weight one, label zero and upper endpoint \(d_i=1/2+i/(4m)\). The remaining \(m+1\) rows have upper endpoint zero and labels
\[
                     z_j=1/4+j/(100m^2),\qquad 0\le j\le m.
\]
Give the first such row weight m, the last \(1+1/(2m)\) and every other one weight one. For \(\eta\ge1/2\) the initial allowance supports every moving row. Immediately after \(z_j\) for \(j<m\), the miss contribution is \(B_j=m-j+1/(2m)\). All moving rows are harmful. The greatest rule keeps precisely
\[
                       \min(m,\lfloor\eta B_j\rfloor)
\]
moving rows past this point, those of greatest width. Indeed the count can only decrease as j increases. When forced to drop the first i widths the fraction becomes \(z_j/d_i\). No surviving row expires on its own before the last label, since \(d_{i+1}/d_i>z_m/z_0\).

Restrict to \(0\le j\le\lfloor m/2\rfloor\) and \(\lceil3m/4\rceil\le k\le m\). Each \(\eta=k/B_j\) is a change, since the count through this interval increases by one. These values are all distinct. Equality with \(k'/B_{j'}\) implies that \(2m\) divides \(k'-k\), forcing \(k'=k\) and then \(j'=j\). There are \(\Theta(m^2)\) such values. Multiplying all weights on the nonmoving records by a positive factor divides every required allowance by that factor. This places the example within any prescribed interval \((0,\delta)\). ∎

The [reproducible construction](../results/miss_examples.csv) checks both sides of 2,145 distinct jumps on a 257-row problem. The count is a lower bound. No claim is made that enumerating this many answers is necessary to fit one rule.

## 4. Recovering the original MAE objective

For the actual study we have a finite menu of allowable amounts. Evaluate each greatest profile on the panel and retain it if
\[
 \sup_q\sum_i w_iq_i\{(1-\epsilon)(|F_\eta(r_i,u_i)-y_i|-|r_i-y_i|)
                      +\epsilon(F_\eta(r_i,u_i)-r_i)\}\le0 .
\]
This is the same contamination model, applied to the untransformed absolute error. The profile at zero always qualifies in exact arithmetic. Select the largest qualifying amount. All profiles are ordered, so this choice is at least as large on every possible pair as every other retained profile. With the cap at the high threshold it is simultaneously optimal for any high-label saving within this menu. The scalar cost check may change nonmonotonically along an ordered path. We check every choice.

This is a search over the *greatest profiles* at each allowed amount. It is not optimization over all rule shapes satisfying two separate constraints. The distinction matters when two different threshold regions compete to use a common aggregate margin. All statements on the calibration law remain separate from generalization, new stations and sample reuse.

[Selection and independent charge calculation](../experiments/miss_policy.py) · [Application](../experiments/miss_audit.py) · [Exposure checks](../tests/test_miss_policy.py) · [Exact small-instance tests](../tests/test_miss_budget.py)
