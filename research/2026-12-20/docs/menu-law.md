# Can all the reported decisions be medians of one law?

The [three-price test](posterior.md) gives a readily interpretable contradiction. Here is a complete test for any finite list of upper-step prices. A separate distribution may be used for each input. Nothing is fit across inputs. This is a deliberately generous test of the distributional explanation.

## Questions and error tolerance

For query j let \(s_j\) be a label cutoff and \(a_j\ge1\) the weight for labels at or above it. Other labels retain weight 1. Can one distribution Q yield a median in each interval \([l_j,u_j]\) under its corresponding price? Exact decisions have \(l_j=u_j\). An interval can instead admit some rounding error or every action between two extremal fits. The distribution can include any atoms or continuous parts. The test cares only about finitely many masses.

Write \(F(x^-)=Q(Y<x), F(x)=Q(Y\le x)\), \(p_j=F(s_j^-)\) and \(Z_j=a_j-(a_j-1)p_j\). There is just **one scalar unknown for each distinct cutoff**. With \(M_j\) denoting the measure obtained by multiplying Q by the query's price, maximize the common slack r in
\[
 M_j(Y<l_j)\le Z_j/2-r,\quad
 M_j(Y>u_j)\le Z_j/2-r.
\]
At \(r=0\) these are exactly the conditions for the weighted median set to intersect the closed interval. Any violation of one inequality puts all medians strictly to that side. When both hold, the mass through the upper endpoint has reached half and the mass strictly below the lower endpoint is at most half. This includes cases where any point in a gap is a median. Positive r requires strict mass separation on both sides. Since \(Z_j\) is an unnormalized weight, r is not a probability or an error in magnitude units.

## Eliminating the distribution

For a particular query define two affine functions of p
\[
 A(p)=\tfrac12[a-(a-1)p], \qquad B(p)=\tfrac12+\frac{a-1}{2a}p.
\]
Direct expansion gives the following bounds. The subscript j is suppressed.

| CDF variable | Below cutoff | Above cutoff | Case at equality |
|---|---|---|---|
| Upper bound on \(F(l^-)\) | \(A(p)-r\) | \(B(p)-r/a\) | use below |
| Lower bound on \(F(u)\) | \(A(p)+r\) | \(B(p)+r/a\) | use above |

Include equality to each unknown \(p_s\) at \(F(s^-)\) by placing identical lower and upper bounds there. Add an initial lower bound 0 and a final upper bound 1. Sort positions by coordinate, placing \(F(x^-)\) before \(F(x)\). **Every lower bound must be at most each upper bound at the same or a later position.** This is necessary by monotonicity. It is sufficient because the running maximum of the preceding lower bounds supplies a nondecreasing sequence of values meeting every upper bound. Realize the jump from \(F(x^-)\) to \(F(x)\) as an atom at x. Put any intervening increases between consecutive coordinates on interior points, and place remaining mass in the two unbounded cells. Missing left or right values can be filled by monotonicity. This constructs an actual probability distribution for every feasible solution.

Thus there are at most quadratically many linear inequalities, with just two cutoff variables per inequality in addition to r. For k distinct cutoffs the reduced problem has \(k+1\) unknowns regardless of the number of different supplied actions. The optimum depends only on the weak order of all interval endpoints and cutoffs for a given price menu. This permits reuse across millions of individual station reports. It is important to preserve exact equalities in that ordering.

An independent linear program keeps one nonnegative mass for each distinct atom and each open cell, with an equality setting the total to one. [Implementation](../experiments/menu_law.py) · [Tests](../tests/test_menu_law.py) · [Experiment](../experiments/law_audit.py) · [P86 protocol](protocol-86.md).

## Interpretation

A negative optimum rules out the menu even for an unrestricted distribution chosen specifically for that input, after seeing the fitted estimates. At exact zero it can be rationalized with median ties. A large number of zeros is possible. For example if every action lies strictly between the same two price cutoffs, two equally weighted atoms bracketing all actions within that cell make the entire gap a median set under every query. A zero with floating-point solvers is treated as ambiguous. A positive optimum at zero interval width yields unique medians for a discrete representing law. Intervals and the two extremal fits are relaxations. A successful representation at this level need not satisfy constraints linking different inputs.

This calculation addresses ordinary cost reweighting and median extraction. A downstream learner with access to the inputs or an explicit constrained optimization stage has more freedom. Empirical rejection cannot establish that a new point rule has lower error. A real comparison requires fitted baselines and fresh labels.
