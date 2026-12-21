# Keeping a known share of the gain on any future set of large events

Suppose one estimate is 4.2 and a second is 4.8. All magnitudes of 5 or more would benefit from the whole .6 increase. Smaller earthquakes might be overestimated. If we retain .4, then on **every** magnitude of at least 5 we keep two thirds of the available gain. Can we learn a rule that keeps a known fraction in every such case, while retaining a similar fraction of the best ordinary accuracy available on the calibration data?

This note describes a candidate method. Its strongest result is a characterization of when increasing the required fraction can cause an optimal **individual** adjustment to decrease. That can happen even with one uncertain input and one precise observation. Nevertheless the entire selected path of forecasts has a sharp sensitivity bound.

[Protocol](protocol-121.md) · [Fitter](../experiments/retained.py) · [Proof checks](../experiments/retained_checks.py) · [Earthquake decision](../experiments/retained_policy.py) · [Evaluation](protocol-122.md)

## 1. Separate the promises at prediction time from the fitted objective

Take a reference $r$ and an allowable endpoint $u$, with $d=u-r\in[0,D]$. A case can move only if $r<T$ and $u\le T$. For example we can stop short of any protected boundary above $r$, so no crossing occurs. Put

$$
Q(r,u)=r+f(d),\qquad f(0)=0,\qquad 0\le f(b)-f(a)\le b-a\quad(0\le a\le b\le D).
$$

This is the familiar translation-equivariant monotone pooling class on ordered pairs. Translation gives the formula, monotonicity in $u$ gives the lower slope bound, and monotonicity in $r$ gives the upper one. In particular $0\le f(d)\le d$. The map is nonexpansive in its two endpoints in the maximum norm. Forming the endpoints can involve thresholds. Stability of the map does not cover switching the reference across a protected boundary.

For every $y\ge T$ the improvement $|r-y|-|Q-y|$ equals $f(d)$ exactly. Over all laws of future high-label opportunities with positive mean $d$, the worst ratio of mean saving to mean available saving is

$$
a(f)=\inf_{0<d\le D} f(d)/d.
$$

The lower bound follows by integration. Point masses approach the infimum. This conclusion uses no estimate of how often a large event occurs. It is about **relative gain where there is an opportunity**. If $u=r$ for every high label, the method cannot guarantee strict improvement.

On calibration record $i$ observe weight $w_i$ with $\sum w_i=1$, residual $t_i=y_i-r_i$, and possible opportunities $[l_i,h_i]\subset[0,D]$. Define worst-case excess ordinary MAE

$$
J(f)=\sum_i w_i\left[\max\{t_i-f(l_i),\ f(h_i)-t_i\}-|t_i|\right].
$$

The endpoint reduction follows from monotonicity. It is exact when the opportunities can vary separately. Put $J_*(a)=\min_{a(f)\ge a} J(f)$ and $A=-J_*(0)\ge0$. When $A>0$, maximize

$$
\min\{a(f),-J(f)/A\}.
$$

This balances the worst retained high-label fraction and the fraction of the best ordinary gain. At $A=0$ we define the rule to retain the reference. The objective uses a [maximin relative improvement principle](https://arxiv.org/abs/2602.04155). The distinctive step is the reduction of infinitely many hypothetical high-label populations to a pointwise floor, with a second robust risk on observed intervals. No population guarantee for general ordinary MAE follows from this training objective.

### A sharp feasible-fraction calculation

Order the distinct endpoints together with 0 and $D$. Linear interpolation suffices because all conditions hold between knots if they hold at both ends and the objective sees only the knots. $J_*$ is continuous, convex and nondecreasing as a function of $a$, by the finite LP, mixing and nesting. The optimum common fraction is the unique root of $J_*(a)+aA=0$ in $[0,1]$. Indeed at zero the sum is negative and at one it is nonnegative. The positive term makes the sum strictly increasing.

There is also a **dual test** for how much any rule can retain. Set $B=\sum w_i |t_i|$ and $D_{ij}=(l_i-h_j)_+$. Let $e_i$ denote a bound on the worst error on the interval. By [the error-set construction](robust-pairs.md) we need

$$
e_i\ge 0,\quad e_i\ge t_i-l_i,\quad e_i\ge a h_i-t_i,\quad
e_i+e_j\ge t_i-t_j-D_{ij}.
$$

To see sufficiency, add the knot constraints as zero-weight singletons with output bands $[ax,x]$. The most restrictive upper bound transmitted to row $i$ is $l_i$ and the most restrictive lower bound is $a h_i$. The bands are feasible, so the extension exists. Interpolate on the knots to enforce the constraint everywhere.

Consider nonnegative directed pair masses $p_{ij}$ and two kinds of singleton mass $b_i,c_i$. The total of both kinds and all incident directed mass at $i$ is at most $w_i$. Pairing duality shows the optimal retained fraction is the lesser of one and the infimum, over these masses, of

$$
\frac{B-\sum_{ij}p_{ij}(t_i-t_j-D_{ij})-\sum_i b_i(t_i-l_i)+\sum_i c_i t_i}
{A+\sum_i c_i h_i}.
$$

For $A>0$ every denominator is positive. The formula comes from asking that **each** dual weighted error bound lie below $B-aA$. A single small ratio witnesses why a requested guarantee is impossible. The formula uses fractional masses. The [integral shortcut](robust-pairs.md#3-the-exact-price-of-restricting-pairs-to-integral-assignments) can fail when the endpoints are uncertain.

## 2. The optimal path can reverse, but only at bounded speed

Fix a knot set $0=x_0<\dots<x_m=D$ containing the interval endpoints. Among the minimizers at each floor $a$, select the lexicographically smallest vector of fitted values in increasing knot order. Use linear interpolation elsewhere. The results about this particular selection describe the possible response of optimal solutions. The faster balanced solver below need not select this tie break.

**Proposed path theorem.** At every knot, the selected value is continuous and piecewise affine in $a$. On any open affine piece its slope belongs to

$$
\{0\}\cup\{\pm x_j:1\le j\le m\}.
$$

Consequently the whole function changes by at most $D|a-a'|$ in supremum norm. The constant is sharp. Requiring all $t_i=0$ with observations at every knot gives $f(x)=ax$. If point observations at arbitrary knots are allowed, the following statements are equivalent for a set of permitted intervals.

1. For every weighted sample, the selected optimal correction is nondecreasing in the required fraction at every input.
2. Each permitted interval is either a singleton or starts at zero.

**Proof of the sensitivity claim.** All fits and loss epigraphs can be restricted to fixed compact boxes, since fitted values lie in $[0,D]$ and each epigraph need only attain its loss. The constraints are linear with affine dependence on $a$ in the right hand sides. First minimize the cost, then set it equal to its minimum and minimize the first coordinate. Repeat with each new optimum imposed as an equality. For a fixed constraint matrix, the optimum value of a feasible bounded LP is a continuous piecewise affine function of the right hand side on its feasible domain. For instance its epigraph is the projection of a polyhedron, so the value is a maximum of finitely many affine forms on that domain. Inductively, every lexicographically selected coordinate is continuous piecewise affine in $a$.

Subdivide the feasible set into cells where every maximum in the loss has chosen one of its arguments. The selected fit is a vertex of any such cell containing it. Otherwise a nontrivial line segment through it in that cell would have constant cost by optimality and linearity. The lexicographic tie break excludes such a segment. Every active equality between two fitted values at a cell vertex has one of two forms

$$
f_j-f_i=c\qquad\text{or}\qquad f_j+f_i=2t.
$$

The first comes from a tight slope constraint and the second from a tie in a robust loss. Unary constraints pin a coordinate to a constant or to $ax_j$. There are only finitely many vertex bases. On an open piece with a fixed basis, differentiate along these equalities. Edge derivatives agree or differ by a sign. A connected component with a pin has absolute derivative zero or $x_j$ for some pin. One without a pin must have a cycle reversing the sign, forcing zero derivative. Otherwise translating its coordinates by the consistent signed direction would contradict the full rank of the active system. This proves the slope set and hence the supremum bound, including between knots. The argument also bounds the movement of each selected prediction without assuming uniqueness of the primary minimizer. ∎

**Proof of nesting and its failure.** For permitted intervals as in statement 2, the cost is separable in the fitted values since $f(0)=0$. At fractions $a<b$, the pointwise minimum of the two fits is feasible at $a$ and their maximum is feasible at $b$. Their total cost stays unchanged, so each is optimal. A strict decline in any coordinate would make the minimum lexicographically earlier than the selected solution at $a$.

Now permit any $0<p<q$. Choose $0<t<p$ and take two observations. One has interval $[p,q]$, residual $t$ and weight 2. The other has precise opportunity $p$, residual zero and weight 1. Normalize weights if desired. Up to constants and scale, the loss is

$$
2\max\{t-f(p),f(q)-t\}+f(p).
$$

At $a=t/q$ the unique optimal values on the two endpoints are $(t,t)$. At $b=(t+h)/q$ they are $(t-h,t+h)$ for $0<h<\min\{(q-p)/2,t(q-p)/(p+q)\}$. Indeed for fixed $f(q)\ge t$ the unrestricted optimal $f(p)$ is $2t-f(q)$, giving minimum loss $f(q)$. Hence choose the smallest permitted $f(q)$. The bound on $h$ makes the corresponding $f(p)$ feasible, including both slope constraints and the floor at $p$. This argument forces the decline for *every* optimal selection. The local slope at $p$ is $-q$, which can reach $-D$. ∎

## 3. Computation without the full graph

Round each opportunity interval **outwards** to knots $x_i,x_j$. For each group with the same pair of endpoints let $s=f_i+f_j$. Each row's excess cost is exactly

$$
-f_i+(s-2\max(t,0))_+.
$$

This identity uses $f_i,f_j\ge0$. The weighted group cost thus needs only a linear term and the epigraph of a single convex function of $s$. A supporting line at any $s$ is computed by summing the active weights and intercepts. The solver adds such lines and solves a small LP in the knot values, one epigraph per nonempty group and the proposed fraction. No pairwise graph is built. Retaining only some supports relaxes the problem.

For any linear master with cost $c^\top z$, constraints $Mz\le b$ and box $L\le z\le U$, every nonnegative vector $p$ supplies the lower bound

$$
-p^\top b+\sum_j\min\{L_j(c+M^\top p)_j,\ U_j(c+M^\top p)_j\}.
$$

We use normalized group losses and nonnegative multipliers obtained from the relaxation. A slope-feasible projected curve gives an upper bound by direct evaluation of all original rows, including after an early stop. In stage one these give $A_{\rm lo}\le A\le A_{\rm hi}$. In stage two, minimizing *negative* fraction with the smaller target $A_{\rm lo}$ gives an optimistic bound. A feasible curve supplies the conservative value $\min(a(f),-J(f)/A_{\rm hi})$. If $A_{\rm lo}\le10^{-10}$ we use the unchanged prediction and record a degenerate fit with the entire fraction interval. This is a numerical fallback. The computed brackets use floating-point arithmetic.

For an interval rounded by at most $\epsilon_i$ on either side, the excess cost at any admissible curve increases by between zero and $\epsilon_i$ by the unit Lipschitz bound. Let $R=\sum_i w_i\epsilon_i$. Then for every $a$ the minimum rounded cost lies between $J_*(a)$ and $J_*(a)+R$. The original optimum can be sampled at the new knots and interpolated with the same constraints. Conversely any rounded solution is admissible for the original intervals. In particular $A_{\rm grid}\le A\le A_{\rm grid}+R$. A grid solution at fraction $a$ with gain at least $a A_{\rm grid}$ therefore guarantees at least $aA-R$ ordinary gain on the original calibration intervals.

## 4. Evidence and prior work

The [240 small problems](../results/retained_checks/bounds.csv) include 37 zero-gain fits. The independent one-epigraph-per-record LP and the P119 pairing construction agreed with the optimized risk to within $10^{-14}$. Each single-round bracket also contained the independently computed optimum. The [720 local path checks](../results/retained_checks/paths.csv) found 15 decreasing coordinates for general intervals and zero in the anchored class. The largest distance from a permitted signed slope was below $5\times10^{-8}$. [Five explicit reversals](../results/retained_checks/reversal.csv) include narrow and wide intervals. These checks address the mathematics. They supply no earthquake performance evidence.

[Shift-stable aggregation](https://www.mdpi.com/2227-7390/9/10/1077) covers the binary shape class. [Maximin relative improvement](https://arxiv.org/abs/2602.04155) already formulates relative improvement from a baseline as a bargaining objective. [Separable convex chain optimization](https://epubs.siam.org/doi/10.1137/S1052623497314970) and [Lipschitz isotonic regression](https://pmc.ncbi.nlm.nih.gov/articles/PMC5815842/) are relevant to precise observations. Existing [adversarial conflict and matching results](robust-pairs.md#5-what-is-already-known) motivate the dual bound. The proposed technical contribution is the interaction of a universal retained fraction with interval uncertainty, especially the sharp nesting boundary and signed sensitivity of the selected path. A publication claim requires further priority review and a case where the shape is worth learning.

~~~sh
python -m experiments.retained_checks
python -m unittest discover -s tests -p 'test_retained*.py'
~~~
