# How many stable rules does a constrained forecast need?

[Protocol](protocol-89.md) · [Decoder and compression](../experiments/cut_mixture.py) · [Linear optimization](../experiments/cut_oracle.py) · [Calibration](../experiments/cut_game.py) · [Independent checks](../tests/test_cut_game.py)

A fitted correction needs to work on both rare and common cases. Different candidate rules can achieve this in different parts of the sample. Here is a way to combine rules under simultaneous error criteria. It gives a computable interval for the best calibration objective even if we stop early. It also gives an approximation rate for serving the result with only M rules. These are proposed results. Previous work addresses many of the individual tools, and mathematical review and a priority check are still needed.

## The point forecast

At each input take two forecasts a and b. Write \(l=\min(a,b), h=\max(a,b), d=h-l\). Start with the [shared-potential class](interval-rule.md) and a finite grid of fractions \(0=t_0<t_1<\cdots<t_J=1\). A rule in one orientation uses cuts \(c_1\ge\cdots\ge c_J\) and outputs
\[
 F_c(a,b)=\max\{l,\max_j\min(l+t_j d,c_j)\}.
\]
The other orientation has its own cuts. Let \(f=\sum_r \pi_r F_{c_r}\) for global nonnegative weights summing to one. Always issue f itself. The risk is evaluated on this **mean prediction**. Randomly drawing a component can have larger risk, strictly so even with just two components. Internality, monotonicity and nonexpansion are preserved. Radial consistency can be lost and the increase in expressive power is the point of the mixture.

## A calibration problem with several error constraints

Let \(w_{gi}\) be nonnegative observation weights for each group g, positive somewhere. The main groups are all records and high labels. For each group with \(D_g=\sum_i w_{gi}d_i>0\), define
\[
 L_g(f)=\frac{\sum_i w_{gi}\left(|f_i-y_i|-|a_i-y_i|+\beta|f_i-a_i|\right)}{D_g}.
\]
A group with zero motion cannot change its error. Omit it. If every group is inactive retain a. Use \(0\le\beta\le1\) and solve
\[
 V=\min_{f\in\operatorname{conv}\{F_c\}}\max_g L_g(f).
\]
Choosing a itself gives zero, so \(V\le0\). A negative value gives a strict reduction in **each** active group's empirical absolute error, with extra room for the movement cost. This is conditional on the bank and the supplied calibration labels. Solving this problem does not certify performance on new earthquakes.

A useful distinction from a mixture of separately optimal decisions is that the convex combination enters the absolute value. Even a continuous range of weighted objectives on the original class can miss an optimum of the convexified class.

### Solving the problem

The optimization is finite on a fixed sample, though a direct enumeration can be enormous. For a linear score on the predictions, a minimizing cut vector can always be chosen from interval endpoints at every grid fraction. The finite knot cells partition the monotone cut cone into polytopes. On each cell a forecast is affine in the cuts and all vertices occur at knots, including tied blocks. This also puts **every** feasible prediction vector in the convex hull of the finite knot predictions.

For a proposed linear objective with coefficients v, put \(z_{ij}=l_i+t_j d_i\). The change above the all-low prediction is a sum of functions of single cuts,
\[
 H_j(c)=\sum_i v_i\left(\operatorname{clip}(c,z_{i,j-1},z_{ij})-z_{i,j-1}\right).
\]
Indeed, the clipped steps reach the selected value in order. Compute the scores by accumulating slopes and integrating between consecutive knots. Dynamic programming with a suffix minimum over the preceding cut solves the linear problem. After sorting common knots once, the straightforward implementation costs \(O(nJ^2)\) per call and returns a rule for both orientations.

The loss is the maximum of finitely many affine functions in the predictions. The following game generates only the linear checks and candidate rules that it needs.

1. Keep a list of rules including a and b. Start with a supporting plane of the worst loss at a. Minimize the maximum retained plane over mixtures of the retained rules by a small linear program. Keep both the primal mixture and the dual weights on the planes.
2. Evaluate the actual group losses at the primal mixture. This gives an upper bound on V. A tangent of a maximizing group there is a new lower supporting plane. Use zero in the interval of subgradients at a label tie. The movement term from a is linear in the interval.
3. Average the retained planes using the dual weights. Minimize this affine function **over the entire grid class** by the linear oracle and include its intercept. The result is a lower bound on V since each plane is no greater than the objective and a linear functional has the same infimum over a set and its convex hull. This also generates a candidate rule.
4. Retain the best upper and lower bounds. Add a violated check or an improving rule, or both. Return the best feasible mixture so far, starting with the prior a. In exact arithmetic a positive gap between the current primal upper and dual lower bounds implies at least one new plane or column, hence finite termination with a fixed tie convention. Neither the restricted master value alone nor the cost on a held-out sample is an optimality certificate.

The code uses floating-point tolerances, so these are numerical bounds. The [tests](../tests/test_cut_game.py) enumerate knot vertices independently, then solve a direct LP with an epigraph for every row's absolute error. They compare exact optima and the reported bounds after just one and two iterations. The simple blend and per-orientation controls solve their own restricted problems with the same loss.

## An approximation theorem for deployment

For a mixture f and a requested integer M, form the weighted quantile at each midpoint rank \((2k-1)/(2M)\) of the cuts at **every** grid position and orientation. Together these cuts give a new rule \(G_k\). Every \(G_k\) is feasible since all original cuts are ordered and a common quantile preserves order. Moreover \(G_1\le\cdots\le G_M\) at every possible input.

**Claim.** At every pair a,b simultaneously, including unseen pairs, the equally weighted prediction satisfies
\[
 \left|\frac1M\sum_{k=1}^M G_k(a,b)-f(a,b)\right|\le\frac{|a-b|}{2M}.
\]
Consequently replacing the mixture by this list can increase its normalized group objectives by at most \((1+\beta)/(2M)\). When the fitted objective is more negative than this amount, even the compressed rule preserves the empirical improvements. An exact fit near zero has no such guarantee.

**Proof.** For any output level x strictly above l and no greater than h, let j be the first index with \(l+t_jd\ge x\). Because cuts decrease, \(F_c(a,b)\ge x\) if and only if \(c_j\ge x\). Taking a common quantile of the cuts therefore takes the same quantile of the outputs, with matching tie conventions. The weighted mean of the outputs is the integral of their nondecreasing quantile function. Replacing that integral by its M midpoint values incurs at most half a cell width times the total variation, at most \(d/(2M)\). Absolute loss and the movement cost are Lipschitz. This proves both assertions. The implementation uses integer cumulative masses for exact comparisons with midpoint ranks of the stored binary floating-point weights.

The same overall rate holds for finite mixtures from any class closed under minimum and maximum. A weighted order statistic of finitely many functions can be written as a maximum over qualifying subsets of their pointwise minimum. The grid structure above makes this efficient without enumerating subsets. For continuous potential functions one can also use the lattice statement directly.

## Why the order cannot generally improve

Allow a competing approximation to use **arbitrary** nonnegative mixture weights and arbitrary rules of the continuous class, including arbitrarily many internal cuts. Even so the order \(1/M\) for the error relative to local width cannot improve uniformly. Here is a single target with a matching lower rate. A second assertion distinguishes this relative loss from absolute approximation.

Use one orientation on [0,1], \(a=l,\ b=l+d\). Let U be uniform on [1/4,3/4]. Define \(f_*(l,l+d)=E[\operatorname{clip}(U,l,l+d)]\). This is in the uniform closure of the convex hull. Let g be any mixture of at most M continuous-class rules. Then
\[
 \sup_{0\le l<l+d\le1}\frac{|f_*(l,l+d)-g(l,l+d)|}{d}\ \ge\ \frac1{108M}.
\]
The constants are conservative. For this same target the unnormalized uniform error is between \(1/(32768M^2)\) and \(1/(16M^2)\) at its best.

### A representation of the disagreement

Write a random component index I with the mixture weights. Independently draw uniform \(T,T'\) on [0,1]. In the continuous cutoff representation set \(C=c_I(T)\in[0,1]\). From the initial segment formula for the output fraction,
\[
 (g(l,l+d)-l)/d=\Pr(C-dT\ge l).
\]
The target uses U independent of T. For any positive width d, \(C-dT\) has no atoms because each component's cutoff is nonincreasing. Write \(K(X,Y)\) for the Kolmogorov distance between their laws. At widths at most 1/4, the support of \(U-dT\) is inside \([0,1-d]\). A bound on the probability difference on this interval therefore holds on the entire line by monotonicity.

Two facts suffice. First, taking widths down to zero in a uniform relative error bound \(\epsilon\) yields \(K(C,U)\le\epsilon\). For \(l<1\) use the limit of the strict event \(C>l\), since T is positive almost surely. Second, at \(d=1/4\) and \(m=(1-d)/2\),
\[
 E[(C-dT-m)^2]-E[(C-dT'-m)^2]
 =\frac d2\sum_i\pi_i E|c_i(T)-c_i(T')|.
\]
Indeed the left side is \(-2d\operatorname{Cov}(C,T)\). For any nonincreasing c, integrating the difference over \(T<T'\) gives \(E|c(T)-c(T')|=-4\operatorname{Cov}(c(T),T)\). Each component contributes with the same sign.

### Local-width lower bound

At \(d=1/4\) the Kolmogorov distance of \(C-dT\) from \(C-dT'\) is at most \(2\epsilon\), by using the target as an intermediate law and convolving the CDF bound for C with the independent shift. Both arguments are in \([-1/4,1]\). The variation of the centered square over that interval is \(25/32\). Integration by parts and the preceding identity give
\[
 \sum_i\pi_i E|c_i(T)-c_i(T')|\le (25/2)\epsilon .
\]
Approximating each component by its median costs no more in mean absolute error than using its independent copy. Thus the law of C is within \(25\epsilon/2\) in one-dimensional Wasserstein-1 distance of an M-atom law. Its distance to U is at most \(\epsilon\) by integrating the CDF difference. Yet U has distance at least \(1/(8M)\) to any M-atom law. In fact a Voronoi cell of length q costs at least \(q^2/2\) under density two and the lengths sum to 1/2. The triangle inequality proves the claimed \(1/(108M)\). If a finite target mixture is required, take at least \(108M\) evenly spaced midpoint atoms for U. The upper bound removes at most \(1/(216M)\), leaving the same order.

### Absolute lower and upper bounds for this example

Suppose instead that uniform absolute error is at most \(e=1/(32768M^2)\). At width \(r=1/(256M)\) the probability error is at most \(e/r\). Since \(C-rT\le C\le C-rT+r\) and U has density at most two, \(P=K(C,U)\le e/r+2r=1/(64M)\). At width \(1/4\) the distance between the shifted dependent and independent laws is at most \(4e+P\). The identical variance argument now gives an M-atom approximation of U within
\[
 P+(25/4)(4e+P)<1/(8M),
\]
a contradiction. For the upper bound, use M evenly spaced midpoint atoms of U. A single hinge \((U-z)_+\) has a nonnegative quadrature error bounded by \(1/(16M^2)\), since only its one kink cell contributes and this error is maximal for a central kink. Clipping is a constant plus the difference of two such hinges. Their nonnegative errors cannot add. This proves the upper bound. The \(M^{-2}\) conclusion here is specific to this target.

## Closest concepts

[Proximal averages](https://webpages.math.luc.edu/~rgoebel1/publications/journals/BauschkeGoebelLucetWang08SIOPT.pdf) and [resolvent averages](https://epubs.siam.org/doi/abs/10.1137/15M1020964) study averaging at a common parameter. The approximation here must work simultaneously at every disagreement width, which is also the scale of the proximal map. The common scale requirement is used in the lower bound. [Approximate Carathéodory bounds](https://proceedings.mlr.press/v70/mirrokni17a.html) concern sparse convex combinations under other geometric assumptions. [Fair regression by reductions](https://proceedings.mlr.press/v97/agarwal19d.html) is important precedent for constrained regression with an oracle. Column generation, minimax duality, quantiles, monotone couplings and midpoint quadrature are established. The specific claims to check for priority are the efficient quantile operation on this family, the lower bound even for arbitrary weights and continuous potentials, and the resulting calibrated deterministic predictor.
