# Which model classes admit optimal forecasts ordered by the importance of large outcomes?

This is a proposed structural result. The [original clipped comparison](clipped-order.md) can leave a restricted class of forecasts. The question here is whether some ordered choices inside that class are always possible. We obtain an exact criterion on a finite input space. It allows nonconvex classes and gaps in their possible forecast values.

## Statement

There are n possible inputs. A deterministic forecasting rule is a vector \(x\in C\subset\mathbb R^n\) of n numerical predictions. Assume only that C is nonempty and compact. For a law of \((I,Y)\) and a strictly positive price p, let \(R_p(x)=E[p(Y)|x_I-Y|]\). A price increases the importance of larger outcomes relative to p if \(q/p\) is nondecreasing in the outcome. Prices need not be probabilities. Assume integrable prices and finite risks. All real-valued outcomes, arbitrary conditional laws and arbitrary input masses are allowed.

Let \(S_i=\{x_i:x\in C\}\) be the possible predictions at input i. For any t let \(P^+(t)_i\) be the **largest** nearest point to t in \(S_i\), and \(P^-(t)_i\) the smallest. If \(S_i\) is an interval this is just clipping t to its endpoints.

**Theorem.** The following three statements are equivalent.

1. For every law and ordered pair of prices there exist optimal rules \(x_p,x_q\in C\) with \(x_p\le x_q\) coordinate by coordinate.
2. The class is closed under coordinatewise minimum and maximum, and contains a vector of simultaneous nearest predictions to each constant t.
3. For every law, ordered pair of prices and **any** supplied rules \(a,b\in C\), there are ordered outputs \(A,B\in C\) preserving their respective risks, \(R_p(A)\le R_p(a)\) and \(R_q(B)\le R_q(b)\). Already ordered coordinates stay unchanged. At each inversion both outputs are the same nearest-constant prediction clipped between the two inputs. One t and one tie direction, shared across inputs, suffice.

The implication from 3 to 1 follows by taking minimizers. The other directions require work. In particular, a class which merely permits some aligned optima under every change of price must admit the explicit repair of arbitrary supplied forecasts.

### Consequences

* It is enough to check law-independent properties of the forecasts themselves. For a finite list of possible output levels at each input, nearest-constant vectors change only at the midpoints of consecutive levels. The minimum and maximum check is a check on pairs of rules.
* For a class on a finite sample, closure under min and max is often called being a sublattice. That condition alone is insufficient. The same is true of the nearest-constant property alone.
* Greatest and least minimizers exist, since on a sublattice the pointwise maximum and minimum of any two minimizers are still minimizers by additivity. Compactness gives the extrema. In fact, any p minimizer and q minimizer can be replaced by their minimum and maximum, respectively.
* For interval projections a common cut without rounding is sufficient. The finite-messages question for arbitrary input forecasts is treated [separately](communication.md).

## Sufficiency of the class conditions

**Both tie directions are available.** For a closed subset of the line, distinct nearest points can tie only at a midpoint of an open gap. There are countably many such gaps. For a generic t all coordinates have a unique nearest point. Approach any tie value by generic levels from above or below. Compactness gives \(P^+(t)\) and \(P^-(t)\) in C. These maps are monotone, with right and left conventions respectively.

**Keep the repair in the class.** For a chosen vector P use
\[
 A=a\wedge(b\vee P),\qquad B=b\vee(a\wedge P).
\]
These expressions belong to C. On inversions \(a_i>b_i\) both equal \(c_i=\operatorname{clip}(P_i,b_i,a_i)\). Choose the level and convention minimizing the p risk over these inverted coordinates alone. The path with both conventions is compact. A sequence of levels has a monotone subsequence with a finite or infinite limit, and either one-sided limit is allowed. Large positive and negative levels include the two endpoints on every inversion. In particular the new p risk is at most that of a.

**The scalar labels can have different grids.** For \(z\in(b_i,a_i)\), define
\[
  T_i(z)=\tfrac12\big(\max(S_i\cap(-\infty,z])+\min(S_i\cap[z,\infty))\big).
\]
It equals z on \(S_i\) and the midpoint on each gap. It is nondecreasing. The level increment at z is accepted exactly when \(T_i(z)\le t\) for the upper tie convention, with strict inequality for the lower convention, up to endpoints of length zero. Thus integrating the accepted increments gives \(c_i-b_i\).

For each price p put a signed measure \(\nu_p\) on these levels. For each inverted input i push forward under \(z\mapsto T_i(z)\) the density
\[
 E[{\bf1}_{I=i}p(Y)(2{\bf1}_{Y>z}-1)]\,dz,\qquad b_i<z<a_i,
\]
and add the resulting measures. Its cumulative value on any accepted initial segment is exactly the saving in p risk from raising b to c on the inversions. If \(r=q/p\) is nondecreasing, then
\[
 d\nu_q(s)\ \ge\ r(s)\,d\nu_p(s)
\]
as signed measures, meaning their difference is nonnegative. On levels outside gaps, positive contributions come from outcomes above the level and negative ones from below. For a whole gap \((l,h)\), all its mass goes to the midpoint s. The contribution before weighting is \(|l-Y|-|h-Y|\), whose sign agrees with \(Y-s\), including equality. The same comparison therefore holds at the atom. This accounts for arbitrary continuous parts, discrete parts and ties without assuming a common grid.

The chosen initial segment J maximizes \(\nu_p(J)\). Every terminal piece of J has nonnegative \(\nu_p\)-mass, obtained by subtracting an earlier initial segment. A positive nondecreasing function on J is a nonnegative integral of indicators of terminal pieces. Consequently
\[
 \nu_q(J)\ge\int_J r\,d\nu_p\ge0 .
\]
So the right rule improves weakly relative to b, completing the proof of 2 implies 3. We only need the ratio on a bounded interval containing all possible forecasts, where it is bounded.

**Extremal minimizers.** If a is already p optimal, the upper endpoint of the cut path is a p minimizer. Use that endpoint in the proof. It raises b to \(a\vee b\) without increasing q risk. When b is q optimal this gives another q minimizer. Reflecting labels and outputs, with prices interchanged, gives the corresponding assertion for \(a\wedge b\) under p. This is the strong set order on the two solution sets. In particular greatest and least optimal selections are each nondecreasing throughout any price chain.
## Necessity of the class conditions

Assume statement 1, including for laws concentrated on just a few inputs.

### A two-label experiment recovers ordered linear perturbations

Fix arbitrary \(a,b\in C\). Let \(l=a\wedge b,\ h=a\vee b\) and \(K=C\cap[l,h]\). We have not yet shown that either corner belongs to C. On the active coordinates \(J=\{i:l_i<h_i\}\) choose any vectors \(\alpha_i>\beta_i\). Then the linear objectives \(\alpha\cdot x\) and \(\beta\cdot x\) on K have a pair of ordered minimizers. Coordinates outside J are fixed throughout K. If J is empty there is nothing to prove.

To see this, take a bounded positive strictly increasing function H and let \(p=1,\ q=1+\varepsilon H\). At coordinate i use **two possible labels**, \(l_i,h_i\), with unnormalized masses
\[
 \frac{w_i+\varepsilon\alpha_i}{2},\qquad
 \frac{w_i-\varepsilon\alpha_i}{2},\qquad
 w_i=\frac{2(\alpha_i-\beta_i)}{H(h_i)-H(l_i)}.
\]
Normalize all the masses by their common total. They are positive for sufficiently small \(\varepsilon>0\). At an inactive coordinate put unit mass at its fixed value. On the box, before the common normalization, p risk is affine with slope \(\varepsilon\alpha_i\) on each active coordinate. The q slope is
\[
 \varepsilon\beta_i+\frac{\varepsilon^2\alpha_i}{2}(H(l_i)+H(h_i)).
\]
At zero, either objective is minimized over C precisely on K, because every point inside the box ties and there is positive cost for leaving it. For each positive epsilon choose the ordered optimizers promised by statement 1. Compactness and uniform convergence give a common subsequence whose limits lie in K. At positive epsilon, projection into the box can only decrease risk, whether or not the projection belongs to C. Its affine risk therefore compares favorably to every point of K. Divide these comparisons by epsilon and take limits. The two ordered limits minimize the required linear objectives.

### The corners are forced

For a compact set there is a unique optimizer for almost every linear objective. Here is one justification. Its support function is finite and Lipschitz, hence differentiable almost everywhere. Every maximizer is a subgradient, and at a differentiability point that subgradient is unique. Apply this on the active coordinates with signs reversed for minimization.

Choose a strictly positive \(\alpha\) with a unique minimizer x on K. Pick \(\beta<\alpha\) with positive coefficients wherever a uses the lower endpoint and negative ones wherever a uses the upper. Its unique minimizer on the box is a. The preceding experiment implies \(x\le a\). Repeat with b and the **same** \(\alpha\). The two experiments may use different masses, but their limiting first objective and feasible set coincide. Thus \(x\le b\) and x must be l. For h, fix a strictly negative \(\beta\) with a unique minimizer and vary \(\alpha>\beta\) to expose a and b in turn. This forces h. The class is a sublattice.

### Nearest constants are forced

Fix t with all coordinate projections unique and denote the vector by c. If for every i,j there were some \(x^{ij}\in C\) with \(x^{ij}_i\ge c_i\) and \(x^{ij}_j\le c_j\), taking the meet over j and then the join over i would produce c. Indeed the meet lies below c and agrees at i. Thus if c is missing some distinct i,j prohibit this combination. Compactness gives a positive gap even if those two inequalities are relaxed slightly.

Use just i and j as inputs. Give them labels \(t-\epsilon\) and \(t+\epsilon\) with relative probabilities 1 and \(\epsilon\). Under price 1 any sequence of optimal rules has i component tending to \(c_i\), by uniqueness and compactness. Under a positive increasing step price multiplying the second outcome by \(\epsilon^{-2}\), every optimum has j component tending to \(c_j\). If the first rule were below the second, that second rule would have i component at least \(c_i-o(1)\) and j component at most \(c_j+o(1)\). This violates the gap. Therefore c belongs to C. Approach arbitrary tie levels from either direction as above, completing the proof.

## Simple failures

1. Take the two rules \((0,1),(1,0)\), plus \((0,0)\) and \((1,1)\) if desired for comparison. With only the two crossed rules the class is missing both corners. Even adding both constant vectors does not cure a missing corner in a larger class. For instance in three coordinates, keep \(000,111,100,010\). The constant property holds but the join 110 is absent.
2. The line of rules \((s,s+1)\) for \(0\le s\le1\) is a sublattice but lacks the vector \((1,1)\). Label the first input .9 and the second 1.1, with masses .6 and .4. The unique ordinary optimum uses \(s=.9\). Doubling the price above one makes the optimum \(s=.1\). A more expensive high label makes both reported values smaller.
3. For binary or rounded outputs the projected constant can be present without the literal constant. This is why the statement uses nearest feasible values. No convexity, shared output grid or richness of the feasible set was used.
## Scope of the proposed result

The mathematical setting has strong links to [Milgrom and Shannon on monotone comparative statics](https://lonessmith.com/wp-content/uploads/2023/06/Milgrom-MonotoneComparativeStatics-1994.pdf) and to [Dziewulski and Quah on linear objectives](https://economics.yale.edu/sites/default/files/pp-may2021.pdf). The strong set order, sublattice conditions, and use of linear objectives to expose constraints are established ideas. [Németh and Németh](https://arxiv.org/abs/1212.4415) study lattice-like conditions for isotone metric projections onto closed convex sets. The literature on [isotonic distributional regression](https://academic.oup.com/jrsssb/article/83/5/963/7056107) and [simultaneous optimality in isotonic regression](https://www.ism.ac.jp/editsec/aism/pdf/s10463-021-00808-0.pdf) is particularly relevant to the connection between ordered estimators and loss families.

The candidate contribution is narrower. Keep the feasible **set of forecast vectors** fixed and let the tilting ratio be an arbitrary positive nondecreasing function of the **outcome**, common to all inputs. Even requiring existence of a single ordered pair of optimizers for every such experiment forces the two class conditions. Those conditions in turn yield a shared level that repairs **any** pair within the class, including disconnected marginals. The criterion would fail if one restricted the laws too much in the necessity experiment. It gives no guarantee that optimizing estimated risks in this class will beat a fixed model out of sample. The nearest-constant condition, two-label reduction and within-class repair are the pieces to check for priority. No claim of a first result on comparative statics or isotonic prediction is intended.
