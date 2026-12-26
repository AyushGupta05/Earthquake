# When can the worst label distribution be replaced by a single label?

[Plan](protocol-258.md) · [One tail level and the fast algorithm](interval-tail.md) · [Why upper tails matter](grid-results.md)

Suppose a single uncertain observation might be split between several labels in an interval. Each new label is shared by two forecasts. We compare their risks, sorting the errors of each separately. Can splitting yield a strictly larger difference than the worst choice of one label per observation?

For absolute loss with **one upper tail size** the answer is no. This remains true if we ask for the maximum over a range of sizes. For the **average of the worst 1% and the worst 5%**, the answer can be yes. We give an example, a proposed characterization for general spectral weights, and the extension to other losses. This concerns uncertainty in the outcomes. The forecasters and risk function stay fixed.

## A counterexample with one uncertain row

Both forecasts issue zero on a row of probability .004. Its label can be anywhere from 0 to 6. The other rows have fixed nonnegative losses.

| Probability | Candidate | Reference |
|---:|---:|---:|
| .004 | y | y |
| .009 | 6 | 6 |
| .001 | 5 | 6 |
| .037 | 5 | 5 |
| .001 | 5 | 0 |
| .948 | 0 | 0 |

There are five rows with potentially positive loss plus a common zero remainder. Use the equally weighted average of the two upper-tail means. Moving y from 0 to 5 changes the difference at rate $-.01$ per unit, then from 5 to 6 at rate $.05$. The best deterministic choice ties at the two ends. Instead split the .004 row equally between 0 and 6. The difference rises by **.05** relative to the best deterministic value. This holds even though the two forecasts agree on the uncertain row. Which other errors are displaced from each tail matters.

## Setup

Let w be nonnegative, nonincreasing and integrable on $(0,1)$, of integral one. Take the right-continuous representative. For a bounded nonnegative error X write
\[
 \rho_w(X)=\int_0^1 Q_X^\downarrow(t)w(t)\,dt
          =\int_0^\infty H(\Pr\{X>z\})\,dz,\qquad H(q)=\int_0^q w(t)\,dt.
\]
The first expression lists the largest losses first. The second follows by integrating the layers of X in either order. In particular $w(t)=p^{-1}{\bf1}_{t<p}$ gives the mean of the worst p fraction, including fractional mass at a tie.

Each row has fixed mass and two reports a,b. A deterministic adversary chooses one label from each nonempty compact interval. A randomized adversary chooses a probability distribution on the interval for each row. Each realized label feeds both losses. We compare
\[
  \rho_w(C(a,Y))-\rho_w(C(b,Y)).
\]
The risks are taken after pooling these conditional distributions, so splitting a row changes the ranks. We say **one label suffices** if the two suprema agree for every finite set of rows and reports.

Assume a real interval of outcomes with nonempty interior. C is continuous, zero on the diagonal and strictly increasing as the outcome moves away from the report on either side. A loss is additive along ordered segments when $C(x,y)=C(x,z)+C(z,y)$ whenever z lies between x and y. [Examples and an equivalent representation](interval-tail.md#which-outcomes-admit-this-simplification) include absolute loss and asymmetric distances.

## Proposed characterization

1. For any loss additive along ordered segments, one label suffices **if and only if both** of the following hold.
   * The function w is log-concave, allowing zero outside its interval of positivity.
   * Its nonnegative drop measure $\nu=-Dw$ on the **open** interval $(0,1)$ is log-concave or zero. Here $\nu((x,y])=w(x)-w(y)$. A point mass is log-concave. A measure spread over more than one point must have a log-concave density on an interval.
2. For **arbitrary paired losses**, even when the sets of possible loss pairs are finite instead of continuous paths, the normalized exponential weights $w(t)\propto\exp(-ct)$ for $c\ge0$ suffice. The constant weight is included. These are the only weights that work for every such problem.
3. Suppose additionally that the outcome derivative of C exists off the diagonal and is continuous in the report there. If C fails ordered additivity, the only weights that work for this C on all label intervals are those in part 2. Thus for squared error, the ordinary mean and exponential weights work, while one nontrivial upper-tail mean already fails. For a single upper-tail mean the [short proof](interval-tail.md) removes the differentiability assumption.

The conditions thus distinguish a single tail mean, with one drop, from a nontrivial combination of two different tail means below size one, with two drops. Mixing one such tail mean with the ordinary mean also fails, now by the condition on w. A linearly decreasing positive weight satisfies both conditions, even if its left limit at 1 is positive. The value at the single endpoint 1 is immaterial. Restricting the drop measure to the open interval is essential.

### A version using only ordinary integrals

Consider one row of mass $0<m<1$. For $0\le h\le m$ define
\[
 W_h(x)=\int_0^h w(x+t)\,dt,\qquad I_h(x,y)=W_h(x)-W_h(y)
 \quad (0\le x\le y\le1-m).
\]
The two tests for an additive loss are the following inequalities for all such m,h and all ordered offsets:
\[
\begin{split}
 I_h(i,j) I_m(u,v)&\le I_m(i,j) I_h(u,v),\qquad i<j\le u<v\le1-m, \tag{A}\\
 I_h(i,j) W_m(u)&\le I_m(i,j) W_h(u),\qquad i<j\le u\le1-m. \tag{B}
\end{split}
\]
Use cross products even when some of the factors vanish. These tests describe how much of a possible improvement can be collected from a **fraction** of a row relative to what must first be paid on that same fraction.

## Proof for ordered additive losses

### Step 1. Replace one row at a time

It is sufficient first to treat finitely supported conditional distributions. Arbitrary conditional distributions on compact intervals can be discretized with an arbitrarily small uniform error in both losses by uniform continuity. Coupling the old and new losses gives the same uniform bound on their quantiles. An optimum for deterministic labels exists by compactness. Throughout a one-row change all other atoms, including any previous replacements, remain fixed. A sole row of mass one also follows by approximation with a common fixed row of vanishing mass, since H is continuous.

Write A and B for the candidate and reference loss on this row. Parameterize the interval by a budget s on B from its minimum d to its maximum R. Define
\[
       F(s)=\max_{y:\ B(y)\le s} A(y).
\]
We can use the path $(F(s),s)$ in place of the feasible pairs. Every actual pair is weakly improved for the adversary by going to its budget on the path. Conversely every path point is weakly improved by an actual maximizing label having reference cost at most s. Monotonicity of both risks proves the replacement for points and distributions alike.

F is continuous, nondecreasing and piecewise affine with slopes zero and one, with at most two increasing segments. The minimum of B occurs at the projection of b onto the interval. As an admissible endpoint moves outward, its A decreases while approaching a. Once it moves away from a, any increase in A equals its increase in B by ordered additivity. A stationary endpoint or an earlier maximum gives a constant contribution. Taking the maximum gives the asserted path. This argument uses B as the coordinate, so nonlinear directed distances are allowed.

### Step 2. Quantify moving a fraction of a row

Subdivide the path at its corners, at the budgets in the conditional support, and whenever either loss crosses a loss of another atom on that side. Ignore zero-length pieces. Let $h_k$ be the mass of the row that traverses piece k. Then $m\ge h_1\ge h_2\ge\cdots\ge0$. The other atoms above the candidate and reference layers traversed have fixed masses $x_k,y_k$ respectively, nonincreasing along the path. On flat candidate pieces only $y_k$ is needed.

By the layer integral, a piece of length L contributes, relative to leaving all the mass at the initial point,
\[
   L[W_{h_k}(x_k)-W_{h_k}(y_k)]
   \quad\text{on an increasing piece},\qquad
   -L W_{h_k}(y_k)\quad\text{on a flat piece}.
\]
Thus the sign is fixed by the ranks. Let $c_k$ denote this contribution at $h_k=m$. Discard any terms with $c_k=0$, because their integrands have constant sign and vanish almost everywhere. Write $r_k\in[0,1]$ for the actual contribution divided by $c_k$.

Suppose a negative piece precedes a positive piece. The later positive piece has offsets $i<j$. The earlier reference offset u is at least j. A negative increasing piece has candidate offset $v>u$, so (A) makes the fraction collected on the later positive piece at most the fraction paid on the earlier one at equal h. For a flat negative piece use (B). Actual h can only fall as we move forward, so the same inequality holds for the actual fractions.

Set $\alpha_k=\max\{r_j:j\ge k,\ c_j>0\}$ with empty maximum zero. These coefficients are nonincreasing, dominate the fractions on positive pieces and are bounded by the fractions on negative pieces. Consequently
\[
 \sum_k c_k r_k \ \le\ \sum_k c_k\alpha_k\
 \le\ \max_{j\ge0}\sum_{k\le j}c_k .
\]
The last inequality writes the middle expression as a convex combination of prefix sums, including the empty prefix. The largest prefix corresponds to moving the whole row to one budget. Use Step 1 to obtain an actual label. Iterating over the rows proves sufficiency.

### Step 3. Realize every failure of (A) or (B)

For (A), take identical reports on the uncertain row and an interval extending from that report in one direction. Its path has both losses rising at speed one. Give it two consecutive pieces of lengths $L_1,L_2$ with other-atom candidate ranks v then i and reference ranks u then j. The change from moving the whole row is first negative then positive. Choose the lengths in the ratio $L_1:L_2=I_m(i,j):I_m(u,v)$ so that the two deterministic endpoints tie. A strict violation ensures both denominators are positive. Splitting h mass to the far endpoint and keeping the rest at the start yields a strictly larger value exactly when (A) fails.

For (B) use a flat first candidate piece while B increases, then both increasing. The ranks are u then j on the reference side, i on the second candidate piece. Set $L_1:L_2=I_m(i,j):W_m(u)$. Make $a<b$ and start at outcome b, moving toward a and past it. The previous maximum of A is reached again after the B distance $C(a,b)+C(b,a)$. Thus the path has the required initial plateau. By continuity this distance can be made any sufficiently small positive number. The remaining rise is obtained by continuing slightly farther. The deterministic endpoints again tie, and the split is strictly better when (B) fails.

In either construction scale both lengths down as necessary inside the report domain. To specify ranks put the remaining $1-m$ mass above, at the transition, or below the swept ranges on each side, then couple the two lists of masses by splitting them at their combined cumulative sums. Each fixed pair of small nonnegative losses is attainable with one fixed outcome and a separate report for each forecast by continuity and vanishing loss on the diagonal. Thus these examples use ordinary observations, with just one uncertain row. The integral tests are necessary.

## Equivalence to the log-concavity tests

We use two elementary facts. A nonnegative right-continuous function f on an open interval is log-concave exactly when
\[
 f(x+t)f(y)\ \ge\ f(x)f(y+t)
 \qquad (x<y,\ t>0)
\]
whenever all arguments are in the interval. One direction follows by interpolating on the log scale, the other from midpoint log-concavity and right continuity. Also, for nonnegative right-continuous f,g the inequalities
\[
 \Big(\int_0^h f\Big)\Big(\int_0^m g\Big)\le
 \Big(\int_0^m f\Big)\Big(\int_0^h g\Big),\qquad 0<h<m,
\]
imply $f(t)g(0)\ge f(0)g(t)$ at interior t. Indeed shrinking h toward zero gives the same comparison between the initial values and the integrals to t. The right derivative of the ratio of cumulative integrals is nonnegative wherever the denominator is positive. Equivalently, crossing products at $h=t,m=t+\epsilon$ and letting $\epsilon$ fall to zero gives $f(t)\int_0^t g\ge g(t)\int_0^t f$. If $g(0)=0<f(0)$, the first inequality forces the integral of g to vanish. The other zero cases are immediate.

**Condition (B).** With $u=j$, cancel the repeated term. The resulting comparisons of $W_h(i),W_h(j)$ give log-concavity of w by the two facts. Conversely, the translated ratios of w are ordered by log-concavity. Integrating the pointwise cross products over $[0,h]\times[h,m]$ orders the fractions $W_h(x)/W_m(x)$ increasingly in x. Subtracting $W(j)$ from $W(i)$ can only lower the fraction relative to the fraction for j. This gives (B) for $j\le u$. If $W_m(j)=0$, then $W_m(u)=0$ as well. Take limits from positive offsets to cover an unbounded integrable weight at zero.

**Condition (A).** On the interior let E and F be intervals $(i,j],(u,v]$ with E to the left of F. Apply the second fact to $f(t)=\nu(E+t)$ and $g(t)=\nu(F+t)$ to get
\[
       \nu(E+t)\nu(F)\ge\nu(E)\nu(F+t). \tag{C}
\]
Both functions are right-continuous. Conversely (C) applied after any common shift gives (A) by the same integration over two ranges. Boundary offsets and the final integration endpoint follow by limits, since w is integrable.

For clarity, (C) also applies to two overlapping intervals of the same length whose left endpoints are ordered. Partition their union into the first-only part, intersection and last-only part. The product involving the intersection twice cancels and the remaining three ordered products have the required sign. Thus $x\mapsto\nu((x,x+\epsilon])$ is log-concave wherever the window stays in the interior, by the first fact.

To pass to measures, (B) already gives log-concavity of w. A nonincreasing integrable log-concave weight is bounded near zero, by extrapolating a chord of its finite log on two interior positive points. Hence $\nu$ is finite. Divide the preceding window masses by $\epsilon$ and extend by zero outside the interval of admissible left endpoints. These log-concave densities converge weakly to $\nu$ as $\epsilon\downarrow0$ by averaging each interior point over its possible left endpoints. If the measure is nonzero normalize the masses and use closure of log-concavity under weak limits. Conversely a nondegenerate log-concave measure on the line has a log-concave density on an interval. Integrating the translation inequality for this density over $E\times F$ gives (C). For a point mass (C) is immediate because the right side cannot be positive for disjoint ordered intervals and a positive shift. See [Saumard and Wellner](https://arxiv.org/abs/1404.5886) for the classical log-concavity results. This proves part 1.

## When the pairs are arbitrary or the loss is nonlinear

For an exponential weight, $W_h(x)/W_m(x)$ depends only on h and m. To replace one row from a finite menu remove dominated pairs, since increasing A and decreasing B can only help. The remaining pairs can be ordered with both losses increasing. Along this list each candidate and reference layer traversed by mass h contributes the same fraction of its full contribution, independent of the ranks. Thus the total change is a convex combination of deterministic prefix changes as in Step 2. Approximation gives the same assertion for compact menus with continuous losses.

Conversely take two possible pairs with candidate and reference increments $d_A,d_B>0$ and other ranks x and y constant throughout their ranges. Moving h mass to the upper pair changes the difference by
\[
          d_A W_h(x)-d_B W_h(y).
\]
Tie the two endpoints by choosing $d_A:d_B=W_m(y):W_m(x)$ wherever both integrals are positive. If one label always suffices, swapping roles forces equality of the fractions at every h. This proves the required rank independence in part 2.

The same test follows for a smooth loss failing ordered additivity. If the outcome derivative were independent of the report on each side of every outcome, differences of two loss curves would be constant beyond both reports by the mean value theorem. Taking the intermediate report as endpoint and using continuity would give ordered additivity. Therefore for some outcome z and reports strictly on one side the magnitudes of the outcome derivatives cover a nontrivial interval of positive slopes. Choose a small outcome interval of length $\epsilon$ starting at z and moving away from the reports. Let both losses increase to first order at rates $d_A,d_B$ from that interval of slopes. The remainder is $o(\epsilon)$ uniformly on the shrinking interval for each of the two chosen reports.

Put fixed atoms with losses above or below this short range on each side to give the desired ranks x,y. To put a loss above the range use the same report and a fixed outcome a little farther on the same side. To put it below use that fixed outcome as the report. The two choices are independent for each fixed atom. For nearby x,y in the positive set of $W_m$, the ratio $W_m(y)/W_m(x)$ is near one and the required slopes exist. Every deterministic label now has first-order change zero. A split between the two ends would have positive first-order change in one of the two orientations if the fractions differed. Thus the normalized fractions are locally constant in x and hence constant throughout the connected positive set. This proves the same rank independence in part 3.

Finally, for fixed $0<m<1$ the weight cannot vanish on a terminal interval if all these fractions agree. Otherwise two offsets just before the end of its positive support give different truncation points inside a window of length m, choosing m sufficiently small. On the interior, dividing by h and shrinking h to zero now gives proportional translated windows. More explicitly
\[
   w(x+t)W_m(y)=w(y+t)W_m(x)\qquad (0\le t<m)
\]
by right differentiation of the common normalized integrals. Dividing by the equality at zero shows $w(x+t)/w(x)$ is independent of x for every admissible t, choosing m a little larger than t. Its logarithm is additive in t for sums less than one, and monotonicity forces linearity. This proves the exponential form, including the constant case, and completes the characterization.

## Research context and limitations

[Acerbi](https://www.sciencedirect.com/science/article/pii/S0378426602002819) develops the spectral risk framework. [Li, Tong and Xu](https://arxiv.org/abs/2212.08871) randomize the spectrum itself. [Sadana and Delage](https://arxiv.org/abs/2003.07915) study randomized strategies in distributionally robust risk-averse games. Translation inequalities and log-concavity are classical. The proposed new part is the criterion for replacing conditional label laws in the **difference** of two ranked risks, its necessity constructions, and the classification for ordinary losses.

The argument is for one uncertain label per atom. Requiring all stations of one earthquake to move together changes the feasible set. It does not give a near-linear algorithm for every spectrum that passes the test. The single-tail case additionally has the threshold construction in [P256](interval-tail.md). These are proposed results awaiting independent review and a broader priority check.
