# A stable forecast combiner with exact error on continuous inputs

This construction turns the [class criterion](class-order.md) into a method for one numerical forecast. It operates on the predictions of pre-existing systems. It does not require changing a neural network. Here the term stable refers to not amplifying perturbations of the **input forecasts** in the maximum norm. No such bound is claimed from waveforms through the neural networks.

## The comparator

Let \(x\in[a,b]^d\) be d estimates for the same example and let F return one number. Consider all functions satisfying coordinatewise monotonicity, unanimity \(F(c,\ldots,c)=c\), and the Lipschitz bound
\[
 |F(x)-F(y)|\le\|x-y\|_\infty .
\]
The output lies between the smallest and largest input. This class contains every fixed convex average, every input forecast and every order statistic. It also permits the combination to vary with both level and disagreement. On any finite support it is a compact sublattice and contains \(x\mapsto \operatorname{clip}(t,\min x,\max x)\). The class criterion gives ordering of its extremal optimizers for monotone changes in the price of labels.

## The recipe

Place a grid of spacing h on the domain, with both endpoints included. Translate and rescale so grid indices are integers. On grid vectors store an integer f with the three properties above. To evaluate it between grid points:

1. For a common \(U\) uniform on (0,1), let \(Q_U(s)=\lfloor s\rfloor+{\bf1}\{\{s\}>U\}\) in grid units. Apply the **same** U to each input. Write \(F_f(x)=E_U f(Q_U x)\) and convert back to physical units.
2. Compute the expectation exactly by splitting (0,1) at the fractional parts. No randomization is used at prediction time. For two inputs there are at most three lookups. This is triangular piecewise-linear interpolation with the diagonal from the lower-left to the upper-right of every square.
3. During fitting also round the outcome using **that same U**. Weight each resulting observation by the length of the subinterval in U and its original price and mass. Thus there are at most \(d+2\) integer observations per input and price. Optimize weighted absolute loss over the admissible tables.

### Why the fitting loss is exact

The extension has the three desired properties. On an interpolation simplex, its gradient consists of the nonnegative successive differences along a monotone path of grid vertices. They sum to at most 1, by the grid diagonal constraint. The function is continuous across neighboring simplices. Unanimity follows directly.

For fixed x, \(f(Q_U x)\) is nonincreasing in U. Its range has diameter at most one by the Lipschitz property. Since these are integers, its mean determines the entire step function up to ties. Consequently
\[
 f(Q_U x)=Q_U(F_f(x))\qquad\text{almost surely}.
\]
For two constants a and b, shared rounding preserves their order and expectations, so \(E_U|Q_U(a)-Q_U(b)|=|a-b|\). Applying both identities gives
\[
 E_U\big|f(Q_U x)-Q_U(Y)\big|=\big|F_f(x)-Y\big|.
\]
This identity is pointwise in the **real** x and Y. It holds for each admissible integer table. Prices use the original label and are unaffected. Rounding the label independently, rounding only once to the nearest point or storing a table of arbitrary real values do not give this argument.

### Approximation to any stable combiner

**Claim.** For any probability law with finite first moment, and any fixed nonnegative integrable label weight with finite weighted risks and positive mean, the best grid rule has normalized weighted MAE at most **h/2** above the optimum over all stable monotone unanimous combiners. The constant is sharp independently of the number of inputs \(d\ge2\).

**Proof.** Use unit spacing. Take any admissible real F and for each \(V\in(0,1)\) let \(f_V(z)=Q_V(F(z))\) on grid inputs z. This table is admissible. Distances on the grid are integers, and rounding at a common V preserves any integer difference bound. Take V uniform independently of U for this proof. The exact identity and the fact that \(Q_U(Y)\) is an integer imply
\[
 E_V|F_{f_V}(x)-Y|=E_U|F(Q_U x)-Q_U(Y)|.
\]
Write \(e(U)=F(Q_U x)-F(x)-(Q_U(Y)-Y)\). The first increment lies in \([-U,1-U]\) by monotonicity and nonexpansion, using the endpoint-clipped translations of x if necessary. Thus
\[
 -W\le e(U)\le1-W,\qquad W=(U-\{Y\})\bmod 1.
\]
Here W itself is uniform. The functions \(F(Q_U x)\) and \(Q_U(Y)\) are both nonincreasing in U with oscillation at most one. Their difference also has oscillation at most one since the two increments always have the same weak sign. As \(|e|\le1\), its range fits in \([-s,1-s]\) for some \(s\in[0,1]\). Intersecting the two intervals gives
\[
 E|e|\le\int_0^1 \max\{\min(s,w),1-\max(s,w)\}\,dw=\tfrac12 .
\]
The integral follows by splitting at s and \(1-s\). Integrate the triangle inequality with the original price. At least one V achieves the average bound. Rescale by h. For sharpness take the inputs 0 and h with deterministic label h/2. A continuous average is exact and an integer rule must miss by h/2.

The additive bound concerns the best function **in the stated comparator**. It applies on any one design law. A table learned from samples does not automatically get it on another law. A grid can include a very large number of possible tables, so statistical overfitting remains a separate concern.

### Why the price path can stay ordered

Off-grid labels are rounded in fitting but their original price is kept. For a general continuous ratio of prices this means one cannot simply invoke a theorem about the rounded label. Here the original task uses a threshold T that is a grid point. More generally assume that \(q/p\) is nondecreasing and constant on each half-open grid interval \([k-1,k)\). At a step from k−1 to k a positive saving requires \(Q_U(Y)\ge k\), which implies \(Y>k-1\) almost surely. A negative saving requires \(Y<k\). Hence with \(\rho_k\) the ratio in that cell, the expected q saving on any subset of grid inputs at this step is at least \(\rho_k\) times its p saving. The sequence of these multipliers is nondecreasing.

For two inverted grid forecasts use common cuts restricted to grid levels, leaving ordered entries unchanged. Min and max preserve feasibility. The p-optimal common cut has nonnegative aggregate saving on every terminal segment of the levels up to it. The preceding inequality and summation by parts give nonnegative q saving on the selected initial segment. This repeats the [repair proof](class-order.md) with a signed mass per grid step, accommodating the dependence of rounded inputs and labels. In particular least and greatest optimal tables are nondecreasing in the tail emphasis. Interpolation preserves their order on **all** real inputs.
**Boundary qualification.** The claim about both extremal optimizers assumes that both label prices are strictly positive. The pure high-label objective can discard every constraint contributed by low outcomes. In the [explicit test](../tests/test_field_core.py), use a unit grid from zero to two and observations \(((0,1),1)\) and \(((2,2),2)\), equally weighted, with T=2. At any positive weight on the first row the best table must output 1 at (0,1). At pure high loss a least optimum can output 0 there. A greatest optimum or a suitable one-sided limit avoids that reversal. This is why the pure-endpoint changes are recorded separately.

## Fitting a two-input rule

For \(i<j\), record the indicator that the grid prediction clears k, for \(i<k\le j\). Label this bit by
\[
 (i-k,\ j-k,\ -k).
\]
The set of selected bits must be upward closed in this coordinatewise order. If the triple at a second prediction dominates the first, its threshold has dropped by some integer \(r\ge0\), and neither input has decreased by more than r. Monotonicity and the Lipschitz property therefore force it to be selected too.

Conversely an upper set has nested bits at each input, hence specifies one integer prediction. Its order implies monotonicity when either input increases, and moving both up one grid unit can increase the prediction by at most one. The reverse orientation uses its own upper set. They agree at ties by unanimity. Monotone steps and joint diagonal steps stay within one orientation or touch that diagonal. These local constraints imply the global bound by comparison with clipped diagonal shifts. Thresholds outside the open-closed interval follow from unanimity.

At each bit add the signed saving in error from taking one higher step. A rounded observation of mass w contributes \(hw(2{\bf1}\{Q_U(Y)\ge k\}-1)\). Summing at the triples gives a maximum-weight closure problem with three forward neighbors per site. Rectangular padding with zero costs preserves the induced order. The [native cut](../experiments/field_flow.cpp) uses the maximum observed gap to bound the informative box and extends each extremal solution to the rest of the grid. The [Python layer](../experiments/field_core.py) checks agreement against the real-valued loss.

Let A and B be the two normalized improvements over the first forecast. Solve weighted sums for selected nonnegative prices, retaining supported gain pairs. The convex hull of attained points gives a feasible bound for maximizing \((A^2B)^{1/3}\) over random table choices with \(A,B\ge0\), and supporting lines bound the same quantity from above. The [search](../experiments/field_fit.py) interpolates the selected outputs deterministically, so convexity of MAE can give additional gains. The optimization gap describes the randomized problem only.

## Evidence and failure cases

The separate [finite class check](../results/class_order.csv) considered 4,861 exhaustively enumerated and 512 sampled classes. Of those, 568 satisfied the criterion. For each of the other 4,805 the code produced a law and increasing relative price with no ordered optimal pair. This check supports the proof. It says nothing about fitting a useful rule on new data.

The [P77 experiment](protocol-77.md) fit the pooled and specialist medians on a 0.1 grid. A control substitutes the free median for the specialist. In 150 strict-replay fits including both choices of second input, at most nine price queries were needed, the largest recorded gap was below \(10^{-7}\), and the pure endpoint had drops in the least optimizer in 106 fits. **Optimization was not the bottleneck.**

| Primary experiment | Both errors pass vs mix | vs pooled median | vs compact rule |
|---|---:|---:|---:|
| Five historical sets, 15 networks | 10/15 | 1/15 | 0/15 |
| Five historical sets, three networks | 8/15 | 1/15 | 0/15 |
| GEOFON disjoint pilot, three networks | 0/3 | 0/3 | 0/3 |
| GEOFON disjoint pilot, 15 networks | 1/3 | 0/3 | 0/3 |

On the 15-network historical replay, mean relative changes were −2.02% overall and −8.24% on high labels. With the second input changed to free, 13/15 cells passed against mix, 3/15 against the pool and zero against P58. At the three-network budget, the primary rule increased overall error in every GEOFON cell despite reducing high-label error. This is a poor substitute for the compact rule. It also illustrates why preserving the design objective, a small grid approximation bound and accurate price search do not imply transfer. Results are in [strict replay](../results/field/prefix), [three networks](../results/field/three-prefix) and [pilot](../results/field/pilot).

## What could be new

[Maximum closure](https://pubsonline.informs.org/doi/10.1287/mnsc.22.11.1268), [monotone lattices and simplex interpolation](https://mayagupta.org/publications/FastAndFlexibleMonotonicFunctions_NIPS2016.pdf), [deep lattice networks](https://arxiv.org/abs/1709.06680) and [optimal stack filters](https://doi.org/10.1109/29.1653) are precedents. Our candidate result combines the exact shared-rounding identity on continuous data, a sharp dimension-independent approximation constant and the threshold order for a restricted stable class. Each part needs independent scrutiny for priority. The experiment does not support a claim of superior earthquake accuracy for this grid method.
