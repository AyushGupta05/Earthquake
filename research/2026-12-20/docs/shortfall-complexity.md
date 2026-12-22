# Sharp worst-case cost of shortfall queries

[Audit and oracle model](shortfall-library.md) · [One-pair representation](shortfall-inverse.md) · [Plan](protocol-253.md)

Suppose the candidate is fixed and its loss laws are known. The reference can optimize over an unknown library of actions. An oracle supplies its best expected shortfall at any queried scenario. The aim is an interval containing the largest excess of the candidate over this optimized value. We study one edge of scenarios at a time. Endpoints are required. There are $k+1$ queries including those endpoints.

The [value-query result](shortfall-library.md#theorem-3-optimal-value-queries-on-a-line) gives the minimax interval length for a particular candidate as its best k-segment chord error $e_k(f)$. Here we take the worst over **all candidates that are single loss laws**, with losses in $[0,H]$. Our proposed sharp answers are

* For a single population over $0<l<u\le1$, the largest possible length is
\[
                 \frac{H}{k}\tanh\left(\frac{\log(u/l)}{4k}\right).
\]
The best common set of scenarios chosen in advance of seeing the candidate law can require exactly k times as much interval length.
* For two populations at a fixed tail fraction $0<p<1$, we give an exact finite recipe. For fixed p, as k grows the largest possible length is asymptotic to
\[
            \frac{H}{4k^2}\frac{-p\log p-(1-p)\log(1-p)}{p}.
\]
The binary entropy factor comes from the allowed curvature of a shortfall curve. At $p=1$ both candidate and reference restriction give zero chord uncertainty for an affine candidate.

These results are about the cost of optimizing the reference. We do not require knowledge of its losses or the number of actions. Knowing a specific reference family, or using queries off the edge, can change the lower bounds. The derivations use the worst feasible library, not a claim about the actual cost needed for earthquakes.

## A general calculation

Let a concave curve on $[A,B]$ have curvature measure $\mu=-f''$ on the interior, with
\[
                \int w(c)\,d\mu(c)\le H
\]
for a continuous strictly positive w. Suppose every such nonnegative curvature measure is attainable, allowing any appropriate affine part. Define
\[
 \kappa(a,b)=\max_{a<c<b}\frac{(c-a)(b-c)}{(b-a)w(c)},\qquad
 T_k=\min_{A=x_0<\cdots<x_k=B}
       \sum_{j=1}^k\frac1{\kappa(x_{j-1},x_j)}. \tag{1}
\]
**Claim.** The sharp worst-case error with k chords chosen after seeing f is $H/T_k$. The extremal curvature uses just k atoms.

On any $[a,b]$, a unit drop of slope at c contributes a triangular departure from the chord with peak $(c-a)(b-c)/(b-a)$ at c. Curvature outside contributes zero. Integrating gives a bound of $\kappa(a,b)\int_{(a,b)}w\,d\mu$ on the gap. The cost in (1) diverges for a collapsed interval, so a minimizing partition exists.

For the upper bound suppose $e_k(f)>d>0$. From the left endpoint repeatedly extend a chord up to gap d. We get k intervals with that gap before reaching B, since otherwise k chords suffice. This uses continuity and monotonicity of the gap under inclusion. Extend the last to B. The open intervals have disjoint curvature costs. Adding the previous bound gives $H\ge d T_k$. Let d increase to $e_k(f)$.

For the matching construction take a minimizing partition. In each interval put curvature cost $H/(T_k \kappa_j)$ at a maximizing point of $\kappa_j$. Each interval has gap $H/T_k$. Any k-chord approximation by interpolation has at most $k-1$ interior queries. At least one of the k intervals has no query in its interior. The gap there cannot decrease on extending to the enclosing chord. This proves the claim.

For a partition fixed *before* seeing f, the worst gap instead equals $H\max_j\kappa_j$, by concentrating all the curvature cost at a single maximizing point. This compares fixed grids with candidate-specific grids, keeping precisely the same oracle replies available at evaluation.

## Varying the fraction

Here the coordinate is $q=1/p$, $A=1/u$, $B=1/l$. The survival formula gives an integral of $\min(1,q/c)$ against heights with $c\ge1$. Thus the weight is $w(c)=c$. Conversely any such curvature is realized by assigning height $c\,d\mu(c)$ to survival $1/c$ in increasing order of c and using zero survival afterwards. The curvature alone suffices because affine terms do not affect chord gaps.

The maximizing kink is $\sqrt{ab}$, giving
\[
           \kappa(a,b)=\frac{\sqrt b-\sqrt a}{\sqrt b+\sqrt a}
                    =\tanh\left(\frac{\log(b/a)}4\right).
\]
Reciprocals sum to at least $k\coth(\log(B/A)/(4k))$ by convexity of the hyperbolic cotangent on the positive axis. Equality holds at a geometric partition. This is also the partition minimizing the largest individual $\kappa$. The two assertions at the start follow. A geometric grid is worst-case optimal for a common design, but for a known f the best partition generally differs. The geometric intervals for the latter calculation specify **the hardest f**.

## Varying the mixture

Use $[A,B]=[0,1]$, $r=(1-p)/p$ and
\[
       w(c)=\max\{c,(1-c)/r\}.
\]
After reflecting the argument if necessary, the [inverse characterization](shortfall-inverse.md) gives this curvature budget as a necessary condition, by $M\le1$ and $q\le H$ there. It is sufficient for curvature alone. Given such a measure choose $f(1)=H$ and $f(0)=H-\int c\,d\mu$. The resulting curve has last slope zero, hence is nondecreasing and bounded in $[0,H]$. The characterization holds with $q=H,M=1$. Reflection preserves the optimally placed chord error. The worst over either orientation thus equals the result for the displayed w.

Put $L=-\log(1-p)$, $R=-\log p$. On intervals left of p, $\kappa=r\tanh(\log((1-a)/(1-b))/4)$ with maximizer $1-\sqrt{(1-a)(1-b)}$. To the right the previous geometric formula applies. On a straddling interval use the left maximizer if at most p, the right maximizer if at least p, and p otherwise. The right maximizer never exceeds the left one, by Cauchy–Schwarz, and on each side the maximand is unimodal.

At most one interval contains p in its interior. On each other interval $\kappa\le\frac14\int_a^b 1/w(c)\,dc$. Summing and applying Cauchy–Schwarz gives $T_k\ge4(k-1)^2/(rL+R)$. For the upper bound use p as a partition boundary with i intervals on the left and $j=k-i$ on the right, equally spaced in each side's logarithmic coordinate. Then
\[
 T_k\le (i/r)\coth(L/(4i))+j\coth(R/(4j)).
\]
Taking $i/k\to rL/(rL+R)$ proves $T_k\sim4k^2/(rL+R)$. This is the entropy formula. The limit is for fixed p. For example $e_1$ in the worst case is exactly $H(1-p)$ even at tiny p, so the approximation need not be close for small k.

## Exact finite recipe for two populations

Compute the minimum over the following two lists. Together they use k closed-form values and at most $k-1$ scalar roots. We include the derivation to make clear why a split near p need not always put a boundary at p.

**A maximizing kink equals p.** Take all integers $i,j\ge0$ with $i+j=k-1$. Include the value
\[
 \frac{i+1/2}{r}\coth\left(\frac{L}{4(i+1/2)}\right)
 +(j+1/2)\coth\left(\frac{R}{4(j+1/2)}\right)
 -\frac{1+1/r}{2}. \tag{2}
\]
To see this, let $[x,y]$ be the interval containing the kink at p. Its contribution when choosing that kink is $p/(p-x)+p/(y-p)$. For fixed x the i intervals to its left have optimal log spacing, and likewise for j to the right of y. Minimize the sum of the left terms independently. In the coordinate $s=-\log(1-x)$ the objective is
\[
           \frac{i}{r}\coth\left(\frac{s}{4i}\right)
                     +\frac1{r(\exp(L-s)-1)}.
\]
For $i>0$ its derivative vanishes exactly at $s=2i L/(2i+1)$, equating $\sinh(s/(4i))$ with $\sinh((L-s)/2)$. Both ends diverge. When $i=0$ put $s=0$ and omit the first term. The right side uses $t=-\log y$, j, R and the prefactor 1 in place of $1/r$. This gives (2). The computation minimizes with the specified kink fixed to p. Even if changing it could help for a particular split, the resulting value is an attainable cost in the joint minimization over partitions and kink positions.

**No maximizing kink equals p.** Take positive integers i and j with $i+j=k$. Find the unique root $x\in(0,1)$ of
\[
 \sqrt{\frac{1-x}{x}}\,
 \frac{\sinh(-\log(1-x)/(4i))}
      {\sinh(-\log x/(4j))}=\frac1{\sqrt r}.
\]
Use it only for $p^{2j/(2j-1)}\le x\le1-(1-p)^{2i/(2i-1)}$. Include
\[
 \frac{i}{r}\coth\left(\frac{-\log(1-x)}{4i}\right)
        + j\coth\left(\frac{-\log x}{4j}\right). \tag{3}
\]
Indeed at a minimizing partition without a kink at p, all left kinks precede all right kinks. Both types must occur, since an interval starting at zero cannot have a right interior optimum, and one ending at one cannot have a left interior optimum. All kink types are preserved by sufficiently small perturbations. With x the boundary between the two types, stationarity within each side and strict convexity of the respective log costs force equal log spacing on that side. The last left kink is $1-(1-x)^{1-1/(2i)}$, the first right kink $x^{1-1/(2j)}$. This gives the stated inclusion test. Differentiating (3) gives the displayed root. Its left side rises from zero to infinity. In fact its log derivative multiplied by $x(1-x)$ is bounded below by
\[
      -1/2+\frac{x}{-\log(1-x)}+\frac{1-x}{-\log x}\ \ge\ 1/2,
\]
using $z\coth z\ge1$ and $\log z\le z-1$. This proves uniqueness and completes the list. For example at $p=1/2,k=2$ the worst error is $(3/2-\sqrt2)H$, whereas at $k=1$ it is $H/2$.

## Prior work

[Gavrilović](https://www.sciencedirect.com/science/article/pii/0022247X75900955) treats minimax approximation of a given convex function by straight segments. [Rote](https://page.mi.fu-berlin.de/rote/Papers/pdf/The%2Bconvergence%2Brate%2Bof%2Bthe%2BSandwich%2Balgorithm%2Bfor%2Bapproximating%2Bconvex%2Bfunctions.pdf) studies approximation of convex functions using values and supporting lines. Those classical themes include the inverse-square behavior. The proposed sharper claims here concern exact finite **worst best-interpolation errors** for the two realizable shortfall families, their extremal losses and their conversion to comparison-oracle bounds. Further checks of approximation theory and actuarial discretization work are needed before asserting priority.
