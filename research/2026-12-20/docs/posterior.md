# When can one predictive distribution implement every optimal tail decision?

A common recommendation is to estimate a distribution once and change the cost of underestimating the largest outcomes later. For a fixed threshold T we can upweight the outcomes at or above T and report a median. What if the point forecast must obey a shared constraint, for example being monotone in two inputs? The best constrained actions at different prices may be **impossible** to implement this way, even with full knowledge of the joint law. Here is a proposed characterization and a quantitative example. I have checked the arguments below and the numerical example. Independent mathematical review and a priority check are still needed.

## A numerical example with a sharp price of representation

There are two possible inputs. Predictions must satisfy \(0\le x_1\le x_2\le2\). The rows of this table are unnormalized joint masses.

| Input | Label 0 | Label 1 | Label 2 |
|---|---:|---:|---:|
| 1 | 1 | 2 | 0 |
| 2 | 6 | 0 | 1 |

Use absolute error. Each price multiplies mass on or above its threshold and leaves other mass alone. Divide each total cost by its **own** total priced mass.

| Threshold | Multiplier | Optimal pair | Minimum cost before division | Total priced mass |
|---:|---:|---:|---:|---:|
| .5 | 2 | (0, 0) | 8 | 13 |
| 2 | 7 | (1, 2) | 13 | 16 |
| 2 | 18 | (1, 2) | 13 | 27 |

For the first price, below 1 the slopes of the two separate costs are −3 and 4. The constraint forces the unique optimum to zero. For the others the individual medians are already ordered and unique.

Let v, w and u be the three decisions for input 1. Allow **any** fixed distribution Q there, including any extra atoms, and any tie choices. Suppose \(v<.5\). Write \(p=Q[Y<.5]\) and \(h=Q[Y\ge2]\). The first median implies \(p\ge2/3\). If \(w\ge.5\), the second gives \(p\le1-p+6h\), so \(h\ge1/18\). The last price now puts more than half its mass on or above 2. Thus \(u\ge2\). The optimal triple is impossible.

If \(v\ge.5\), the first normalized excess is at least \(.5/13\) by the two slopes and convexity. If \(w<.5\), the second excess is strictly above \(.5/16\). Otherwise \(u\ge2\) and the last excess is at least \(3/27\). Hence the worst normalized regret is **strictly above 1/32** for every such ordered procedure. The infimum is exactly \(1/32\). Give input 1 mass .525 at zero, .465 at \(z\in(0,.5)\) and .01 at 2. Give input 2 masses .75 and .25 at 0 and 2. The three decisions become \((0,0),(z,2),(z,2)\). Let z increase to .5. The bound is in magnitude units of this example, not a number estimated on a catalogue.

## A test with no fitted distribution

For \(S<T\), take triples of threshold and multiplier \((S,a),(T,b),(T,c)\), with \(1<a<b<c\). Whenever
\[
 (a-1)(c+1)>(a+1)(b-1)
\]
a necessary condition is
\[
 v<S,\quad w\ge S\quad\Longrightarrow\quad u\ge T.
\]
Indeed \(Q[Y<S]\ge a/(1+a)\) and \(Q[Y\ge T]\ge (a-1)/((a+1)(b-1))>1/(1+c)\). Any positive value of
\[
 \min(S-v,\ w-S,\ T-u)
\]
lower bounds the largest change needed in the three predictions to achieve a representation. The test allows ties and places no constraint on how the original distribution is estimated. Equality in the price condition is insufficient because of ties. [Code](../experiments/price_witness.py) and [tests](../tests/test_price_witness.py) compare this condition with a separate linear feasibility test. For any finite menu one needs only masses at the reported values, the thresholds and one point in each remaining open interval. On each cell all indicators in the weighted median inequalities are constant.

## Exact characterization

Let D be a compact set on the real line with at least three points, endpoints \(A<B\), and let \(C\subset D^n\) be compact and contain every constant in D. This includes closed intervals and finite ordered grids. Fix **any** \(L>1\). For a joint law of input \(I\in\{1,\ldots,n\}\) and label \(Y\in D\) consider the risk
\[
  R_{s,\lambda}(x)=E[(1+(\lambda-1){\bf1}_{Y\ge s})|x_I-Y|],
  \qquad A<s\le B,\quad 1\le\lambda\le L .
\]

**Claim.** The following are equivalent.

1. For every finitely supported joint law there are distributions \(Q_i\), one per input and fixed for all prices, such that for every price *some* minimizer over C has every coordinate a weighted median of its \(Q_i\) under that price.
2. C consists of all rules that are constant within the blocks of one fixed partition of the inputs, with each block free to choose any value in D independently.

The Qs can be arbitrary distributions, selected after knowing the law. They need not be calibrated or supported on observed labels. Medians can be chosen differently in each tie. It suffices to consider Q supported on \([A,B]\) since clipping to this interval preserves price membership and carries medians to medians. If condition 2 holds, take the label distribution conditional on each block and copy it to all its inputs. Use any point mass in D on a null block. A median in D is available for every price. This proves sufficiency.

### Step 1. The class must be closed under minima and maxima

We give the argument because only **one-step** prices are allowed here. For any two members a,b let \(l=a\wedge b,\ h=a\vee b\) coordinatewise, and \(K=C\cap[l,h]\). For any coefficient vectors \(\alpha>\beta\) strictly in every coordinate for which the respective linear minima on K are unique, write these minimizers as x and z. We show \(x\le z\).

For small \(\epsilon>0\), set \(d_i=\alpha_i-\beta_i\). At input i put masses \(d_i+\epsilon\alpha_i,d_i\) on \(A,B\), and masses \(\sqrt{\epsilon}\) on **each** of \(l_i,h_i\). Add coincident masses. Normalize jointly only at the end. Compare ordinary risk with multiplier \(1+\epsilon\) at any threshold s. On the box the first objective has slope \(\epsilon\alpha_i\) per active coordinate. The second has slope \(\epsilon\beta_i+O(\epsilon^{3/2})\), uniformly in s. The large endpoint masses control the slope for *every* s. The smaller tied masses enforce the box. Indeed, outside that coordinate interval the additional cost of the tied masses grows at rate at least \(2\sqrt{\epsilon}\) per unit distance, whereas all opposing slopes are \(O(\epsilon)\). Consequently the distance of any optimum from the box goes to zero by comparison with an element of K. Projecting onto the box cannot increase either cost. Compare the projected points with all elements of K, divide the risk differences by \(\epsilon\), and take subsequential limits. Compactness and uniqueness force the first optimum to tend to x and the second to z. No projected point was required to belong to C.

If \(x_i>z_i\), put s strictly between them. For all sufficiently small \(\epsilon\) the ordinary median at input i must exceed s. At least half of \(Q_i\) lies on or above s. After a strictly positive price increase more than half lies there. A new median below s is impossible. This proves the order.

A generic linear objective has a unique optimum on a compact set because its support function is Lipschitz and differentiable almost everywhere, and all maximizing points are subgradients. Fix a generic strictly positive \(\alpha\). Choose \(\beta<\alpha\) with positive entries when a uses the lower endpoint of an active interval and negative entries when it uses the upper. Its unique optimum on K is a. Repeat with b. The same x must be below both, so \(x=l\). Reflect the argument by fixing generic strictly negative \(\beta\) and choosing \(\alpha>\beta\) exposing a and b in turn. Then \(z=h\). This proves closure. Compare the [more general class question](class-order.md), where the price function itself can vary much more freely.

### Step 2. An attainable strict separation forces the extreme separation

Suppose \(x_i<x_j\) somewhere in C. Let \(\mu=(L+1)/2,\ h=(L-1)/4\). Give input i masses \(\mu+h,1\) at A and B and input j masses \(\mu-h,1\). No other inputs have mass. Whatever the threshold, the cost on these two coordinates, up to a common normalization and an additive constant, is
\[
 (\mu+h-\lambda)x_i+(\mu-h-\lambda)x_j .
\]
At 1 both chosen predictions must be A. At L both must be B. Near \(\mu\) every minimizing pair has a strictly positive gap by compactness and the attainable separation. Except at countably many multipliers the minimizing **pair** is unique. Indeed the minimum of the affine objectives is concave and differentiable except at countably many points. The derivative identifies the sum of the two coordinates and the value then identifies their difference.

Consider either Q. Let \(p=Q\{B\}\). The endpoint prices imply \(1/(1+L)\le p\le1/2\). For the threshold B the atom exceeds half the priced mass for \(\lambda>\lambda_*=(1-p)/p\). If Q has any interior mass, choose a threshold including some strictly positive mass m of it. The condition for B to be a median at this threshold is
\[
 \lambda p\ \ge\ 1-p+(\lambda-1)m.
\]
It fails at \(\lambda_*>1\). If \(\lambda_*=L\) this contradicts the required final optimum. Otherwise it fails on a whole interval just above \(\lambda_*\), where the price at B already forces B. Pick a multiplier there with unique minimizing pair. The two thresholds have identical true objectives and cannot produce different answers. The remaining case \(\lambda_*=1\) has half the mass at B and at least half at A already. Thus both Qs are supported on the endpoints. Near \(\mu\) avoid their two possible ties. The strict gap forces \((A,B)\) in the two-coordinate projection of C.

### Step 3. A strict order without its reverse is impossible

Suppose now \(x_i\le x_j\) always, with strict inequality attainable. Choose \(M\in D\) interior. By step 2 and closure under maximum with M, \((M,B)\) is attainable. Choose \(1<a<L\) and
\[
 a<b<1+(L+1)(a-1)/(a+1).
\]
The interval is nonempty. Give input i masses 1 and 2 at A and M, input j masses R and H at A and B. Choose H large enough to allow \(a(2+H)-1<R<bH\), and choose such an R. For \(A<S<M\), the price \((S,a)\) uniquely forces the pair \((A,A)\). Indeed its two initial slopes are \(1-2a<0\) and \(R-aH>0\) and their sum is positive. The ordered restriction and convexity prove the claim. The prices \((B,b)\) and \((B,L)\) uniquely give \((M,B)\), the individual medians. At input i this violates the three-price test above with \(T=B,\ c=L\). Thus any separated pair can be separated in both directions.

### Step 4. Recover the entire class

Group inputs that agree in every member. For each block choose a representative. For every other block step 2 supplies a member taking B on the first and A on the other. Taking the pointwise minimum over the other blocks produces B on the first and A everywhere else. A single block needs only the constants. Clip each such vector from above by a desired constant in D, then take the maximum over blocks. This realizes any blockwise labeling. The proof is complete.

## Interpretation for a fitted interval

The theorem assumes a common set of attainable constants, as in ordinary isotonic regression. It does not apply automatically to an arbitrary bank of input-dependent bounds. The two-input example does apply directly to the [potential class](interval-rule.md). Use the ordered endpoint pairs \((0,1)\) and \((0,2)\). Monotonicity forces ordered outputs, and choosing the low or high endpoint throughout implements both required optima. Even a rule family rich enough to supply ordered optimal forecasts can need price-dependent decisions. This does not prove that training separate rules improves held-out error.

## Relevant distinctions

* [Gneiting on point forecasts](https://arxiv.org/abs/0912.0902) explains the relation between losses and optimal point actions. Weighted absolute loss and its weighted median are standard.
* [Optimal solutions to the isotonic regression problem](https://arxiv.org/abs/1904.04761) studies simultaneous optimality for losses consistent with a given functional. [Isotonic distributional regression](https://academic.oup.com/jrsssb/article/83/5/963/7056107) provides a powerful simultaneous fitting result. Outcome prices in the present question change which functional is elicited.
* [Omnipredictors for constrained optimization](https://proceedings.mlr.press/v202/hu23b.html) and [omnipredictors for regression](https://proceedings.mlr.press/v247/gopalan24b.html) permit more general postprocessing and comparator guarantees. A recent [preprint on the number of linear scores](https://arxiv.org/abs/2611.30625) studies restricted representations. Our exact in-class optimum and the restriction to ordinary reweighting of a single distribution are essential. One can always store the joint law and solve the constrained problem again for each price. No impossibility for omniprediction in general follows.

[Audit plan](protocol-85.md) · [Price fitting](../experiments/posterior_audit.py) · [Extremal decisions](../experiments/proximal.py)
