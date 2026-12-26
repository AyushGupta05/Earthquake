# How much information does an ordered pair of forecasts need?

This note contains proposed results. [P68](clipped-order.md) repairs a pair with a common value. The question here is what can be gained by allowing the two users to receive **different** ordered values. All guarantees below concern **one specified probability law**, for example a weighted empirical calibration set. No guarantee is transferred automatically to a future catalogue.

## Setting

Let two supplied forecasts be a and b, with prices p and q. A price is a strictly positive function of the label. Loss under price p is \(p(y)|y-a|\). Each user compares with their own supplied forecast. Prices can be normalized independently without affecting the problem. The ratio \(r=q/p\) is nondecreasing, with \(0<m\le r\le R<\infty\). Assume bounded forecasts in a real interval and integrable prices with finite risks. Forecasts already in order stay unchanged.

The decoder knows the price functions, the input and the supplied forecasts. It may even know the unlabeled distribution of inputs. The fitter knows the law including labels and chooses **one message shared by all crossings**, from a predetermined alphabet. The outputs A and B have to satisfy \(A\le B\) on every input. For each law some message must preserve both risks in expectation, including on arbitrary discrete laws. The decoder may be nonlinear and each message may specify different actions at different inputs. We count messages for a single comparison. Storing a raw real number at infinite precision costs infinitely many messages.

Two endpoints are always available on an inverted pair \(a>b\). Output both b or both a. For common outputs we can also clip a shared scalar t into \([b,a]\). [P68](clipped-order.md) proves that a suitable t suffices. If the ratio falls somewhere, even unlimited messages and unequal outputs cannot give the universal result. Two labels with opposite unique weighted medians suffice to see this.

## A finite rule, including continuous price ratios

Write \(w_s=\min(q,sp)\) for the intermediate price at s. On the inverted rows only, compute the total **saving**
\[
 D_s=E[{\bf1}_{a>b}\, w_s(Y)(|b-Y|-|a-Y|)].
\]
Choose a predetermined chain \(m=s_0<s_1<\cdots<s_L=R\). Require, for each consecutive \(s<S\),
\[
 u_S(z)+v_s(z)\ge1,\qquad
 u_S(z)=\min(1,r(z)/S),\qquad v_s(z)=\min(1,s/r(z)).
\]
Almost every z suffices in this inequality. Any step \(S/s\le4\) works by the arithmetic and geometric mean inequality inside the gap. Outside it one term is 1. Jumps in the ratio can permit much larger steps.

* If \(D_m\le0\), give both users b on every inversion.
* Otherwise if \(D_R\ge0\), give both a.
* In all remaining cases choose an adjacent pair \(s,S\) with \(D_s\ge0\) and \(D_S\le0\). Such a pair exists without any monotonicity assumption on D. Output
\[
 A=a-\int_b^a u_S(z)\,dz,\qquad B=b+\int_b^a v_s(z)\,dz.
\]

**Claim.** This uses at most \(2+\lceil\log_4(R/m)\rceil\) messages, preserves both risks for the fitting law and orders all future outputs. Both outputs stay in the interval between the inverted forecasts. Common proportional prices need just two messages. With a continuous ratio spanning 1 to 4 this gives three messages even at unlimited forecast resolution.

**Proof.** At the endpoints \(w_m=mp\) and \(w_R=q\), so the decision signs have the stated meaning. In the remaining case, the integral inequality gives order. For a price w define the per-level saving
\[
 H_w(z)=E[{\bf1}_{b<z<a}\,w(Y)(2{\bf1}_{Y>z}-1)].
\]
Its integral is the saving from moving b to a. For fixed y, the factor \(2{\bf1}_{y>z}-1\) is nonincreasing in z. Raising b by a given length takes the leftmost levels. The saving is at least that from spreading that length using any density in [0,1]. Lowering a takes the rightmost levels, with the sign reversed, again at least as good as spreading. This also follows by integrating the two constant pieces separated by y.

For the right user, \(w_s/q=v_s\) is nonincreasing. For \(Y>z\) the multiplier is at most \(v_s(z)\), and below z the opposite inequality acts on negative contributions. Hence \(H_{w_s}\le v_s H_q\). On the left \(w_S/(Sp)=u_S\) is nondecreasing and \(H_{w_S}/S\ge u_S H_p\). The two actual savings therefore satisfy
\[
 \text{right saving}\ge\int v_s H_q\ge D_s\ge0,\qquad
 \text{left saving}\ge-\int u_S H_p\ge-D_S/S\ge0.
\]
This proves the claim. All integrals with respect to z ignore ties on sets of length zero. A price atom at an extreme label must still be covered by the pointwise bounds m and R.

**Composition.** Use a fixed [valid comparison schedule](parallel.md) with one assigned price per position. The induction establishing order uses only that a crossing is replaced by two ordered values inside its interval. Previously enforced smaller values remain below both new values and previously enforced larger ones remain above. Each comparison preserves the two affected users' risks, so the whole menu has the same property. The new rule makes no promise about entire intervals of prices assigned to one position. The older common cut does.

**Stability in forecasts.** For a fixed message and prices both outputs are nondecreasing in both inputs. Translating a and b upwards by the same amount h increases the first output by at most h because u is nondecreasing. The second increases by at most h because v is nonincreasing. The formulas agree continuously across ties. Sandwich arbitrary inputs between two common translations to obtain joint nonexpansion in the maximum norm. This persists through all layers. A change in the discrete fitted message can still change a forecast abruptly.
## A reduction that permits arbitrary decoders

For any K distinct values \(r_1<\ldots<r_K\) attained at interior continuity points of r, any universally successful M-message rule gives M pairs of vectors \(x^h,b^h\) in \([0,1]^K\) with \(x^h\le b^h\). With \(Q=\operatorname{diag}(r_j)\), for **every** \(z\in\mathbb R^K\) at least one message satisfies
\[
 z^\top(1-x^h)\le0,\qquad z^\top Q b^h\ge0. \tag{1}
\]
Here x is the normalized new left forecast and b with a superscript is the normalized new right forecast. This latter notation is local to the lower bounds. If equality of forecasts is required then \(x^h=b^h\). The conclusion also holds for any finite collection of distinct limits of such price ratios, by compactness.

For the proof, place disjoint small input intervals around the K points. At input j use their endpoints \(\ell_j<h_j\) as the inverted forecasts \(a=h_j,b=\ell_j\), and restrict Y to these two endpoints. Project the two predicted values to this interval and normalize it to [0,1]. Neither projection can increase absolute error at these labels. Taking expectations of independent randomized predictions preserves order and cannot increase convex losses. Define \(c=p(\ell_j)\), \(d=p(h_j)\), \(e_j=cd/(c+d)\). Give the input mass proportional to \(1/((h_j-\ell_j)e_j)\), fixed before the labels. For \(|z_j|\le1\) give its upper label conditional probability
\[
 \frac{c}{c+d}+\frac{z_j cd}{(c+d)^2}.
\]
This is in [0,1]. The p-weighted difference of upper and lower probabilities is \(e_j z_j\). Their sum divided by \(e_j\) is at most 3. Consequently, after removing a common positive normalization, the slope of the saving for p in the unit interval is \(z_j\), and the q slope differs from \(r_j z_j\) by at most three times the maximum endpoint error in r. This argument allows arbitrary variation of p near the points.

Shrink the intervals. Extract a single converging subsequence of all the finitely many normalized decoder coordinates, independently of z. For each z the finite union of closed successful-message conditions passes to the limit. Scaling covers arbitrary z. This proves (1). No fixed frequency of the discrete input types or continuity of the decoder was assumed.

## Why exact ties can be expensive

**Claim.** With a common output required at each inversion, at least K+1 messages are needed for the K price values above. In particular for K distinct consecutive constant bands of positive width the [K+1-cut upper bound](clipped-order.md) is sharp even at arbitrarily small spacing between the price values. Any infinite essential range rules out every fixed finite alphabet.

Indeed for any \(\lambda>0\), (1) implies that for every z at least one message satisfies
\[
 z^\top((\lambda I+Q)x^h-\lambda\mathbf1)\ge0 .
\]
By separation, zero is in the convex hull of the parenthesized vectors. Thus the convex hull of the M vectors \(x^h\) contains the entire curve whose j-th coordinate is \(\lambda/(\lambda+r_j)\). This curve has affine dimension K. A putative affine relation has zero constant term by letting \(\lambda\) decrease to zero. Dividing by \(\lambda\) gives a linear dependence among \(1/(\lambda+r_j)\). Clear denominators and evaluate the resulting polynomial identity at each distinct \(-r_j\). Every coefficient vanishes. A convex hull of M points has dimension at most M−1.

## Exactly when three messages suffice

Take the bounds m and R to be the essential extremes, also bounding r at every possible label. Assume \(m<R\). Three messages suffice **if and only if**
\[
 \frac{r}{R}+\frac m r\ge1 \quad\text{at every essential price value }r. \tag{2}
\]
For continuous ratios spanning [m,R], this is precisely \(R/m\le4\). It also explains why a two-band ratio permits a three-state rule for arbitrarily large price jumps.

Sufficiency uses the single step m to R. For necessity take a finite list containing the two extremes and any proposed violating value, using the limit version of (1). All positive z force a word with both vectors equal to 1. All negative z force another with both vectors zero. On the open cone \(z^\top\mathbf1>0,\ z^\top r<0\), neither word works, so a third message is necessary. For that message put \(u=1-x\) and \(v=Q b^h\). The polar of this two-inequality cone gives
\[
 u=\alpha r-\beta\mathbf1,\qquad v=\gamma\mathbf1-\delta r
\]
for nonnegative coefficients. Equivalently, test every perturbation perpendicular to both 1 and r to obtain membership in their span, then vary the two inner products independently for the signs. Since \(u_R\le1\) and \(v_m\le m\), we have \(u_i\le r_i/R\) and \(v_i\le m\). The output order requires \(u_i+v_i/r_i\ge1\), giving (2). For proportional prices, the two endpoint words alone are necessary and sufficient.
## Exact cost for stable decoders

For a continuous ratio covering [m,R], the upper bound of \(2+\lceil\log_4(R/m)\rceil\) is **sharp for nonexpansive decoders**. The stability condition is modest. Within a fixed message, at equal-width input pairs, moving both inputs up by h can increase neither output by more than h. A 1-Lipschitz map of the two supplied forecasts in the maximum norm has this property. We impose it across inputs within a fixed unlabeled support. We do not impose order in the messages or exact agreement of the two outputs.

**Proof.** Use the reduction with the same interval length at each input and send this length to zero. For each word the vector \(u=1-x\) is nondecreasing in j and the normalized right positions \(b^h_j\) are nonincreasing. Projection in the reduction preserves these properties. Let \(L=\lceil\log_4(R/m)\rceil>0\).
For \(L=1\) use any sign conflict between the endpoints. For \(L\ge2\) choose \(L+1\) increasing price values \(r_0=m,\dots,r_L=R\) with first and last ratios greater than 2 and every interior ratio greater than 4. This is possible because \(R/m>4^{L-1}\). For transition j from \(r_j\) to \(r_{j+1}\) use \(z_j=1,\ z_{j+1}=-c_j\) and zero elsewhere. Choose \(c_0\) just below 1 and the remaining \(c_j\) just below one half. In each case \(r_j/r_{j+1}<c_j<1\) so both endpoint messages fail. A successful word has
\[
 u_j\le c_j,\qquad b^h_{j+1}\le r_j/(r_{j+1}c_j).
\]
For every transition before the last the second bound is strictly below one half. The right positions cannot increase. Every later transition needs its left position above one half. Thus the L words for the transitions are distinct from one another and from both endpoints.

### Price gaps

More generally let E be the closed essential range of the monotone ratio, bounded by positive m and R with those values in E, still covering all pointwise label ratios by [m,R]. Starting at \(s_0=m\), take the largest possible step
\[
 s_{j+1}=\min\left(R,\inf_{r\in E,\ r>s_j}\frac{r^2}{r-s_j}\right).
\]
The inequality for each gate is exactly this restriction on the step. The step always reaches at least \(\min(4s_j,R)\). Let L be the number of steps to R. Then L+2 messages suffice by the integral construction. The largest admissible step is nondecreasing as a function of its starting point. By induction no other chain using this step condition finishes in fewer steps. We do not claim an exact lower bound for all discontinuous spectra.
### Without any stability assumption

For continuous ratios a logarithmic lower bound still holds. Use K price values \(r_j=m d^{2j}\), \(0\le j<K\), with \(d>3\) and last value at most R. For each of K+1 cuts choose \(z_j=d^{-j}\) to its left and \(-d^{-j}\) on or to its right. If two cuts shared a word, take position j between them. The later cut requires \(u_j\le1/(d-1)\) by bounding all negative terms to its right by the geometric sum. The earlier cut requires \(b^h_j\le1/(d-1)\) by bounding all positive terms to its left using \(d^{-j}r_j=m d^j\). This contradicts \(u_j+b^h_j\ge1\). Thus at least \(2+\lceil\log_9(R/m)\rceil\) words are necessary when \(R>m\). The base-4 exact cost above is for stable decoders. The three-message characterization needed no stability at all.

These results concern the **single label-dependent choice for one comparison**. They provide upper bounds by composition, without an additivity claim for encoding a whole schedule. A smaller alphabet does not by itself imply faster computation or lower test error.
## What held up on data

[P73](protocol-73.md) compares nine label prices per fit. Each starts from separately selected forecasts. The test asks whether **every** corrected price had MAE no higher than its own original forecast, up to \(10^{-9}\). The 28 numerical tasks contribute two directions, two seeds, five folds and two model banks each. The five earthquake datasets contribute three deadlines, five folds and two banks each. Folds and banks reuse observations. These are counts of fitted menus.

| Method | Numeric design / 1,120 | Numeric test / 1,120 | Earthquake design / 150 | Earthquake test / 150 |
|---|---:|---:|---:|---:|
| P73, finite comparison | 1,120 | 363 | 150 | 44 |
| [P74](protocol-74.md), endpoints then common cut | 1,120 | 369 | 150 | 44 |
| Higher endpoint first | 1,120 | 364 | 150 | 49 |
| Common right-price cut | 1,120 | 250 | 150 | 35 |
| Binary choice | 1,051 | 359 | 150 | 44 |
| Isotonic projection | 155 | 139 | 23 | 15 |
| Sorting | 92 | 86 | 0 | 2 |

Of the 1,043 numeric fits with actual test crossings, 286 passed with P73, 292 with endpoints then a common cut, and 173 with the common cut alone. Aggregated within dataset, P73 won on 25 and lost on two against the common cut alone. Against the endpoints-then-cut control it won on one and lost on six. The two endpoint-first algorithms differed on test predictions in 157 numeric fits and 11 earthquake fits. Much of the empirical gain appears to come from checking endpoints first. The finite alphabet is a distinct theoretical advantage under a communication constraint.

At a looser excess tolerance of \(10^{-4}\), P73 failed on 1,436 of 10,080 individual prices and 552 numeric menus. It failed on 93 of 1,350 prices and 39 earthquake menus. A single numeric price increased loss by as much as 0.488 in normalized units. Holding every design risk fixed cannot protect a new distribution. For the disjoint GEOFON pilot, P73 protected 7 of 30 held-out menus. So did the endpoints-then-cut control.

The [numeric](../results/prices/numeric_prices.csv), [strict replay](../results/prices/prefix_prices.csv) and [pilot](../results/prices/pilot_prices.csv) summaries distinguish individual prices from whole menus. The [report generator](../experiments/ramp_report.py) checks the two runs against each other before aggregation. The fields ending in **1e4** count failures at \(10^{-4}\). Unspecified comparisons in the table use the tighter tolerance.
