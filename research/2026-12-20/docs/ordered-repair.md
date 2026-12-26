# Ordering a family of forecasts without sacrificing its weighted loss

[Python implementation](../experiments/order_repair.py) · [independent checks](../tests/test_order_repair.py) · [two-list fit](lattice.md)

## Motivating question

A service may ask for several magnitude estimates depending on how heavily to penalize missing a large earthquake. Independently fitted rules can disagree in the wrong direction. A higher weight on large magnitudes can give a *lower* estimate. Sorting the answers makes them ordered, but it can change the cost of the menu. When can the order be restored for **all** possible outcomes? What does it cost to forget the numerical levels at which the losses change?

These are questions about a menu of forecasts made **at one deadline**. Earthquake estimates should be allowed to move down when more evidence arrives. None of the results below order predictions across time. They also do not imply lower test MAE and lower high-label MAE for an individual forecast. That is a separate empirical question.

## Decision and information

Take \(d\) simultaneous forecasts \(a_1,\ldots,a_d\) at a fixed input. Law \(i\) incurs loss
\[
 L_i(z,y)=A_i(y)(z-y)_+ + B_i(y)(y-z)_+ .
\]
Coefficients are strictly positive and bounded. A positive importance \(\lambda_i\) can multiply both coefficients. We will protect their **sum** pointwise in \(a,y\), then obtain a separate result for each law on a specified distribution. For ordinary weighted absolute loss use \(A_i=B_i\). Pinball loss uses constants \(A_i=1-\tau_i,B_i=\tau_i\).

Supply a finite set of numerical landmarks. These divide the real line into open intervals, called bands, ordered low to high. At height \(u\) the information consists of the band \(l\) and the bits \(b_i=\mathbf1\{a_i\ge u\}\). This is the information available to a min/max ensemble with those constants. Permit fractional decisions \(x_i(l,b)\) between zero and one. They must be nondecreasing in every bit and in \(i\), nonincreasing in the band, and preserve all-zero and all-one rows. A table can be implemented as a mixture of ordinary Boolean tables by cutting it at a common uniform threshold. It is also possible to give a deterministic scalar per law by integrating its column between the least and greatest input and adding the minimum input. The scalar is ordered and bounded by the inputs. Jensen's inequality at fixed \(y\) makes its actual convex loss at most the mixture's loss.

The admissible **over** vector \(A(y)\) for a band is any vector attainable with \(y<u\) for some height in the band. The **under** vectors are defined with \(y>u\). In particular over sets grow along the bands and under sets shrink. The code supports a list of vectors with the first or last band at which each is possible. A piecewise constant weight on label intervals needs only one row per interval. Values taken only at an exact landmark can be entered separately with the corresponding first over and last under bands.

## Sharp factor

Write \(P_l\) and \(N_l\) for the sets of admissible over and under vectors in band \(l\). Define
\[
 \Gamma=\max_l\ \sup_{A\in P_l, B\in N_l}
   \max_{i\le j}\frac{A_j B_i}{A_i B_j},\qquad
 K=\frac{1+\sqrt{\Gamma}}2 .
\]
The nested active sets imply the same bound if \(A\in P_l,\ B\in N_k\) with \(l\le k\). Rescaling each law by \(\lambda_i\) does not affect \(\Gamma\).

**Claim.** For every positive importance vector there is an explicit table such that for *every* input list and outcome
\[
 \sum_i \lambda_i L_i(a_i^{\rm repaired},y)
 \le K\sum_i\lambda_i L_i(a_i,y).
\]
It fixes every already ordered list. This is the smallest possible factor uniform in the importances for this information model, using layer losses. Under ordinary interval supports it is also sharp for deterministic integrated forecasts. Below I give the construction and both bounds.

### 1. How far can a weighted isotonic projection move?

For an arbitrary binary vector \(b\) let \(p^A\) be its least-squares increasing projection under weights \(\lambda_i A_i\). Define \(p^B\) similarly. Include importances in the letters \(A,B\) for this proof. The chain projection consists of consecutive constant blocks whose levels are weighted averages. Every prefix of a block has average at least the level and every suffix at most the level. These statements follow from perturbing an entire block, a prefix downward or a suffix upward. A different direction that prevents that perturbation can only occur in an adjacent block of the same level, in which case merge them first.

Fix \(i\) and put \(q=p_i^B\). Let \(s\) start its \(B\)-block. Each prefix starting at \(s\) has \(B\)-average at least \(q\), including those running into subsequent blocks. Thus for \(0<q<1\), throughout any such prefix every zero of mass \(B_j\) can be paid for from **earlier** ones using \(qB_j/(1-q)\) mass. Just maintain a running balance. The exchange inequality \(A_j/B_j\le\Gamma A_h/B_h\) for \(h<j\) implies
\[
 \sum_{\text{ones}} A_h \ \ge\
 \frac{q}{\Gamma(1-q)}\sum_{\text{zeros}} A_j
\]
on the same prefix. End that prefix at the end of the \(A\)-block containing \(i\). Its \(A\)-average is no larger than \(p_i^A\), by the suffix property and increasing block levels. The endpoints \(q=0,1\) follow directly. Consequently
\[
 p_i^A\ge\frac{q}{q+\Gamma(1-q)},\qquad
 p_i^B-p_i^A\le\frac{\sqrt{\Gamma}-1}{\sqrt{\Gamma}+1}.
\]
The second inequality maximizes a scalar difference, with equality possible with two positions. The order of the indices in the first argument is essential. A bound requiring all **unordered** ratios would penalize desirable shifts in the same way as reversals.

### 2. The repair

Use the midpoint of this interval separately in every coordinate
\[
 \max\{0,\ 1-K(1-\sup_{B\in N_l}p_i^B)\}
 \quad\le x_i(l,b)\le\quad
 \min\{1,\ K\inf_{A\in P_l}p_i^A\}.
\]
The projection bound makes it nonempty. Both endpoints are increasing in \(i\) and nonincreasing along bands. They are increasing in the input bits because the isotonic fit is order preserving in its response vector. One direct proof uses its max-min representation by weighted averages of intervals. If the bits were already ordered, every projection reproduces them and the bounds coincide. For a given over vector \(A\), taking its weighted sum gives
\[
 \sum_i A_i x_i\le K\sum_i A_i p_i^A = K\sum_i A_i b_i .
\]
The equality follows by summing the fitted blocks. The analogous bound for \(B_i(1-x_i)\) follows from the lower endpoint. Integrating over heights below and above the actual \(y\), including the common exterior where the forecasts all agree, proves the claim. The table can be compiled without training labels. With fixed \(d\) the cost at inference is a sort and a table lookup over the intervals. The complete table has \(2^d\) patterns. For large \(d\), compute projections just on the encountered patterns.

### 3. Tightness

Take two positions \(i<j\) and compatible adverse vectors with cross-ratio approaching \(\Gamma>1\). Choose their importances so that \(A_j/A_i=B_i/B_j=\sqrt{\Gamma}\) after scaling, using the actual ratio if the supremum is approached. Other positions may have arbitrarily small positive importances. Put a one at \(i\), zero at \(j\). To spend at most factor \(k\), the over label requires an ordered common lower value of at most \(k/(1+\sqrt{\Gamma})\), while the under label requires an ordered upper value of at least \(1-k/(1+\sqrt{\Gamma})\). More precisely, if \(x_i\le x_j\), the two costs divided by their original costs are at least
\[
 x_i+\sqrt{\Gamma}\,x_j,\qquad
 \sqrt{\Gamma}(1-x_i)+(1-x_j).
\]
The maximum is at least \(K\), attained for these two laws at \(x_i=x_j=1/2\). The same table entry serves both scenarios. For deterministic forecasts choose two inputs with all votes on the ends of a short interval within the common band. For the over scenario take the bottom endpoint exactly at the label, and for the under scenario the top exactly at its label. Such intervals exist if both labels lie in the band or anchor its respective endpoint. With different label bands use a short interval immediately above the over label and another immediately below the under label. The over interval's band can be no higher than the under interval's. Its selected fractions are therefore at least those in the under scenario, which only strengthens the lower bound. A threshold exactly equal to the truth has zero integration length. The result is a worst case over all input lists. Additional information, for example the position of a layer within a band, changes this lower bound.

### 4. From an aggregate to separate laws

For a fixed input and label distribution define the vector of expected excesses, one coordinate per law, over its own original risk multiplied by \(K\). Use the expected loss of the randomized table before taking the scalar barycenter. This vector is affine in the finite monotone table and its image is a compact convex set for integrable losses. If no table has every excess nonpositive, strict separation from the nonpositive orthant gives a nonnegative vector of importances under which every table fails. Approximate zero importances by small positive values and use compactness. This contradicts the construction. Therefore **some** common ordered table on this specified distribution protects every law separately up to the same factor. Barycenters retain the result.

This last table generally depends on the distribution. For a finite design it can be fitted by a linear program over the monotone probabilities. An aggregate table computed with uniform importances need not protect the individual components separately. Estimation and selection on training data need a separate generalization analysis.

## Consequences for this study

* For \(A_i=B_i=1+c_i\mathbf1\{y\ge T\}\) with increasing \(c_i\ge0\), including \(T\) as one landmark gives \(\Gamma=1\). This also covers any positive family whose later-to-earlier importance ratios increase by steps at the supplied landmarks. The exact optimum at each price on the same fitted law can be attained by an ordered collection, as shown constructively in [the fitting notes](lattice.md).
* Omitting \(T\) can cost as much as \((1+\sqrt{(1+c_d)/(1+c_1)})/2\). No universal guarantee of a small error penalty follows just from sorting the independently fitted answers.
* For two equally-sided laws with a continuous, positive, increasing relative weight \(r(y)\) on a compact range, the largest within-band ratio determines \(\Gamma\). With \(k\) landmarks, equal increments of \(\log r\) minimize it and give \((r_{\max}/r_{\min})^{1/(k+1)}\). Any partition has at least one such large log increment by summation. The construction is explicit even for a smooth change of measure.
* For pinball loss at increasing quantiles the over coefficients decrease and the under coefficients increase. No landmarks are needed. This reproduces a known type of no-increase result for **summed** pinball loss. Forecasting at multiple deadlines is a different problem.

## Prior work and checks

[Flexible Model Aggregation for Quantile Regression](https://arxiv.org/abs/2103.00083) proves important pointwise guarantees for sorting and isotonic projection under summed pinball loss. [Rearrangement](https://doi.org/10.1093/biomet/asp030) and [isotonic regression](https://arxiv.org/abs/1904.04761) provide broader context. [Threshold-decomposed stack filters](https://www.sciencedirect.com/science/article/abs/pii/S003132030500141X) and [weighted lattice polynomials](https://orbilu.uni.lu/handle/10993/7713) already supply the representation. [Monotone comparative statics](https://cpb-us-w2.wpmucdn.com/campuspress.yale.edu/dist/3/352/files/2013/01/struloviciquah09.pdf) and [aggregation of single crossing](https://www.game.kier.kyoto-u.ac.jp/2009/100325Quah.pdf) supply related order theory.

The potentially new part is the **one-sided** projection sensitivity bound, its conversion into the sharp cost of order with a specified set of numerical landmarks, and the application to weighted high-label regression. This is a conjecture about priority, subject to further literature and independent mathematical review. The [tests](../tests/test_order_repair.py) check the projection against an independent implementation, feasibility against small unrestricted LPs, equality on two-position adverse examples, and the integrated deterministic forecasts with randomly varying weights. They cannot establish priority.
