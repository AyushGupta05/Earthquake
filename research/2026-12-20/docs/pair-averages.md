# One forecast, two decompositions

[Research question](protocol-197.md) · [How much is lost with sparse comparisons?](sparse-risk.md) · [The previous decision](three-benchmarks.md)

Averaging two predictions on opposite sides of an observation can reduce absolute error. Pairings that best capture this saving for large events can differ from the ones that do so over all events. We can use **both**, while issuing just one number at each station. The two ways of averaging must put exactly the same total weight on each model.

We propose this as a method for using a **table of gains**, including settings where the original predictions or the individual labels cannot be retained. When the raw fitting data are available, direct convex optimization of the forecast itself is an important stronger comparator. The comparisons below concern certificates on the distribution used to construct the table. Empirical and model-based tables need their own analysis.

## 1. The decision

Let $q_i(X)$ be m forecasts and r a fixed reference. Let $p$ be a vector of nonnegative weights summing to one. For an endpoint e write
$$
 g_e(p)=E[w_e(X,Y)(|r-Y|-|p^\top q-Y|)],\qquad w_e\ge0 .
$$
Use $w_0=1$ and $w_1=1_{\{Y\ge T\}}$ for overall and high gains. Both use the total record count in the denominator. Dividing the second by the high prevalence changes its units, but has no effect on the optimizer of the product below, provided prevalence is positive. The two concave gains can also be defined on different populations. We assume finite expectations.

Suppose we only have values $a_{e,s}$ on vectors $s$ from a finite set S containing the vertices of the simplex. They can be exact or lower bounds. Define
$$
 B_e(p)=\max_{\mu\ge0}\left\{\sum_{s\in S}\mu_s a_{e,s}:\sum_{s\in S}\mu_s s=p\right\}.
 \tag{1}
$$
The coefficients automatically sum to one. Each $B_e$ is a concave, piecewise-linear lower bound on $g_e$. This follows by mixing feasible distributions and by Jensen's inequality. It is the **best** such guarantee if the only information is concavity and those lower bounds. Indeed $B_e$ itself is consistent with the inequalities. If exact observations come from a concave function it also agrees at every observed point. Shared loss structure can warrant a tighter guarantee.

For nonnegative gains maximize
$$
 (A^2 B)^{1/3},\qquad
 A=\sum_s\mu_s a_{0,s},\quad B=\sum_s\nu_s a_{1,s},\quad
 \sum_s\mu_s s=\sum_s\nu_s s=p .
 \tag{2}
$$
Both distributions are nonnegative and normalized. With no strictly positive pair and the reference in the table at zero, use the reference as the fallback. At test time compute **only** $p^\top q(X)$. There is no random draw, split by the unknown label or access to another station. The old rule based only on individual gains is the vertex special case. Requiring $\mu=\nu$ gives a stronger control on the expanded menu. Both controls are nested, so neither can have a larger fitted objective under exact optimization of the same table. Neither comparison dictates test accuracy.

We mainly use the midpoint of every unordered pair, allowing self-pairs. The additional information per label is
$$
 J_{ij}=\tfrac12(|q_i-Y|+|q_j-Y|-|q_i+q_j-2Y|).
$$
This is zero for predictions on the same side of the label. Otherwise it equals the smaller absolute error. Thus the score of edge ij is the mean of the scores on its two vertices plus $E[w_e J_{ij}]$. In particular if every action is at or below T everywhere, the high edge gains are linear. In that case the ordinary maximizing decomposition works for both endpoints. A large high gain can coexist with **zero** benefit from two decompositions.

### When the second group is a subset

For exact compatible tables the low part $g_L=g_0-g_1$ is also concave. Then $B_L(p)+B_1(p)$ is a valid lower bound on ordinary gains, at least as good as $B_0(p)$. Use low and high decompositions and count the high gain in both coordinates. For lower bounds alone, subtracting two lower bounds is not valid. With different data weights on the two estimated endpoints this refinement may not even correspond to a nonnegative measure. The two variants must be distinguished.

## 2. Linear prices reduce to a cycle problem

Fix nonnegative prices $c_0,c_1$ and temporarily allow either sign on gains. Make two copies of each model. For every ordered pair ij, put an arc from $i_0$ to $j_1$ with weight $2c_0 a_{0,ij}$ and an arc from $i_1$ to $j_0$ with weight $2c_1 a_{1,ij}$. An undirected pair has both orientations. Self-pairs switch layers at the same index.

**Claim.** The maximum of $c_0 A+c_1 B$ equals the maximum directed cycle mean on these $2m$ vertices. In fact the entire attainable gain polygon is the convex hull of the gain pairs of simple alternating cycles.

**Proof.** For an unordered ordinary edge with mass $\mu_{ij}$ put $\mu_{ij}/4$ flow on each orientation from layer zero. A self-pair puts $\mu_{ii}/2$ on its single arc. Do the same for $\nu$ in the other direction. The total mass is one. Each vertex in either layer sends and receives $p_i/2$. Its total weighted flow value is the proposed linear objective, summing over vertices. Conversely, unit mass distributed uniformly on any alternating directed cycle has half its arcs in each layer. Count ordinary and high edges separately, giving each edge of its color equal mass, counting repeats. The two resulting barycenters agree because every visit to a model index contributes one incident edge of each color. The pair is feasible. Any nonnegative circulation decomposes by subtracting flow around simple cycles until no arcs remain. Normalizing each cycle by its length proves the claim. This argument includes cycles of length two, which give precisely the common pair points. $\square$

For a positive optimum in (2), the price ratio $c_1/c_0=A/(2B)$ supports the polygon by differentiation. One point or the segment between **at most two** simple cycles on that face suffices. Every simple cycle has at most $2m$ arcs. A verifier can bound a proposed solution by any supporting value at a positive price, even when the proposed solution is approximate. At ratio $\rho>0$, weighted arithmetic-geometric mean gives
$$
 (A^2B)^{1/3}\le (4/(27\rho))^{1/3}\max (A+\rho B).
$$
At its own tangent ratio this is tight for an optimal positive solution. For any vertex potentials $h_v$, the largest $w_{uv}+h_u-h_v$ over arcs also bounds the mean, since the potential differences telescope. This permits independent checking without a second optimization of the product.

### A long cycle can be necessary

For any even m at least four, color the edges of one cycle through all models alternately red and blue. Take one low row per red edge with mass two, one high row per blue edge with mass one, then normalize. On a row set the errors of the two endpoints to $+1,-1$, all other errors to zero. Every model has the same ordinary error and the same high error. Only the indicated pair receives a positive midpoint credit on a row. Thus ordinary maximizers use only red edges and high maximizers only blue edges. Uniform mass within each matching makes the two requirements feasible at once. Every model belongs to exactly one edge of each color, forcing adjacent edges to have the same mass and p to be uniform. Any positive prices require all m models. A fixed support limit would lose feasible optima.

## 3. A sharp price gap for absolute error

For any prices absorb them into nonnegative weights $w_0,w_1$. Let $W=w_0+w_1$, $D=\max q_i-\min q_i$, and let $s$ be the essential range width of $w_0/W$ on rows with $WD>0$. Take $s=0$ if none exist. Use all pairs including the diagonal and **true scores**. Write V for the best sum with separate decompositions and C for the best sum with one common decomposition. Gains may have either sign. The following bound also holds **at any fixed p**, with both optimizations restricted to that p.
$$
 0\le V-C\le \frac{s}{6}E[WD].
 \tag{3}
$$
The constant cannot be improved, even with four models. For the ordinary and high price $\rho$ this gives a factor $\rho/(6(1+\rho))$ on $E[(1+\rho 1_{\{Y\ge T\}})D]$ when both groups occur with nonzero range. The result addresses the high endpoint's overlap with the ordinary endpoint. It applies also to exact integration over fitted nonnegative measures. It does not guarantee a lower error by that amount.

**Proof for range one.** Fix p and a maximizing pair of decompositions. Orient each of the two random edges uniformly. Each endpoint has marginal p. Join the two edges at an index drawn from that marginal to obtain a random path $I,J,K$. Formally, given J take the conditional laws of the other two endpoints independently, so the two original edge distributions are preserved. The outer edge $I,K$ also has barycenter p. Work at one record and write $a,b,c$ for the errors of those three predictions, with common marginal law. Use $j(a,b)=(|a|+|b|-|a+b|)/2$.

We first establish
$$
 2E_* j(a,b)-E_* j(b,c)-E_* j(a,c)\le D/2 ,
 \tag{4}
$$
where $E_*$ averages the path only. Indeed, twice the left side is
$E_*[|b+c|+|a+c|-2|a+b|]$. The sum of the first two absolute values is $\max(|b-a|,|a+b+2c|)$, bounded by $D+|a+b|+(2|c|-D)_+$. In expectation the last term equals $E_*(2|a|-D)_+\le E_*|a+b|$, by $2|a|\le |a-b|+|a+b|$. The reversed path gives the same result for the second edge.

The pure part of every value is constant at p. Let S be the total weighted midpoint credits of the two chosen decompositions on their respective endpoints and R the credits with them swapped. One common distribution, obtained by tossing a fair coin between the two, has credit $(S+R)/2$. Another, using the outer edge, has credit at least $2S-R-E[WD]/2$ by (4). Thus the gap is at most the smaller of $(S-R)/2$ and $E[WD]/2-(S-R)$. The largest possible such minimum is $E[WD]/6$.

**General weights.** Let the minimum and maximum shares be $\alpha,\beta$. For the part with constant shares $\alpha$ and $1-\beta$, the two decompositions cannot improve on the common maximum with total weight $(1-s)W$. The residual weights are both nonnegative and sum to $sW$. Apply the previous result to that part. The two common optimum values sum to C because each is a scalar multiple of the same objective. Rows of zero diameter have zero credit and do not affect the argument. Maximizing over p gives the unrestricted bound.

**Attainment.** Give three rows equal total weight W after pricing. Use label-relative forecasts
$$
 (+1,+1,-1,-1),\quad (+1,-1,+1,-1),\quad (+1,-1,-1,+1).
$$
Assign endpoint-zero share $\beta$ to the first two rows and $\alpha$ to the third. Use a menu member as reference. Each nontrivial pair cancels on exactly two rows and fails on the third. A common rule gains at most $2/3$. The uniform p uses edges 14 and 23 in equal shares for the first endpoint, and 12 and 34 for the second. It gains $(2\beta+(1-\beta)+(1-\alpha))/3=(2+s)/3$. As $E[WD]=2$, equality holds. The ordinary plus high specialization is obtained by using low rows of mass one each and a high row of mass $1/(1+\rho)$ before normalization.

## 4. Strict improvement where every common two-model lottery fails

Use the three patterns just given, with labels 1, 1 and 3, masses $0.4,0.4,0.2$, and threshold 2. Split each row into two halves, one with the indicated errors and one with all four signs reversed. Add a reference action with fixed errors $0,9/16,1/8$ on the three types in both halves. Its ordinary and unconditioned high errors are $1/4$ and $1/40$.

* Any pair of non-reference actions at **any proportion** agrees in sign on at least one type. Its sum of ordinary and high errors is at least $0.4$, above $0.275$ for the reference.
* A blend with fraction t of a non-reference action and $1-t$ reference has ordinary error at least $0.4t+(1-t)/4$. The first type contributes $0.4t$ and averaging opposite signs on the other types preserves at least the reference contribution times $1-t$. The high error is at least $(1-t)/40$.
* Thus no common lottery over any such blends has nonnegative ordinary gain and positive high gain. This statement concerns the **lottery scores**. Giving credit for the error of the final dense average would use additional information.
* The two matchings in section 3 give one p with certified errors $0.2$ and zero. Both gains are positive. Its actual errors are zero on both endpoints.

## 5. What the estimate can warrant

For example, take n independent validation groups with equal group weights, fixed forecast rules and group-level gains individually in $[-b_e,b_e]$. With probability at least $1-\delta$ all empirical entries differ from their population values by at most
$$
 b_e\sqrt{2\log(4|S|/\delta)/n}.
$$
Apply Hoeffding and a union bound over the two endpoints and all entries. Any chosen decomposition inherits its coordinate's simultaneous bound with no additional term for the data-dependent choice of p, by normalization. Entry-specific simultaneous radii can be subtracted before solving. A direct method optimizing an infinite class also has available generalization theory. There is no claim of statistical superiority. The earthquake application has fitted nuisance functions, unequal group sizes, repeated uses of outcomes and possible dependent sequences. The elementary bound does not validate those comparisons. On a new record the deployed predictor has the risk of a **deterministic average**, which can beat either certified value.

## 6. Precedents and scope of novelty

Ensemble diversity and second-order analysis are established. [Wood et al.](https://www.jmlr.org/papers/v24/23-0041.html) develop diversity decompositions across losses. [Masegosa et al.](https://arxiv.org/abs/2007.13532) use joint classifier errors in a majority-vote bound. [Lecué and Rigollet](https://arxiv.org/abs/1301.6080) treat aggregation with strongly convex Lipschitz losses. Absolute loss has a different geometry. The concave closure in (1) is standard, as in [these notes](https://theory.stanford.edu/~jvondrak/CS369P/lec17.pdf). Mean-preserving decomposition is also fundamental in [Bayesian persuasion](https://web.stanford.edu/~gentzkow/research/BayesianPersuasion.pdf). [Karp](https://doi.org/10.1016/0012-365X(78)90011-0) gives a cycle-mean algorithm. [Chaturvedi and McConnell](https://www.cs.colostate.edu/~rmm/minCycleMean.pdf) point out a pitfall in recovering a witnessing cycle. We use the circulation interpretation and independently check supporting values.

The candidates for a contribution are the decision with a common vector of weights across endpoint-specific decompositions, its cycle solution for midpoint tables, the sharp range-sensitive gap (3), and the strict positive-gain example for the paired absolute-error problem. Each needs comparison with other literature and independent review. A gain over the old vertex rule alone does not isolate the new idea. The key control is **one distribution on all the same pairs**.
