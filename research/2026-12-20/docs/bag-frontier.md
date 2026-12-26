# Using a later forecast to train an earlier decision

[Question](protocol-126.md) · [Solver](../experiments/bag_frontier.py) · [Independent programs](../experiments/bag_checks.py) · [Earthquake design](protocol-127.md) · [Fitted rule](../experiments/bag_policy.py)

Suppose two records have the same proposed improvement of half a magnitude. One has a good reason to move, and the other would be overestimated. At one second, the learner may have evidence about their order. A second model at five seconds may distinguish the records more reliably. Can it help train a one-second rule without becoming part of the one-second forecast?

We use that later information to specify **which training observations can trade their evidence about the quality of a correction**. We keep the measured label on part of the training mass. On the rest, only the weighted distribution of how far it was useful to move, and which outcomes were large, is trusted within each group. Choose one table of corrections to work under every such matching. A finer grouping can improve what is guaranteed on the training law. Whether the grouping transfers is a testable hypothesis.

The main mathematical result below separates optimizing a forecast from reducing the problem to ordinary supervision. There is a tractable solution for each price on high-label improvement. Sometimes no single assignment of outcomes can express the robust objective for all forecasts. Even computing the best uniform approximation by such an assignment contains a maximum cut problem. These are proposed results. The underlying rearrangement, discrete optimization and relative improvement principles are established.

## 1. Change the unit being matched

Let r be a reference, u an endpoint and T a high-label cutoff. Require $r\le u\le\max(r,T)$. A prediction cell i, available when the forecast is issued, chooses a fraction $0\le g_i\le1$. We impose $g_i\le g_j$ on specified order edges $i\to j$. Give a record of weight w and label y the prediction $q=r+d g_i$ where $d=u-r$. Rows with $d=0$ make no difference to the comparison and are dropped from fitting. On the rest write

$$
m=wd,\qquad b=\min(1,\max(0,(y-r)/d)),\qquad h=1\{y\ge T\}.
$$

Then $h=1$ implies $b=1$. The converse need not hold. For **every** action,

$$
w(|r-y|-|q-y|)=m(b-|g_i-b|),\qquad
wh(|r-y|-|q-y|)=mhg_i.
$$

To verify this, first clip y to the segment. Its distance to the segment is the same additive term in both errors, so cancels. The second equality follows because a move on a high label cannot overshoot. Weighting the records by w alone would give the wrong matching problem when the opportunity lengths differ.

The high-label objective is a **saving in the numerator**. At a fixed underlying population this gives exactly the same ordering as high-label MAE. After moving normalized marks between records we preserve their movement-weighted mass, not necessarily their original recording count. The theory makes no assertion that an artificial coupling corresponds to a physically possible catalogue. It is a stress test on normalized losses.

A training-only group e reveals the mass of each prediction cell and the joint distribution of $(b,h)$, with both measured in m. Allow every coupling of the two marginals inside the group. Fractions of mass can be split. A paired portion can stay exact, either as singleton groups or by replacing only a fraction $\eta$ of each row. Let G and H be the smallest ordinary and high savings over these assignments, divided by the total mass. This normalization is fixed. It changes neither the sign nor the ordering of a gain.

## 2. A single bad assignment for each fixed forecast

In this section normalize total mass to one. For every level $z\in(0,1]$, put $S_z=\{i:g_i\ge z\}$. These are upper sets. If i belongs to the set then every j above i belongs as well. Write $m_e(S)$ for the mass of the cells S in group e, $L_e(z)$ for the mass of responses $b<z$ and $N_e$ for the mass with $h=0$. Define

$$
A_z(S)=\sum_e[2(m_e(S)-L_e(z))_+-m_e(S)],\qquad
B(S)=\sum_e(m_e(S)-N_e)_+.
$$

**Result.** For every admissible g, both minima are attained by the same assignment and

$$
G(g)=\int_0^1 A_z(S_z)\,dz,\qquad H(g)=\int_0^1 B(S_z)\,dz.
$$

Indeed $b-|g-b|=2\min(b,g)-g$. At each threshold at least $(m_e(S)-L_e(z))_+$ mass in S must have $b\ge z$. The analogous minimum high mass is $(m_e(S)-N_e)_+$. Match the smallest actions with the largest b, breaking ties at $b=1$ by putting the high labels first. This fills both lower bounds simultaneously at every threshold, including with atoms. Equivalently, lay the weighted rows out on one line in increasing order of action and the weighted responses on a second line in reverse lexicographic order of $(b,h)$. Align the two lines. The integrals now follow by slicing at z. Pairing a fixed portion adds its ordinary linear-in-set terms to the integrands. In particular the worst weighted sum is exactly $G+\lambda H$ for every nonnegative price $\lambda$.

**What does a training-only split buy?** For one split of a group, at a fixed S and z define $a_j=m_j(S)-L_j(z)$ for each child. The increment in A is

$$
2\left[\sum_j(a_j)_+-(\sum_j a_j)_+\right]= \sum_j |a_j|-|\sum_j a_j|.
$$

For B use $N_j$ in place of $L_j(z)$ and divide by two. This proves nonnegative gain from refining the grouping on any fixed policy. It is positive precisely when strictly positive and negative imbalances occur across children at thresholds of positive measure. Merely distinguishing more examples is insufficient. Two different partitions need not dominate each other. In particular, grouping by one second and grouping by five seconds need not be nested.
## 3. Recover an optimal table by threshold decisions

At fixed nonnegative price $\lambda$, maximize $A_z(S)+\lambda B(S)$ over upper sets. The score is supermodular. Each positive part is a convex function of the sum of nonnegative weights in S, so the gain from adding an element increases as the surrounding set grows. The other terms are additive on sets. Both largest and smallest maximizing upper sets exist because the union and intersection of maximizers are maximizers.

As z increases, $L_e(z)$ increases. The gain from expanding any upper set consequently decreases. As $\lambda$ increases the gain from expanding increases, since B is increasing. A direct argument gives the nesting. Call the scores before and after an increase in incentives F and J. For maximizers S of F and R of J,

$$
J(S\cup R)-J(R)\ \ge\ F(S\cup R)-F(R)\ \ge\ F(S)-F(S\cap R)\ \ge\ 0.
$$

Thus $S\cup R$ is also optimal for J, and $S\cap R$ is optimal for F. Taking largest optimizers throughout, or smallest throughout, proves nesting. Ignore values on a finite set of boundary levels, which have zero effect on the integrals. The chosen upper sets shrink with z and expand with price. Taking the length of the levels in which a cell is active gives an admissible optimal table, attaining the integral of the per-threshold maxima. Any other optimal table must maximize at almost every threshold, so these extremal tables really are the coordinatewise extremes.

### Computation

For a general finite diagram, the positive part $(m_e(S)-L)_+$ is the maximum over a binary switch a of $a(m_e(S)-L)$. Introduce one switch per group for ordinary gain and one for high gain. Write x for cell membership. For the term with positive multiplier c introduce a source arc of capacity $c(m_e(\mathrm{all})-L)$ to the switch and arcs from the switch to cells of capacity $c\,m_e(i)$. If source-side membership means one, the cut cost for these arcs is the source capacity minus $ca(m_e(S)-L)$. Use $(c,L)=(2,L_e(z))$ or $(\lambda,N_e)$. Charge $m(i)$ from each cell to the sink and enforce upper sets with order arcs costing more than the sum of finite capacities. This gives a minimum cut. One solve for each interval between successive response values suffices at a fixed price. The construction makes no claim about the number of changes in a general two-parameter network.

For the earthquake experiment the order consists of three chains of length four. Each has five possible upper sets, so only $5^3=125$ sets need to be compared. The code evaluates the threshold scores by cumulative weighted counts at the exact observed response knots. It checks that the integrated score of the selected monotone table reaches the computed upper value. An exhaustive upper-set enumeration is only practical for small orders.

### Select one forecast without choosing a tail price

Both gains are concave in g, being minima of concave gains. For positive $G_*=\max_gG(g)$ and $H_*=H(\mathbf 1)$ choose a table maximizing $\min(G/G_*,H/H_*)$. For any weight $a\in[0,1]$ the best weighted sum of the two normalized coordinates with weights $a,1-a$ is an upper bound. At weight one start with an ordinary optimum. At weight zero use the full move. These points straddle equality between the normalized gains. Interpolating the tables until the chord between their gain pairs reaches equality gives a lower witness by concavity. A supporting direction perpendicular to this chord produces an upper witness and, if necessary, a new point to replace the endpoint on its side of the diagonal. Repeating gives a checked bracket. Each endpoint is evaluated using the original threshold integrals. The same construction can intersect a vertical ordinary-gain constraint with the frontier.

For zero or numerically unresolved ordinary gain the code keeps the reference. With positive ordinary potential but no resolved high opportunity it returns an ordinary optimum. Such fits carry a vacuous ratio interval. A table with a good calibration ratio need not improve ordinary MAE elsewhere. Relative improvement as a balancing criterion has prior art.
## 4. When does one fixed assignment suffice?

The coupling in Section 2 can depend on the policy. To replace the robust objective with ordinary paired supervision for **all** policies we need one coupling for every choice of g. Here is an exact finite test. Define a function F on the upper sets to be modular if

$$
F(U\cup V)+F(U\cap V)-F(U)-F(V)=0\qquad\text{for every pair of upper sets }U,V.
$$

**Characterization.** One fixed coupling attains both worst gains for every monotone g if and only if B and every $A_z$ between successive distinct response levels are modular. It is enough to check the score functions after summation over groups. A positive paired portion does not change the test on the uncertain mass.

*Necessity.* For H, take indicator policies of upper sets. A fixed assignment gives an additive mass on the selected cells. For the ordinary part take policies with one level a off an upper set and a higher level c on it, where $(a,c)$ is one of the response intervals. Subtract the gain at the constant policy a and divide by $c-a$. This isolates $A_z$ on that interval. It too must be additive on upper sets. All group defects have the same nonnegative sign, so zero aggregate defect implies zero in each group.

*Sufficiency.* In each group, linearly extend the partial order and arrange the responses from highest to lowest, high marks first, along cells from lowest to highest in that extension. Equalities in a directed cycle can be collapsed. This fixed assignment simultaneously attains all the lower bounds for the chain of upper sets given by the successive suffixes. Both the proposed assignment and the target score functions are modular by hypothesis. Two modular functions on the upper sets agreeing on a maximal chain agree everywhere. To see this, add cells to build any upper set in reverse extension order. The marginal contribution of a new cell is the same as along the original chain. Its predecessors in the construction may be fewer, but the two backgrounds are nested and both permit the addition. Applying modularity to the larger background and the smaller one with the cell added proves equality. Summing gives the desired result.

This gives a short diagnostic beyond the special case of a chain. For a single group and threshold put $x=m_e(U\cap V)$, $a=m_e(U\setminus V)$ and $b'=m_e(V\setminus U)$. The modular defect of $(m_e(S)-L)_+$ is

$$
(x+a+b'-L)_++(x-L)_+-(x+a-L)_+-(x+b'-L)_+.
$$

This is positive precisely when both exclusive masses are positive and $x<L<x+a+b'$. Thus an unordered pair alone does not force a problem. The available response split must fall inside the relevant mass interval. If that happens, even an unrestricted additive per-cell objective cannot reproduce that part of the robust loss for every policy.

## 5. A complexity gap

Consider just high-label saving. Over all admissible *fixed* couplings C, ask for the smallest possible worst overstatement

$$
D=\min_C\max_g [H_C(g)-H(g)].
$$

The maximization for this discrepancy can use indicator policies. The difference for any fractional g is the integral of the differences on its upper sets. This observation does not make the task easy.

Take any undirected graph with positive edge weights $w_e$. The cells are its vertices, with no order restrictions. For every edge make a training group with weight $w_e$ at each endpoint and two responses of weight $w_e$ each, one $(1,1)$ and one $(0,0)$. Use full uncertainty and temporarily retain the unnormalized masses. A fixed coupling allocates the high mass between the endpoints. For a set S, only cut edges cause overstatement, and each contributes the high mass assigned to its endpoint inside S. Across S and its complement these discrepancies sum to the cut weight. Every coupling therefore has maximum discrepancy at least half the maximum cut. Splitting every edge equally attains this bound for every cut.

Consequently D in the normalized units is **maximum cut weight divided by four times total edge weight**. The ordinary-gain discrepancy is twice the high discrepancy in this binary construction. Exact evaluation of the best uniform error thus contains weighted Max-Cut, even though learning the robust rule at any fixed price uses a minimum cut. This reduction concerns computing the **value**. In this special family the optimizing coupling itself is easy to exhibit. It does not imply that fitting ordinary supervised models is hard, or that the optimum for a particular price cannot have a supporting fixed law.

## Checks and relation to previous work

[180 small orders](../results/bag_checks/orders.csv) covered 2,246 within-group assignments counted across problems, including weighted records, tied responses, anchored portions and zero gains. We evaluated eight policies per problem against direct matching, compared price optima with 900 independent linear programs and checked the ratio optimum on 149 nondegenerate cases. The largest recorded numerical discrepancy was below $1.4\times10^{-15}$. The fixed-supervision test failed for 87 of the 180 examples. A linear program over mixtures of actual assignment matrices agreed on all 180. That program measures violations on the necessary test policies from Section 4. Its value diagnoses exact representation and is not in general the full uniform approximation error. The separate [180 graph checks](../results/bag_checks/graphs.csv) agreed with the cut formula.

The argument uses the classical two-variable [extremal dependence bounds](https://arxiv.org/abs/1512.03232), [continuous submodular optimization](https://arxiv.org/abs/1511.00394) and ideas related to [isotonic distributional regression](https://arxiv.org/abs/1909.03725). [Unlinked monotone regression](https://www.jmlr.org/papers/v22/20-689.html) deals with lost correspondences under a statistical model. [Adversarial label learning](https://www.jmlr.org/beta/papers/v22/20-537.html) uses weak supervision constraints. [Time-series privileged information](https://arxiv.org/abs/2110.14993) and [distillation theory](https://proceedings.mlr.press/v139/menon21a.html) predate using future features in training. [Maximin Relative Improvement](https://proceedings.mlr.press/v306/han26a.html) already motivates normalization by attainable gain. We would seek independent scrutiny of the specific combination of opportunity-weighted incomplete matching, the simultaneous representation criterion and the tractability distinction before claiming priority.
