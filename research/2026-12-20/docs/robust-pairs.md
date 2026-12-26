# When does uncertainty in a score make calibration harder?

Take three records with input ranges $[-1,1]$, $[1,3]$ and $[3,5]$, and target values $0,2,4$. Require a single nondecreasing recalibration whose output changes by at most the change in its input. Evaluate the worst absolute error within each range. The first two records can be indistinguishable, so their errors sum to at least 2. The last two have the same problem. Even the first and last have to share at least 2 units of error, because at inputs 1 and 3 the prediction can differ by at most 2.

A disjoint pairing can certify a total error of 2. Using half of each of the three pairs certifies **3**. This is exact. The identity map incurs one unit at each record. With precise input values the usual integral pairing argument works. With ranges it can fail, even if all ranges have the same width on a line.

This note gives a proposed sharp formula for the failure, as well as a way to recover every attainable joint accuracy budget. It is a finite-data result. The uncertainty here is in the input to a correction, not in when a wave arrives or how a rupture evolves. Applying the result to physical or numerical uncertainty requires a justified input set.

[Protocol](protocol-119.md) · [Oracle](../experiments/robust_pairs.py) · [Independent checks](../experiments/robust_checks.py) · [Tests](../tests/test_robust_pairs.py)

## 1. From uncertain inputs to an exact error set

Let $d$ be a finite nonnegative cost on a domain, with zero diagonal and $d(x,z)\le d(x,y)+d(y,z)$. It may be asymmetric and distinct points may have zero cost. A prediction rule is admissible if

$$
f(x)-f(z)\le d(x,z)\quad\text{for every } x,z.
$$

For coordinatewise nondecreasing, $K$-Lipschitz rules on $\mathbb R^p$ in the maximum norm, take $d(x,z)=K\max(0,\max_j(x_j-z_j))$. Indeed, pass through the coordinatewise minimum of the inputs to get the inequality. Conversely the inequalities give monotonicity and Lipschitz continuity. Symmetric costs can instead model stability alone.

On each nonempty input set $S_i$ with fixed response $y_i$, demand $|f(x)-y_i|\le e_i$ for **all** $x\in S_i$. We can also require $l_i\le f(x)\le u_i$. Define

$$
D_{ij}=\inf_{x\in S_i,z\in S_j} d(x,z).
$$

For boxes with corners $L_i,U_i$ under the directed cost above, $D_{ij}=d(L_i,U_j)$. This step loses the triangle inequality in general. For example, the middle interval in the opening example can meet two other intervals at different points.

**Proposition.** The bands alone are possible exactly when $l_i-u_j\le D_{ij}$ for all ordered pairs. Subject to this condition define

$$
m_i=\max\{0,\ y_i-\min_j(u_j+D_{ij}),\ \max_j(l_j-D_{ji})-y_i\}.
$$

Take $m=0$ in the absence of bands. Define the symmetric nonnegative edge gain

$$
W_{ij}=\max(0,\ y_i-y_j-D_{ij}-m_i-m_j,\ y_j-y_i-D_{ji}-m_i-m_j).
$$

The upper set of robust errors is precisely the set of $e=m+s$ such that $s_i\ge0$ and $s_i+s_j\ge W_{ij}$ for every pair. In particular the bounds concern all rows simultaneously. We do not assume the worst error occurs at an input common to multiple rows.

**Proof.** Write $a_i=\max(l_i,y_i-e_i)$ and $b_i=\min(u_i,y_i+e_i)$. Any rule requires $a_i-b_j\le D_{ij}$. Expanding the four inequalities gives the stated conditions. Conversely, the two maps

$$
f_-(z)=\max_i\{a_i-\inf_{x\in S_i} d(x,z)\},\qquad
f_+(z)=\min_i\{b_i+\inf_{x\in S_i} d(z,x)\}
$$

each obey the directed inequalities by the triangle inequality on the **original** domain. They satisfy all the intervals. Every other feasible rule is bracketed by these two everywhere. Thus either envelope, or any fixed convex combination, gives an admissible prediction, including at points outside the sample. ∎

## 2. Simultaneous budgets and a witness of impossibility

Let $A$ have any finite collection of nonnegative, nonzero rows and let $b$ be their respective allowances. Rows could measure all-record, high-label and below-cutoff MAE, give every event one vote, enforce a cap on each high-label error, or represent allowable shifts in a discrete test distribution. For an empirical CVaR bound on **absolute errors**, insert all the vertices of its usual capped probability simplex as rows. A different bound can be assigned to each reference and criterion. Separate fitting strata correspond to removing edges and band comparisons across strata.

The smallest possible maximum excess of these risks is

$$
\begin{aligned}
V&=\min_{s\ge0,\ s_i+s_j\ge W_{ij}}\,\max_c (A(m+s)-b)_c\\
 &=\max_{\lambda\ge0,\,\sum_c\lambda_c=1,\ \pi\ge0}
 \left\{\sum_{i<j}\pi_{ij}W_{ij}+\lambda^\top(Am-b):
 \sum_{j\ne i}\pi_{\{i,j\}}\le (A^\top\lambda)_i\right\}.
\end{aligned}
$$

This is LP duality applied to the previous proposition. The primal is feasible and bounded below for compatible bands. The dual takes a mixture of criteria and spends each row's resulting mass at most once. It can split the mass among multiple edges. A single feasible positive dual witness rules out simultaneous attainment for **every** admissible calibration. An upper witness is an actual prediction rule. If $V=0$, separate checks are needed for a strict improvement on a designated criterion.

The same calculation gives a minimum stability cost. For instance, without bands let $D=K D^0$. Give both directed versions of each edge their own nonnegative mass, with each incidence charged against its row's capacity. Then $Ae\le b$ is feasible exactly when every such mixture and edge assignment satisfies

$$
\sum_{ij}\pi_{ij}(y_i-y_j)-\lambda^\top b
\le K\sum_{ij}\pi_{ij}D^0_{ij}.
$$

For nonnegative $b$ the sharp required $K$ is the positive part of the supremum of the resulting ratios over positive denominators. Take zero if this set is empty. A positive left side at zero denominator rules out every finite $K$. This formulation includes equal scores that disagree on their targets and pairs whose order is already wrong. It follows from the same dual because a maximizer spends no mass on nonpositive gains and can use the better orientation of any pair.

## 3. The exact price of restricting pairs to integral assignments

This result is about one weighted sum of errors with **integer** capacities $c_i\ge0$ and $N=\sum_i c_i>0$. Unit capacity means disjoint pairs of records. Higher integer weights mean that many copies, with any two copies eligible to pair. No bands are needed for the equality below. Let $F$ be the best fractional pairing and $I$ the best integral pairing, both with edge weights $W$ and vertex capacities $c$. Define

$$
\delta(D)=\max_{i,j,k}(D_{ik}-D_{ij}-D_{jk})_+ .
$$

**Proposed sharp characterization.** For any fixed finite nonnegative directed array with zero diagonal, allowing arbitrary real responses and all such integer capacities including zeros,

$$
\sup_{y,c}\frac{F-I}{N}=\frac{\delta(D)}{6}.
$$

In particular integral pairings always suffice exactly when the triangle inequalities hold. If the defect is positive then the largest ratio $F/I$ over cases with $I>0$ is $3/2$. The additive upper bound remains true with compatible output bands. The lower construction is for unconstrained outputs. If the input sets have directed diameter at most $h$, the normalized gap is at most $h/6$. For equal-radius intervals of radius $\rho$ on a line under the monotone cost, the bound $K\rho/3$ is attainable.

**Proof.** Replace capacity $c_i$ by that many unit copies. Integer pairings lift by assigning distinct copies. Fractional ones lift by splitting each edge equally over its pairs of copies. The converse sums the copies. No gain accrues to an edge within a set of copies. The distance array on copies has defect at most $\delta(D)$.

For completeness, a fractional optimum on unit vertices can be chosen as disjoint unit edges and half-weight odd cycles. Form a symmetric matrix of the fractional edge masses and fill the diagonal with unused capacity. The resulting doubly stochastic matrix decomposes into permutations. At least one permutation earns at least the same value at half the sum of its directed edge rewards. Symmetrizing that permutation gives a feasible fractional matching, so it is optimal. Even cycles can be replaced by the better alternating integral pairing. Fixed points can be discarded. Any cycle with a zero-weight edge can be cut there and rounded as a path without loss.

Orient the remaining edges from higher to lower label. In each odd cycle some two adjacent edges form a directed path $i\to j\to k$, since sources and sinks cannot alternate around an odd cycle. The shortcut satisfies

$$
W_{ik}\ge W_{ij}+W_{jk}-\delta(D)+2m_j.
$$

Replace those two half-edges by the shortcut at mass one half. The loss is at most $\delta(D)/2$. This leaves an even cycle which rounds without further loss. For a triangle the two copies of the shortcut combine into one full edge. At most $N/3$ odd cycles need repair. Independently, the average of the odd cycle's maximum-cardinality matchings retains at least $2/3$ of the fractional value, yielding the ratio bound.

To see sharpness, take the three indices attaining a positive defect $\delta$. Give only these three unit weight. Set $y_k=0$, $y_j=D_{jk}+\delta$ and $y_i=y_j+D_{ij}+\delta$. Then all three gains are exactly $\delta$. Thus $F=3\delta/2$, $I=\delta$ and $N=3$. If $\delta=0$ the upper bound already forces equality. Finally one can join the near-minimizers for $D_{ij}$ and $D_{jk}$ by a move within $S_j$ of cost at most $h$. Taking the approximation error to zero bounds $\delta$ by $h$. The opening example attains the bound for $\rho=K=1$. Rescaling the inputs by $\rho$ and the labels by $K\rho$ gives the general construction. ∎

The order of the quantifiers matters. A positive defect says that **some** labels and capacities require fractional pairing. It does not establish a gap on a given catalogue. Group prices are frequently nonintegral. Changing the scale at which rational weights become integer can change the comparison to integral pairings. The optimal fractional value has no such ambiguity.

## 4. Checks

* The [exhaustive check](../results/robust_pairs/triples.csv) covers 729 three-vertex arrays with costs in $\{0,1,2\}$ and 81 label vectors per array. All 281 arrays with zero defect had ratio one on cases with a positive integer optimum. Every one of the 305 with defect one and the 143 with defect two attained both sharp bounds. Tests also replicate the interval construction on one to five disjoint triples.
* In [1,000 larger random checks](../results/robust_pairs/pairs.csv) a maximum assignment on the copied vertices agreed with the risk LP, and a separate subset recursion solved the integral problem. The generated capacities have up to ten units. Although 954 arrays had positive defect, only 16 random label and capacity choices actually had a pairing gap. The constructed witnesses attained both sharp bounds on every array with positive defect.
* For [240 sets of boxes](../results/robust_pairs/boxes.csv) we used one or two dimensions, one to four overlapping risks and optional output bands. A direct oracle placed explicit predictions at every corner. We checked the projected LP, the separate dual and the two extending functions plus an interior mixture. All objectives agreed to within $2\times10^{-14}$. Seventeen examples used a dual mixture with at least two active criteria.

Run `python -m experiments.robust_checks` to reproduce the three tables. The pair oracle is quadratic in memory and the direct corner construction is for small verification problems. A scalable method needs additional structure.
## 5. What is already known?

[Asymmetric Lipschitz extension](https://ictp.acad.ro/jnaat/journal/article/view/2001-vol30-no1-art8/1581) and [order-preserving extension](https://arxiv.org/abs/2305.00511) cover the central envelope construction. [Awasthi and colleagues](https://cs-people.bu.edu/sofya/pubs/hypergrid-lipschitz-test-writeup.pdf), the [STOC study of real-valued property testing](https://gyaroslavtsev.github.io/files/stoc14-bry.pdf) and [bounded derivative testing](https://arxiv.org/abs/1404.5545) are especially close. Matching and the triangle inequality already explain the scalar loss on point inputs. [Half matchings in weighted graphs](https://durham-repository.worktribe.com/OutputFile/1524835) and the ratio of 3/2 for the ordinary fractional relaxation are classical. The derivation above includes the rounding argument so that the role of the directed costs is explicit.

[Adversarial binary classification](https://proceedings.neurips.cc/paper/2019/hash/02bf86214e264535e3412283e817deaa-Abstract.html), [conflict hypergraphs](https://proceedings.neurips.cc/paper_files/paper/2023/hash/9b867f0e56c4c085ef1cfdad691db5f6-Abstract-Conference.html) and [multiclass transport](https://www.jmlr.org/papers/v25/24-0268.html) give other exact or relaxed conflict formulations. [Fair regression with group loss constraints](https://proceedings.mlr.press/v97/agarwal19d.html) is direct prior work for mixing risks. The adversary considered here selects a possible input independently inside each record's set. A shared transport budget or a common perturbation imposed on all records requires a different analysis.

The proposed contribution is narrow. It links the loss of integral pairing under **uncertain inputs** to the **exact worst normalized additive gap for each directed array**, identifies the converse and provides the whole family of overlapping calibration budgets in the same representation. I found no identical result in the sources checked. That is a priority hypothesis subject to specialist review. The small optimizers themselves are standard LP and assignment routines.
