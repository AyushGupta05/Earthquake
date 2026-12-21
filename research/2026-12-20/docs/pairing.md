# Two pieces of evidence from crossed groups

[Question](protocol-134.md) · [Solver](../experiments/pair_bounds.py) · [Independent transport check](../experiments/pair_checks.py) · [All 490 comparisons](../results/pair_checks/bounds.csv) · [Decision protocol](protocol-135.md)

Suppose a training record supports moving a forecast toward a specialist. A second record can repeat the same earthquake sequence, the same recording site or both. Removing every pair with a repeated source can discard whole earthquakes and distort the weights. We ask how far agreement can vary if **each draw must preserve the original evidence distribution**, while every source repeats as little as possible.

The useful mathematical result is a small optimization for the sharp agreement interval and a closed-form rule for the worst regret over that interval. Both results concern a specified distribution of calibration evidence. Neither implies that actual errors on unseen earthquakes go down.

## 1. What counts as evidence?

For a calibration observation $y$ above or at the large-label cutoff, write $p$ for the median of the equal probability pool and $e$ for the median of the equivariant distance head. Let

$$
D=|e-p|,\qquad L=\tfrac12(D+|p-y|-|e-y|).
$$

The triangle inequality gives $0\le L\le D$. Most directly, $L$ is the length of the part of the segment from $p$ to $e$ on which moving decreases absolute error. Beyond the label the error increases again. Multiply $L$ and $D-L$ by the original design weight, sum over the three deadlines and aggregate at the same sequence and site. Divide by total weighted length. The two colors at cell $ij$ have nonnegative masses $G_{ij}$ (useful) and $B_{ij}$ (harmful). Write $h=\sum G_{ij}$ and $\sum B_{ij}=1-h$. With no movement P58 and P135 use the anchor. The fixed endpoint controls remain available.

Two draws have this same distribution, including both their identities and colors. Without loss, randomize their order. Write $c=P(GB)=P(BG)$. Then $P(GG)=h-c$ and $P(BB)=1-h-c$. Independent draws give $c=h(1-h)$. Without any restrictions on repeated sources the sharp interval is $[0,\min(h,1-h)]$, since one can draw the two colors first and then sample identities conditional on each color.

## 2. Least possible repetition at every vertex

For a row or column of total mass $m$, the probability both draws belong to it is at least $(2m-1)_+$ by the union bound. **All these bounds are attainable at once.** Put twice the distribution on the edges of a bipartite flow network with source, rows, columns and sink. Colors are parallel edges. Prescribe flow value two. At every row and column require throughput between $\lfloor2m\rfloor$ and $\lceil2m\rceil$. Give the internal edges integer capacity two. The stated fractional flow is feasible. Integral network flow polytopes express it as a convex combination of integral flows. Sample one such flow and randomly order its two edge copies. Each draw has the required marginal. At mass at most one half, at most one copy is present. At mass greater than one half at least one is present, so the probability of two is exactly $2m-1$.

The same proof works for $k$ draws with value $k$ and adjacent integer bounds on $km$. It minimizes every convex function of the count at each vertex separately. It also works for **two nested group hierarchies**. Replace row supply and column demand arcs by trees with these bounds along all branches. A third unrestricted grouping breaks the argument. Give equal mass to 000, 011, 101 and 110. All three coordinates are balanced. A second draw with no repeated coordinate would have to be the bitwise complement, which is absent.

### Compress the support

For an axis with no mass above one half, prohibit equal categories. Otherwise give its unique heavy category a wildcard and merge all other categories into **one** forbidden class. Every allowed pair contains the heavy category, which is exactly the equality condition for its bound. This also rules out all lighter collisions. A wildcard may match itself. Aggregate the cells after this compression. An admissible law on compressed cells lifts by drawing the original identity conditional on the compressed cell and color, preserving every required marginal.

For a nested axis, one may analogously take the deepest group of mass greater than one half, counting the root. The heavy groups form a chain. Forbid matching within its complement and within each of its maximal light children. Any remaining ungrouped mass inside it is a wildcard. Every pair then hits the deepest heavy group and therefore all its ancestors. Every light group lies in a forbidden part. Refining a hierarchy by adding new singleton groups changes the constraints if those groups were previously absent.

## 3. A sharp linear program

Use compressed cells $e=(i,j)$. A vertex below means a non-wildcard row or column. For a proposed $c$, choose vectors $R,S$ of masses devoted to mixed pairs subject to

$$
0\le R\le G,\qquad 0\le S\le B,\qquad
\sum_e R_e=\sum_e S_e=c.
$$

The two same-color blocks have equal left and right marginals $G-R$ and $B-S$. Let $X(v)$ denote incident mass. Impose, for every vertex,

$$
2(G-R)(v)\le h-c,\qquad 2(B-S)(v)\le 1-h-c.
$$

These conditions are necessary and sufficient for the two same-color blocks. For a nonzero block, normalize it and apply the preceding flow proof with each ordinary vertex capacity one and each wildcard unrestricted. Empty blocks need no matching.

The mixed block needs a transport from $R$ to $S$ on compatible cells. Two cells are compatible if they share no ordinary vertex. A finite weighted Hall condition is that $R(U)+S(V)\le c$ whenever every cell in $U$ conflicts with every cell in $V$. To see sufficiency, send $c$ units through the bipartite compatibility graph with the stated supplies and demands. A cut missing all infinite-capacity arcs is exactly such a constraint. Transpose the transport to get the opposite mixed block.

**Three families suffice.** Let $N(e)$ be the union of the ordinary row and column of $e$, ignoring wildcards. Impose

1. $R_e+S(N(e))\le c$ and $S_e+R(N(e))\le c$ at each cell, counting the intersection once.
2. $R(v)+S(v)\le c$ at each vertex.
3. On distinct ordinary rows $i,k$ and columns $j,l$, impose $R_{ij}+R_{kl}+S_{il}+S_{kj}\le c$ and the inequality with the colors exchanged.

**Proof.** If either side is a singleton, the first family applies. Otherwise take two cells in the first set. If they meet at a vertex, every common conflicting cell must hit that vertex, since the two other endpoints lie on the same axis and are different. With two distinct cells in the second set this also forces the first set into that star. If they are disjoint, the other side can use only the two opposite corners, and both are necessary to have size two. Reversing the argument forces the original two corners. Treat wildcard endpoints as private to each occurrence, so they cannot create a shared vertex. Empty sides are automatic. This exhausts the cuts. Missing or zero corners reduce to the smaller families.

Thus minimizing and maximizing $c$ give sharp endpoints. A convex mixture of any two feasible laws attains every intermediate value.

### Why the corner constraint matters

Take four cells on a two-by-two square with mass .15 each, useful on the diagonal and harmful off it. Give one additional useful and one additional harmful cell mass .20 each, both on new and mutually disjoint rows and columns. At $c=.50$ the singletons and stars pass. The four-corner sum is .60. Only .20 useful mass in the square can be sent to the external harmful cell and at most .20 can return from the external useful cell. The sharp upper bound is .40, attained by matching those quantities and pairing the leftover .05 on each original corner within its own color. See example 1 in the output. At $h=.5$ all nonzero pair objectives have the same optimizer, so correcting this bound alone does not alter the coefficient there.

### Size and verification

Use explicit variables for row and column sums. The initial program has linear size in the occupied compressed cells and vertices. For an omitted corner inequality to be violated one of its four terms exceeds $c/4$. Each mixed marginal sums to $c$, so at most three entries per color qualify. For each qualifying cell enumerate the opposite cell and look up the other two in a dictionary. This takes expected linear work per separation pass given a feasible nonnegative marginal. The solver adds violated cuts until none remain. The number of LP rounds and LP solve time are separate costs.

The [independent implementation](../experiments/pair_checks.py) uses one variable for every ordered pair of uncompressed positive atoms, both marginals and every original collision equality. The 490 checks include degenerate cases, small exhaustive grids and 400 seeded random cases. Both endpoints agree within $6\times10^{-16}$ in the recorded run. Two tests needed added rectangle constraints. The code allows finite solver tolerances. Tiny probabilities below tolerance should be interpreted accordingly.

## 4. A decision with minimum worst regret

Let $g$ be the fraction of movement from the conservative anchor toward the trained tilted endpoint. The P58 surrogate prices agreement about harmful movement twice as much. At fixed $c$ write

$$
Q_c(g)=(h-c)(1-g)^2+2(1-h-c)g^2,\qquad W_c=(h-c)+2(1-h-c).
$$

If $W_c>0$ then $g_c=(h-c)/W_c$ minimizes this objective and $Q_c(g)-Q_c(g_c)=W_c(g-g_c)^2$. The iid solution is exactly the P58 coefficient. For any fixed $g$, $Q_c(g)$ decreases in $c$, so **worst uncentered loss** uses the lower endpoint. **Worst regret** is the maximum over competitors $z$ of $Q_c(g)-Q_c(z)$, a convex function of $c$ because each difference is affine. It suffices to consider the two endpoints $l,u$. Balancing the two weighted distances gives

$$
g^*=\frac{\sqrt{W_l}\,g_l+\sqrt{W_u}\,g_u}
           {\sqrt{W_l}+\sqrt{W_u}}.
$$

Ignore zero-weight endpoints. If all weights vanish, every decision has zero regret and the code uses one third. For a zero-weight endpoint the set of oracle minimizers there is the entire interval $[0,1]$. The saved low and high optima summarize the informative endpoints when at least one exists. Independent one-dimensional search agreed on the optimum regret within $5\times10^{-16}$ across the checks.

For example, give a single useful cell mass .7 and a disjoint harmful cell mass .3. Both axes force $c=.3$. The minimax coefficient is 1, compared with $49/67$ for independent draws. Simply deleting repeated pairs leaves **no same-color agreement** and hence no identified decision. P135 records that fallback explicitly.

## 5. What may be new

Bipartite rounding and marginal preservation are well established. Compare [Gandhi et al.](https://doi.org/10.1145/1147954.1147956), [two-way rounding](https://doi.org/10.1137/S0895480194264757), [balanced sampling](https://www150.statcan.gc.ca/n1/pub/12-001-x/2011002/article/11609-eng.pdf), [stratified sample overlap](https://www.asasrms.org/Proceedings/papers/2000_040.pdf) and [cost-preserving dependent rounding](https://drops.dagstuhl.de/storage/00lipics/lipics-vol334-icalp2025/html/LIPIcs.ICALP.2025.127/LIPIcs.ICALP.2025.127.html). The coupling criterion is classical, as discussed by [Koperberg](https://arxiv.org/abs/2202.02092). [Matching polytopes with one quadratic term](https://arxiv.org/abs/1607.01880) study a related product of two edge choices.

The narrower candidate is the combination of **sharp color-agreement bounds under simultaneous minimal repetitions**, a separation procedure with a constant number of candidate large entries, and the associated decision rule. This search does not establish priority. In particular the three obstruction types may be familiar in another formulation. The [empirical test](protocol-135.md) checks whether the restrictions affect the forecast enough to matter. A method paper would also need evidence that this choice of evidence and surrogate helps across new tasks.
