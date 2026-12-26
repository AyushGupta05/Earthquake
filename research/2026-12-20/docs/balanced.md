# Designing an upward correction that can pass a split test

[Plan](protocol-116.md) · [Previous split test](rays.md) · [Why it lost power](ray-results.md) · [Solver](../experiments/balanced_design.py) · [Independent checks](../experiments/balanced_checks.py)

The [previous experiment](ray-results.md) treated the proposed correction as fixed. A few earthquake sequences accounted for enough of its total movement to make statistical approval impossible in most directions. Here we design the correction **before** drawing the split. Our quantity of interest is the risk of increasing actual error on the hidden part of a fixed batch. None of the results in this note give prospective protection.

## 1. A design with a computable optimality check

Let $D_{ij}$ be the maximum upward distance available to tier $j$ of group $i$, summed over its records. A tier could collect records whose proposals are near the large-magnitude threshold. Let $d_{ij}\in[0,D_{ij}]$ be the chosen amount and $x_i=\sum_j d_{ij}$. Fix predicted value per unit $0\le v_j<1$, with tiers ordered from largest to smallest. For example $v_j$ can include an estimate of net saving in the observed half plus a preference for moving likely large events. These are design scores. An inaccurate score may sacrifice power, but does not invalidate a subsequent randomization test if everything was fixed before the coins.

For independent fair observation coins, the [single-witness theorem](rays.md#a-sharp-result-for-a-random-split) implies that a sufficient observed gain-rate threshold is

$$
B(x)=\inf_{\lambda>0}\frac{L+\sum_i f(\lambda x_i)}{\lambda},
\quad f(z)=\log\cosh z,\quad L=\log(1/p).
$$

Indeed the adverse witness has magnitudes at most $x_i$. Its sign sum has moment generating function bounded by the product of these coshes. The actual approval test still uses the measured gains on the observed side. A positive design margin is **insufficient to approve**.

**Proposition.** The largest nominal margin $\max_{0\le d\le D}\{\sum_{ij}v_jd_{ij}-B(x)\}$ is equal to

$$
\min_{\substack{0\le q_i\le 1 \\ \sum_i K(q_i)\le L}}
\sum_{ij} D_{ij}(v_j-q_i)_+,
\qquad K(q)=\tfrac12[(1+q)\log(1+q)+(1-q)\log(1-q)].
$$

Both sides can be solved by one scalar root, with a certificate for each solution. Here $q_i$ is the mean of a biased sign and $K$ its divergence from a fair sign. Empty groups can be dropped. Assign any row weights consistently in the exposure and the savings.

**Proof.** For any feasible $q$, $q_i z-f(z)\le K(q_i)$ by maximizing the left side in $z$ with equality at $q_i=\tanh z$. Hence $\sum_i q_i x_i\le B(x)$. Subtract and maximize each box coordinate separately to get weak duality. In particular if $q_i=\max\{v_j:D_{ij}>0\}$, with empty maximum zero, has information at most $L$, the optimum is zero and no change attains it.

Otherwise write $C_{ij}=\sum_{k\le j}D_{ik}$, $h(z)=z\tanh z-f(z)$ and put

$$
z_i(\lambda)=\max_j\min\{\lambda C_{ij},\operatorname{atanh}v_j\}.
$$

Find a positive $\lambda$ with $\sum_i h(z_i(\lambda))=L$. This continuous nondecreasing expression starts at zero and eventually exceeds $L$. A flat segment causes no ambiguity in the optimal value. Choose $x_i=z_i/\lambda$, filling tiers in order and splitting ties proportionally. Set $q_i=\tanh z_i$. Every tier above $q_i$ must fit in $x_i$, since otherwise its minimum would exceed $z_i$. Tiers below $q_i$ cannot contribute. To attain the maximum some tier with value at least $q_i$ has cumulative capacity at least $x_i$. The cost upper bound at this $\lambda$ now equals $\sum_i q_i x_i$. The box bound is also an equality. This proves primal and dual optimality even with ties. The code checks the difference of the two values and uses a slight inward adjustment of a rounded dual candidate.

With one score $v$ this simplifies to $x_i=\min\{D_i,c\}$, where $c=\operatorname{atanh}(v)/\lambda$. A high score in a special tier can restore movement to large events at the price of a larger threshold. All records remain eligible for evaluation, including those that get no movement.

The [180 synthetic cases](../results/balance/examples.csv) compare this calculation to an independent direct maximization. The maximum absolute difference in optimal margins divided by total capacity was below $1.1\times10^{-15}$ on this run. The largest absolute primal-dual discrepancy was about $1.3\times10^{-11}$ in the original units. The tests include an independent enumeration of allocations and a grid of tilts. These are numerical checks.

## 2. What happens to the actual worst-case risk?

Hold total movement $A$ fixed. The most even feasible allocation $x_i^*=\min\{D_i,c\}$ of that total minimizes $\sum_i g(x_i)$ for every convex $g$. For example, at the common level $c$, the one-sided supporting slopes at clipped coordinates are no larger than a slope at $c$. Those clipped coordinates can only decrease as we move to another feasible allocation. Summing the resulting supporting-line inequalities proves the claim. Equivalently this vector is least in majorization order. The order also applies to every convex function of an independent fair sign sum after taking expectation, by symmetry and convexity in the weights. This includes the positive-part moment bounds. These allocation facts are classical.

Write $R(x,b)$ for the *exact* worst one-sided transfer failure in the previous theorem. For $\epsilon_i$ independent fair signs it is

$$
R(x,b)=\max_{|w_i|\le x_i,\ \sum w_i=b}
  \Pr\{\sum_i \epsilon_i w_i>b\}.
$$

**Finite counterexample.** Among capacities $(42,42,30,30)$, request total 120 and cutoff 57. The most even allocation $(30,30,30,30)$ allows $w=(-30,29,29,29)$, giving four negative subsets of 16. Under $(42,42,18,18)$ at most three are possible, achieved by $(-21,42,18,18)$. A three-element subset cannot be negative under either design, since the excluded coordinate is smaller than 57. With two negative coordinates, either of the remaining single coordinates exceeds the sum of their magnitudes, since the other is below 57. At most three subsets then qualify. Three negative coordinates are impossible. With one negative coordinate of magnitude $a$, four negative subsets require all three other coordinates to be strictly below $a$, implying $2a>57$. In the unequal design this forces the negative coordinate into a large slot, leaving total capacity 78. Thus $a\le21$, a contradiction. The [integer check](../results/balance/boxes.csv) also finds these maxima. This rules out the tempting claim that equalizing solves the exact finite problem.

## 3. A guarantee up to a constant factor for dispersed groups

Take $n$ independent signs. Normalize so $0\le x_i\le M$ and $\sum_i x_i\ge mn$ for constants $0<m\le M$. Require $b=\eta\sum_i x_i$ with $\eta$ in a fixed compact subinterval of $(0,1)$. Uniformly over all such arrays and all sufficiently large $n$,

$$
R(x,b)\asymp n^{-1/2}\exp\{-I_x(b)\},
\qquad I_x(b)=\sup_{\lambda>0}\{\lambda b-\sum_i f(\lambda x_i)\}.
$$

Constants depend only on $m,M$ and the interval of fractions. Thus at equal total, among designs satisfying these conditions, the most even feasible one is within a constant multiplicative factor of the minimum exact worst risk. Its exponent is optimal. The estimate does **not** apply when a few units dominate, when the fraction approaches zero or one, or when seeking an exact small-sample level. The empirical decision uses a separate finite bound.

**Proof.** The maximizing tilt $t$ solves $\sum x_i\tanh(t x_i)=b$. It stays in a fixed positive compact interval. The lower bound follows from $\tanh u\le u$ and the upper from $x(1-\tanh(tx))\le C/t$ for a universal constant. Under the exponentially tilted sign law the variance of $Z=\sum\epsilon_i x_i$ is $\sum x_i^2/\cosh^2(t x_i)$, between positive multiples of $n$ by Cauchy–Schwarz and boundedness. The sum of third absolute central moments is $O(n)$. The independent-variable Berry–Esseen inequality therefore gives an $O(n^{-1/2})$ distribution-function error. In particular the tilted probability of any interval of length one is $O(n^{-1/2})$.

For any admissible $w$, bound the strict indicator above $b$ by $(z-b+1)_+$. Convexity and symmetry permit replacing each magnitude $|w_i|$ by $x_i$. Under the tilt the resulting expectation is

$$
e^{-I_x(b)}\mathbb E_t[(Z-b+1)_+ e^{-t(Z-b)}].
$$

On consecutive unit intervals starting at $b-1$, the linear factor times an exponential has summable suprema, uniformly in $t$. This proves the upper bound without assuming that the optimizing $w$ itself is dispersed.

For the lower bound choose a vertex $w$ of the box intersected with $\sum w_i=b$. Start at $-x$ and fill coordinates to their upper bounds until the desired sum is reached. All but at most one magnitude match $x_i$. By sign symmetry use $|w|$ and the **same** tilt $t$. The log normalizer, tilted mean and variance change by bounded amounts. The tilted mean is within $O(1)$ of $b$. On $(b,b+C]$ for fixed sufficiently large $C$, a Gaussian with that mean and variance has probability at least a constant times $C/\sqrt n$ for sufficiently large $n$. Choosing $C$ before taking $n$ large makes this dominate both Berry–Esseen errors. The inverse likelihood on that interval is at least a constant times $e^{-I_x(b)}$. This proves the lower bound with the required strict inequality, even for lattice arrays. The [binomial check](../results/balance/tails.csv) evaluates 27 such witnesses with up to 8,193 groups.

## Where to look for prior work

[Least-majorized allocations](https://pure.uvt.nl/ws/portalfiles/portal/94299372/schoot-uiterkamp-2024-a-characterization-of-simultaneous-optimization-majorization-and-_bi-_submodular-polyhedra.pdf) and [minimax water filling](https://sidbanerjee.orie.cornell.edu/publication/banerjee-26-water-filling/) are extensive prior art. [A reversion of the Chernoff bound](https://www.sciencedirect.com/science/article/abs/pii/S0167715206002884) and [Rademacher tail comparisons](https://doi.org/10.3150/14-BEJ603) illustrate the existing probability tools. The proposed research contribution is to design *relative forecast changes* around the exact risk on a random hidden complement, characterize its finite obstruction and asymptotic approximation, then allocate heterogeneous movement with a checkable dual. This is a candidate contribution. It needs both priority review and evidence that the resulting corrections are large enough to matter.
