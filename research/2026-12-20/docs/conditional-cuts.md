# When can separate yes-or-no questions solve robust regression?

[P202 setup](coarse.md) · [P204 proposal](protocol-204.md) · [LP](../experiments/conditional_cuts.py) · [Faster fit](interval-sweep.md)

An earthquake of magnitude 5.3 is above 5.2 and below 5.4. Robust binary classifiers for those two decisions might each imagine a different hostile set of labels. Can we combine their guarantees exactly? We obtain a proposed **if and only if** condition and a way to recover one deterministic magnitude, even if the binary decisions are out of order. The proof includes lotteries over the reference estimates. [A subsequent result](point-converse.md) establishes necessity using a single point forecast per signal and extends it to changing sets.

## One label interval

Project the reference and the actions to a single label interval $[L,U]$ as in [the coarse problem](coarse.md). Index the finitely many signals by i. Write $b_i>0$ for priced mass in this class and $d_i$ for the difference of priced masses below and above this class. Let $c_i=d_i/b_i$. The comparator $A_i$ can have any finite lottery and is independent of the true label given the signal and class. The decision is one $x_i$ per signal.

$$
\max_{L\le x\le U}\inf_F\sum_i b_i\big\{
 c_i(E A_i-x_i)+E_F[|A_i-Y_i|-|x_i-Y_i|]\big\}.
$$

At every interior threshold z, constrain the vector $u_i(z)=1-2F_i(z)$ to a fixed nonempty compact convex set $K\subseteq[-1,1]^n$. Here $F_i(z)=P(Y_i\le z)$. Each component of u must decrease weakly with z. Boundary atoms are allowed. A fixed vector in K always gives a feasible model, with all mass on the ends. These are constraints on **conditional laws**, even when comparing a single pair of forecasts. Rows missing in this class have a linear objective and are handled separately.

### The binary games

Cut at the comparator knots and the two ends. On each open segment h, let $a_{hi}=P(A_i\le z)$ and $\Delta_h$ be its length. For any $a\in[0,1]^n$ define

$$
D_a(u)=\sum_i b_i[(1-a_i)(c_i-u_i)_+ + a_i(u_i-c_i)_+].
$$

The exact value is

$$
V=\min_{u_1\ge\ldots\ge u_H,\ u_h\in K} \sum_h\Delta_h D_{a_h}(u_h).
$$

Dropping the order gives a lower bound $V_0$. Each independent term has the equivalent max-min form with payoff

$$
\sum_i b_i(c_i-u_i)(q_i-a_i),\qquad 0\le q_i\le1,\qquad u\in K.
$$

Here q is a relaxed decision to place the forecast at or below this cut.

**Proof.** For an upper bound choose an ordered sequence of vectors. These give valid CDFs with jumps at the knots. On each segment the signed gain per unit length is the displayed payoff with $q_i=1[x_i\le z]$. Maximizing over the binary decisions gives the hinge expression. For the lower bound use finite-dimensional minimax on the product of binary decision boxes against the compact convex set of ordered vectors. This produces q for every segment. Every feasible collection of label laws has segment averages of u in this same ordered set, by convexity and monotonicity. Hence applying q constantly on the segments is feasible in this relaxation against every allowed law.

Now replace each row of these decisions by a **single point**

$$
x_i=U-\sum_h \Delta_h q_{hi}.
$$

For any admissible u the coefficient $c_i-u_i(z)$ increases weakly with z. Given the integral of q, putting all its mass against the right end maximizes the integral of their product. This is exactly the indicator of the displayed point. It works against all adversaries at once. This proves equality. Applying the same recovery to optimal independent games guarantees at least $V_0$. It is unnecessary for their q values to increase in z.

Projection back to the entire label range is consistent. Where $c_i>1$ always use the lower endpoint, and for $c_i<-1$ use the upper endpoint. At exact ties use the endpoint consistent with the first median. This choice is weakly better for that row against every law. There is at most one remaining interior interval per signal.

## Characterization

**Theorem.** The independent calculation is exact for every positive b, real c and finite comparator lottery if and only if K is closed under coordinatewise maximum and minimum. For the converse it suffices to consider two segments of equal length and at most three comparator values per signal. The result concerns **values**. An arbitrary numerical minimizer for each segment may choose incompatible ties.

**Sufficiency.** Each objective is separable in u. For fixed a its minimizers therefore form a compact lattice and have a largest element. For $a\le a'$ the difference $D_{a'}-D_a$ is coordinatewise increasing. If u and v are the respective largest minimizers, replacing them by their maximum and minimum cannot increase the sum of objectives. To see this, on a coordinate with $u_i<v_i$ the change is $-b_i(a'_i-a_i)(v_i-u_i)$. Both replacements are feasible and thus individually optimal. Maximality of u gives $u\ge v$. Taking the largest minimizer on each segment gives valid CDFs and the upper bound equals the lower bound. This is a separable instance of the monotone comparative statics argument of [Topkis](https://doi.org/10.1287/opre.26.2.305).

**Necessity.** Suppose $v=x\vee y$ is missing for $x,y\in K$. Set $c=v$ and all b to one. Among coordinate sets S for which there is no $u\in K$ with $u\le v$ and $u_S=v_S$, take an inclusion-minimal one. Such a set exists because v is missing. It has at least two members because x and y together witness all singletons. Choose $i\in S$.

On the first segment use comparator CDF values $1/2$ on $S\setminus\{i\}$, $1-\delta$ on i and one elsewhere. On the second segment increase those halves to one. These are valid comparator CDFs with three possible atoms, for $0<\delta<1/2$. At the second segment the minimum is zero, witnessed by x or y matching v on i, and all minimizers match it there. At the first segment a feasible vector matching v on $S\setminus\{i\}$ from below costs at most $2\delta$. If equality with independent optimization held for all such $\delta$, there would be a first minimizer at least as large as a second minimizer. In particular its i coordinate would be at least $v_i$. Pass to a convergent subsequence as $\delta\downarrow0$. The cost bound implies no limiting coordinate exceeds v, and all coordinates in $S\setminus\{i\}$ equal v there. The i coordinate equals v too. This contradicts the definition of S.

If a minimum is missing, reflect K and c through zero and reverse the two segments, replacing each a by one minus a. This preserves both values and reverses the order consistently. It reduces to the first case. This argument works for arbitrary compact convex K and uses no regularity of its boundary. The signed ratios can be realized for a middle interval by choosing the two outside class masses with the specified difference.

## A deterministic counterexample

Use [three signals](../results/interval_checks/overlap.csv) with comparator 0, 1, 2 on [0, 2], masses 1, 3, 6 and ratios −1, 0, 0. Require $u_3=(u_1+u_2)/2$. This means signal 3 has a conditional law equal to the average of the other two. It is a convex restriction. It fails the lattice condition.

On the first segment the independent minimum is zero using (−1, 1, 0). On the second the minimum is one using (0, 0, 0). In fact if $r=u_1$ the second loss is at least $1+r+3(-r)_+$, by minimizing $3(u_2)_++3(-r-u_2)_+$ in $u_2$. The first loss is at least $1+u_1$, with the first $u_1$ no smaller than the second r under the order constraint. Thus the linked total is at least $2+2r+3(-r)_+\ge2$. Two zero vectors attain two. An independent computation therefore misses half the value. This construction has a deterministic reference.

## Relationship to other work

[Li and Lin](https://proceedings.neurips.cc/paper/2006/file/019f8b946a256d9357eadc5ace2c8678-Paper.pdf) reduce ordinal regression to binary classification. [Fathony and colleagues](https://papers.neurips.cc/paper/6659-adversarial-surrogate-losses-for-ordinal-regression.pdf) study adversarial ordinal prediction. [Bach](https://arxiv.org/abs/1511.00394) gives convex extensions for submodular objectives. [Felsner and Knauer](https://page.math.tu-berlin.de/~felsner/Paper/dpoly.pdf) study polyhedra closed under coordinatewise maximum and minimum. [Németh and Németh](https://arxiv.org/abs/1212.4415) study related projection problems. [Dziewulski and Quah](https://economics.yale.edu/sites/default/files/pp-may2021.pdf) give comparative statics results for linear objectives. These precedents are important. The proposed distinction here is an exact test of the *loss from ignoring CDF consistency in a reference-relative game*, including a two-segment converse under these particular hinge losses. Further priority and mathematical review are needed.

In [120 finite tests](../results/interval_checks/cuts.csv), the joint and separate LPs and the actual worst gains of their recovered points agreed within $3\cdot10^{-16}$. The constraints included directed difference bounds, differently scaled coordinate inequalities and a uniform CDF diameter. These checks are supplementary to the argument. A condition on conditional CDFs must itself be justified before using any guarantee in a new region.
