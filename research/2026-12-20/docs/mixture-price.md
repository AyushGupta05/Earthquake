# How much robustness is lost by having to publish one mixture?

[Question](protocol-242.md) · [An unrestricted proxy](regret-proxy.md) · [Cost of order alone](regret-repair.md)

A station might have to publish one distribution, chosen as a mixture of n plausible model laws. Later, m different users will take weighted quantiles of that distribution. How much larger can the model regret be compared with choosing a separate robust decision for each user?

For worst-case raw regret the proposed sharp factor is **the smaller of m and n**. Even prices arbitrarily close together and a single fixed high-label cutoff suffice. For the sum of the k largest regrets it is **the smaller of m and n/k**. If we divide each law's regret by its own expected label weight, two users and two models can already require an arbitrarily large factor as the range of prices grows.

These statements allow the mixture to be chosen with full knowledge of all laws and prices. At ties one may select the best compatible nondecreasing reports. A price-specific distribution, an unrestricted proxy using extra labels and a single fixed mixture of the supplied laws are different requirements.

## Setting and main result

Use [P234](regret-order.md). First take raw regret, with $\alpha=0$. Let $N$ be any norm coordinatewise nondecreasing on nonnegative vectors. Let $R_j(x)$ be the vector of the n excess quantile losses at price j, and $M_j=\min_x N(R_j(x))$. All laws and all reports are on the same compact interval. Prices are in likelihood-ratio order as in P234. A mixture is a **single** probability vector $\pi$ on laws. Its quantile reports are minimizers of
\[
 \pi\cdot R_j(x),
\]
since the subtracted minima are independent of the report. Require the selected numbers to be nondecreasing in j and to satisfy $N(R_j(x_j))\le C M_j$ simultaneously. At a zero minimum this requires exact attainment.

For a vector h write $h_S$ for h on S and zero elsewhere. The proposed sharp uniform factor is
\[
 \boxed{\displaystyle
 C_m(N)=\max_{h\ge0,\, N(h)=1}\ \max_{\mathcal P:\,|\mathcal P|\le m}
            \sum_{S\in\mathcal P} N(h_S).} \tag{1}
\]
Here $\mathcal P$ partitions the n coordinates. This number lies between one and $\min(m,n)$. It is independent of the chosen quantile. For m at least n the coordinate partition is optimal by the triangle inequality. In this case weights proportional to $N(e_i)$ suffice: the weighted sum bounds N above, and on every vector is at most $C_n(N)$ times N.

In Banach lattice terminology (1) is the best **lower 1-estimate** constant restricted to at most m disjoint vectors in the absolute norm. See equation (2.2) of [Astashkin and Nilsson](https://arxiv.org/pdf/2603.12650) for the general definition. For nonnegative disjoint vectors, take their sum as h and their supports as the blocks, assigning unused coordinates arbitrarily. Conversely every partition gives such a family. The constant itself is classical. The proposed result is that this particular geometric constant is the exact cost of the common mixture constraint, even with one cutoff and the same quantile across prices. [Baak et al.](https://arxiv.org/abs/2308.08522) give background on ordered weighted regret. The literature check does not establish priority for this equivalence.

For a weighted power norm of order $p\in[1,\infty]$ the value is $\min(m,n)^{1-1/p}$ by the power-mean inequality, attained with equal block norms. For the sum of the largest k coordinates, each block contributes at most the whole top-k sum and the block sums together cannot exceed the full sum, which is at most $n/k$ times the top-k sum. With all h entries equal, take m blocks of size at least k if $mk\le n$, otherwise use at most m blocks of size at most k. This proves the examples stated above.

## Upper bound

Use the compact set of nonnegative supporting rows
\[
 P=\{p\ge0:p\cdot r\le N(r)\ \text{for every }r\ge0\}.
\]
For every nonnegative r some such row attains equality, by a supporting hyperplane for the absolute norm $z\mapsto N(|z|)$ and the ability to take nonnegative coordinates. For any selection of at most m rows $p_j\in P$, use their coordinatewise maximum q. Partition coordinates according to a maximizing row, with arbitrary ties. For every $h\ge0$ this gives
\[
 p_j\le q,\qquad q\cdot h=\sum_j p_j\cdot h_{S_j}\le C_m(N)N(h). \tag{2}
\]

Fix $\rho>C_m(N)$. At each price let $I_j=[l_j,u_j]$ be the reports with norm at most $\rho M_j$. For a zero minimum this is the common set of quantile optima of all laws, contained in the optimal set of every mixture. Otherwise, to ensure the mixture optimum interval intersects $I_j$ it is necessary and sufficient to impose two linear inequalities in the weights:
\[
 \pi\cdot R'_{j,-}(l_j)\le0,\qquad -\pi\cdot R'_{j,+}(u_j)\le0 .
\]
Here the first derivative is from the left and the second from the right. Omit a condition at an outer boundary if there is no room to violate that side. Both one-sided derivatives are bounded.

**Any choice of at most one inequality per price is feasible.** For each chosen side take $p_j$ supporting N at its endpoint vector. For that endpoint e the cost $q\cdot R_j(e)$ is at least $\rho M_j$, strictly above $q\cdot R_j(x_j^*)\le C_m(N)M_j$ at a robust minimizer. Convexity gives the indicated derivative sign, even strictly. Normalize q to obtain a mixture. If the selection is empty any mixture works. A small positive perturbation can give all coordinates positive weight while retaining the strict signs.

**All the inequalities are jointly feasible.** Otherwise a convex combination of the constraint rows would have every coordinate strictly positive, by finite minimax on the simplex. At each price the two rows sum to a nonpositive vector by convexity. Subtract the smaller of their coefficients from both coefficients. This preserves coordinatewise strict positivity of the combined row and leaves at most one constraint per price, a contradiction. Thus there is a common mixture.

**Ties can be resolved in order.** First, $l_i\le u_j$ whenever $i\le j$. If this failed, choose the lower constraint at i and upper at j in the first argument, using a positive mixture. All its optimizers at i must be at least $l_i$, and all its optimizers at j at most $u_j$, contradicting the monotone quantile property. For a zero optimum the positive mixture has exactly the common optimal interval, so no constraint is needed there. Next write $[a_j,b_j]$ for the quantile interval of the jointly feasible mixture. Both endpoints are nondecreasing. The intervals $I_j\cap[a_j,b_j]$ are nonempty and satisfy
\[
 \max(l_i,a_i)\le\min(u_j,b_j)\quad(i\le j).
\]
The two cross inequalities follow from the individual intersections and monotonicity of a and b. Taking the running maximum of lower endpoints gives a feasible ordered selection. Finally pass to $\rho\downarrow C_m$ by compactness of mixtures and reports and continuity of the optimality conditions. For an arbitrary infinite price set the same bound with $m=n$ follows directly from the fixed coordinate weights, since all their optimal reports satisfy the ratio bound.

## Attaining the lower bound with a single cutoff

We can approximate the maximum in (1) using a strictly positive h with $N(h)=1$. Consider a partition into r nonempty blocks, $r\le m$. Put $d_j=N(h_{S_j})$, $D=\sum_jd_j$. We only need the case $D>1$. Fix a small positive $\eta$. Within a unit interval assigned to j we want the vector of raw loss derivatives proportional to
\[
 s_{ji}=
 \begin{cases}
  -c_j h_i,\quad c_j=(1-\eta)(D-d_j)/d_j & i\in S_j,\\
  h_i & i\notin S_j.
 \end{cases}
\]
Every law's optimum is the indicated endpoint, right for negative slope and left for positive. For any fixed $\pi$ choose a j with
\[
 (\pi\cdot h_{S_j})/d_j \le (\pi\cdot h)/D .
\]
Then the mixture slope is strictly positive, so it must report at or below the left endpoint. Its norm regret there is at least $c_jd_j$ in the common scale, since the designated block alone incurs that cost. The feasible point $x=c_j/(1+c_j)$ as a fraction along the interval has regret vector $x h$ in that scale. Thus the factor is at least $(1+c_j)d_j$, tending to D uniformly over j as $\eta\downarrow0$.

Here is one simultaneous realization. Use $r$ successive low intervals with disjoint endpoints $L_j<U_j<L_{j+1}$ of length one and a final label above a single common cutoff. Give every law the same small positive high mass H. Raise the high price from 1 through r strictly increasing prices $k_j$ inside any prescribed interval $[1,1+\epsilon]$. The ordinary CDF target for a quantile below the cutoff is
\[
 \theta_j=\tau(1+(k_j-1)H).
\]
Choose H small enough that $\theta_r<1-H$. The targets are strictly ordered. Let $\lambda>0$ be small enough that the cumulative probabilities
\[
 F_i(L_j)=\theta_j+\lambda s_{ji}
\]
are strictly increasing in j in every law and remain strictly between the neighboring target midpoints. At each $U_j$ except the last use $F_i(U_j)=(\theta_j+\theta_{j+1})/2$, and at the last use $1-H$. Use zero cumulative probability below the first label, and put the remaining H at the final high label. The desired slopes and optimum endpoints follow from the weighted CDF condition. All prices have the same total weight across laws, so the example also works for any common power normalization. Repeat prices if necessary and affinely compress to the desired interval. This proves sharpness. The construction can have very small absolute losses.

## A distinct phenomenon with normalization

Now take scenario regrets $R_{ji}=Z_{ji}^{-\alpha}R^{\rm raw}_{ji}$ with $\alpha\ne0$, where $Z_{ji}$ is the mean label weight. Keep the **original** mixing convention: combine probability laws and then apply the user's label price. In particular the mixture still minimizes $\pi\cdot R_j^{\rm raw}$, not $\pi\cdot R_j$. Even two laws, two prices and a single cutoff can require an arbitrarily large factor. For the price range from 1 through K the sharp order of growth as K increases is $K^{|\alpha|/2}$ for fixed norm and dimension at least two.

### Upper bound

For any pair of schedules let $D_0$ bound the ratio of the largest to the smallest relative label price. Along a totally ordered family with first and last schedules it suffices to use their ratio range. For a single step varying between 1 and K we have $D_0\le K$. Choose mixture weights
\[
 \pi_i\propto N(e_i)(Z_{{\rm first},i}Z_{{\rm last},i})^{-\alpha/2}.
\]
At schedule j this minimizes a weighted sum of normalized regrets with coefficients $\pi_i Z_{ji}^\alpha$. Compared with $N(e_i)$, the largest coefficient ratio divided by the smallest is at most $D_0^{|\alpha|/2}$. Indeed, after squaring the underlying relative factors, compare the growth $Z_{ji}/Z_{{\rm first},i}$ across laws and the growth $Z_{{\rm last},i}/Z_{ji}$ across laws. Each grows by at most the range factor of its corresponding schedule ratio. Those two range factors multiply to that of the first-to-last ratio because both relative schedules are nondecreasing in the label. The coordinate partition bound then gives $C_n(N)D_0^{|\alpha|/2}$. Every optimizer meets it, so the ordered endpoint convention works.

### Lower bound

Write $a=1-\tau$, $b=\tau$ and take a small $0<r<1/2$. Set
\[
 C=1+4/b,\quad Z_{\rm small}=C,\quad Z_{\rm large}=C r^{-2/|\alpha|},
 \quad K=1+4(Z_{\rm large}-1)/a.
\]
Assign $Z_1,Z_2$ to the large and small values respectively for positive $\alpha$ and swap them for negative $\alpha$, so $(Z_1/Z_2)^\alpha=r^{-2}$. Use four labels 0, 1, 2 and 3. Only 2 and 3 receive price K at the second schedule. All prices start at one. Set each high mass $H_i=(Z_i-1)/(K-1)\le a/4$ and $\lambda=\min(a,b)/4$.

At the first price use masses $b-\lambda$ and $b+\lambda r$ at zero in laws 1 and 2. In each law use the rest of its low mass at 1. At the second price prescribe raw slopes $d_1=\lambda$ and $d_2=-\lambda r/2$ between 2 and 3. To realize them put
\[
 P_i(2)=bH_i+[d_i-a(1-H_i)]/K,\qquad P_i(3)=H_i-P_i(2).
\]
They are positive since $K H_i\ge C-1$ and $\lambda\le a/4$. At the first price the optima are 1 and 0. At the second price they are 2 and 3.

If $\pi_1<r\pi_2$, the first decision must be 0. Its factor, comparing with report 1, is at least $N(e_1)/(rN(e_2))$. Otherwise the second decision is 2 and its factor compared with report 3 is at least $N(e_2)/(2rN(e_1))$. Both grow as claimed. Additional laws can be copies of either type, giving the same two-law argument with the induced two-coordinate norm. There is no reliance on a failure to order the robust reports in this example. For allowed exponents P234 orders them automatically in dimension two.

The upper bound concerns an explicitly specified finite mixture model before reweighting. Allowing the mixture to change with the price, or mixing laws only **after** separately normalizing them, changes the question.
