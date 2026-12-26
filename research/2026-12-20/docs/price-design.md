# Which average protects a tail price chosen later?

[Protocol](protocol-226.md) · [Convex coordinates](price-coordinates.md)

**Proposed result.** If the label range has length one, the squared regret of the worst user is at most **2.5 times the mean regret** under the following training distribution. Give 20% of the mass to equal prices, 40% to the high-only user and spread 40% uniformly over the price interval from equal to high-only. No distribution supported on that interval improves the factor 2.5 uniformly. This is a population comparison to the Bayes decision. It does not give a certificate of improvement over the project's reference model.

## Loss, normalization and target

Let X be any signal available at prediction time and $Y\in[0,1]$ a label. Split the labels at any $0<T<1$. For an action $x\in[0,1]$, define
$$
 \ell_t(x,y)=\big[(1-t)1_{\{y<T\}}+t1_{\{y\ge T\}}\big]|y-x|,\quad 0\le t\le1.
$$
At $t=1/2$ the risk is half the ordinary MAE. At $t=1$ it is the high-label **prevalence times** high-label MAE. The latter factor matters especially for rare earthquakes. At an interior price the relative weight is $t/(1-t)$. For any measurable family of reports $x_t(X)$ increasing weakly in t at each signal, let
$$
 D(t)=E\ell_t(x_t(X),Y)-\inf_f E\ell_t(f(X),Y).
$$
The infimum permits any measurable prediction of Y using X under the same law. It is attained by conditional weighted medians, with any action optimal at a signal with zero total weight. A nondecreasing choice exists. We ask for the best constant C and probability measure $\mu$ on a given price set K such that **for every distribution, cutoff and ordered policy**
$$
 \sup_{t\in K}D(t)^2 \ \le\ C\int_K D(v)\,\mu(dv).
 \tag{1}
$$
Thus an excess risk averaged over prices controls even a price selected after seeing the whole path. The training average is not in general the evaluation score. With a range of length B multiply the right side by B for unscaled errors. The formula concerns the population risk of a fitted path, conditional on any training sample independent of the new example. To bound its right side from observed losses one still needs the Bayes comparator or an approximation argument.

## Continuous interval

For $K=[a,b]$ with $a<b$, write $m(t)=\max(t,1-t)$. The sharp design is unique:
$$
 C_* = m(a)+2(b-a)+m(b),\quad
 C_*\,\mu_*=m(a)\delta_a+2\,dt|_{(a,b)}+m(b)\delta_b.
 \tag{2}
$$
It gives the opening result at $a=1/2,b=1$ and a factor of 4 over the entire unit interval. A singleton K has factor $m(a)$.

### A one-dimensional reduction

Condition on X. For a physical cutoff s predict whether $Y>s$. The risk of saying yes minus the risk of saying no, with the above prices, is
$$
 g(t)=(1-t)A-tB,\quad
 A=E[1_{\{Y<T\}}(2\,1_{\{Y\le s\}}-1)\mid X],\quad
 B=E[1_{\{Y\ge T\}}(2\,1_{\{Y>s\}}-1)\mid X].
$$
We have $|A|+|B|\le1$, and $B\ge0$ below T while $A\ge0$ at and above T. At fixed t, g increases in s, so choosing the cheaper answer independently at each s recovers a weighted median. Absolute error is the integral of binary disagreement over s. The conditional regret at a cut is $[g(t)]_+$ when $x_t>s$, and $[-g(t)]_+$ otherwise. Denote this nonnegative number by $d(t)$. We suppress X and s. Then $D(t)=E\int_0^1 d(t)\,ds$.

If the report says yes at t it also says yes at every larger v. Thus $d(v)=[g(v)]_+$ on $[t,b]$. This function is 1-Lipschitz and at most $m(v)$. Integrating the derivative of its square gives
$$
 d(t)^2 \le 2\int_t^b d(v)\,dv+d(b)^2
 \le 2\int_t^b d(v)\,dv+m(b)d(b).
$$
If the report says no, use the interval $[a,t]$ and $-g$ instead. Every cutoff therefore satisfies the bound with (2). Jensen over X and s and then the nonnegative integral prove (1). A common source of auxiliary randomization is allowed if its realized paths obey the order. The proof actually applies to incoherent binary answers at distinct s if the integral on the right is their decomposed excess and the coherent report is formed by the averaging argument in [P225](price-coordinates.md).

### Necessity and the best possible exponent

It is convenient to optimize the mass of $\nu=C\mu$. The endpoint b requires $\nu\{b\}\ge m(b)$. Issue the perfectly known label except at b, where the report jumps to one. A true zero of the lower class gives regret $1-b$. A high label approaching zero with T approaching zero gives regret approaching b. Similarly at a jump down to zero using a label at or approaching one. These examples have one deterministic signal. They explain why both endpoint terms matter in a regression problem containing possible errors *within* a class.

For any t in the interior and sufficiently small $h>0$, take $Y=0$ with probability $t+h$ and $Y=1$ otherwise. The optimal action changes from zero to one at price $t+h$. Switch instead at t, including t in the upper action. The regret is exactly $t+h-v$ on $[t,t+h)$ and zero elsewhere. Hence
$$
 h^2 \le\int_{[t,t+h)}(t+h-v)\,\nu(dv).
$$
At Lebesgue-almost every t the right side equals $h^2 w(t)/2+o(h^2)$ where w is the density of the absolutely continuous component. Indeed write it as $\int_0^h\nu([t,t+u])\,du$ and use differentiation of finite measures. Thus $w\ge2$ almost everywhere. The lower bounds add up to (2) and exhaust the measure at equality. The same example at a point of finite density rules out a uniform bound of worst regret by any fixed power **greater than one half** of the mean regret. The endpoint lower bounds show that purely continuous weights can fail even for a single nonzero worst regret and zero mean.

The constant in (2) is universal over physical cutoffs. The examples for the endpoint masses may approach a boundary of the physical range. A prior restriction to one fixed T may allow a better constant. The order requirement cannot be omitted. A policy could be perfect except at one non-atomic price.

### Disconnected intervals

If K is a finite union of nondegenerate closed intervals with extremes a and b, the optimal constant is still (2). For each open gap $(l,r)$ move its continuous design mass to $(r-l)(\delta_l+\delta_r)$. This works because the positive part of an affine function on the gap is convex and its integral is bounded by the trapezoid. For the yes case at t, any gap to its right has yes at both endpoints, and similarly on the left in the no case. Each new mass is necessary. Use the switching example above with switch prices l and r, first switching too early at l and then too late through r. Only that one endpoint suffers a nonzero loss in each experiment. They are distinct from all other gap endpoints and the outer endpoints. Apply the density argument inside each interval. This proves optimality and uniqueness in this setting too.

## Finite menus

Let $t_0<\dots<t_N$ be the available prices, with $\nu_i=C\mu_i$. The following linear program has the exact optimal constant as objective. Minimize $\sum_i\nu_i$ over nonnegative masses subject to
$$
 \sum_{i\ge j}\nu_i [g(t_i)]_+ \ge [g(t_j)]_+^2,\qquad
 \sum_{i\le j}\nu_i [-g(t_i)]_+ \ge [-g(t_j)]_+^2
 \tag{3}
$$
for every j and each of the functions $g(t)=1-t,\ t,\ -(1-t),\ -t$ and $g(t)=t_k-t$ for every k.

**Sufficiency.** The allowable $(A,B)$ lie in the unit diamond excluding the open negative-negative quadrant. In the first quadrant write $g=\rho(r-t)$ for $0<\rho\le1$, $0\le r\le1$. On each interval in r cut out by the menu and 0 and 1, the left side with $\rho=1$ is affine and the right side convex. Endpoints suffice. Restoring $\rho\le1$ preserves the inequalities. In the other two quadrants the sign is constant and the same affine versus convex argument uses the two signed axes and zero. Apply the one-dimensional reduction and Jensen.

**Necessity.** For $g=t_k-t$, place masses $t_k$ and $1-t_k$ at zero and one. Change the decision too early at j, or too late through j. Each nontrivial inequality is (1) at that index. For the signed axes use a known label at or approaching one of the two physical extremes, from either class as required. Say yes from j onward for the positive sign and no through j for the negative sign, using the true label at other indices. This realizes the corresponding cost, or approaches it. This argument proves more than optimality of one design. The system (3) tests whether **any supplied design and constant** satisfy (1). It also generates a violating example when a row fails.

### A closed form for equal spacing

Take $t_i=i/N$ for $N\ge1$. The optimal constant is
$$
 C_N=2+2(1-1/N)^2.
$$
One optimal choice gives mass one to each endpoint and $2(N-1)/N^2$ to each interior price before normalization.

To see the lower bound let $h=1/N$. For $N>1$ use (3) with $j=1,k=N$ and $j=N-1,k=0$ on the reverse side. Their sum gives $Nh\sum_{i=1}^{N-1}\nu_i\ge2(N-1)^2h^2$. Each endpoint separately needs at least one. For feasibility a switch involving n successive errors under $g=t_k-t$ needs $n^2h^2$. Using only the proposed interior mass gives $2h(N-1)/N$ times $h n(n+1)/2$, sufficient for $n\le N-1$. For $n=N$ the starting endpoint alone suffices. The signed axes with decreasing error toward the corresponding endpoint are already included as $k=0,N$. For the other axes the endpoint alone suffices. At $N=1$ both unit masses are necessary and sufficient.

## Scope and relationship to earlier work

The reduction to binary thresholds and the square-root phenomenon have strong precedents. [Reid and Williamson](https://www.jmlr.org/papers/v12/reid11a.html) relate proper losses, information and risk. [Bao](https://proceedings.mlr.press/v195/bao23a.html) treats surrogate regret through convexity. [Hernández-Orallo, Flach and Ferri](https://www.jmlr.org/papers/v13/hernandez-orallo12a.html) study weighted averages of classification costs and threshold choices. [Sharma](https://arxiv.org/abs/2611.23247) optimizes the weight of a proper binary loss for a **linear** comparison to a family of threshold distributions with densities and discusses why a point mass is different. Our proposed statement concerns the squared maximum over even individual prices, permits the weighting measure to have atoms and accounts for within-class physical errors. We have not established priority for the theorem.

This scope avoids three tempting misinterpretations.

* A small average error need not give a practically useful bound on rare-label MAE. At $t=1$ divide by prevalence to get an excess high-label MAE. No guarantee above survives replacing every unnormalized risk by a class-normalized risk with the same constants without a new proof.
* The right side is **excess over the Bayes rule**, which is unobserved on real earthquake signals. A lower average error than one competing method does not bound the maximum disadvantage against that competitor. Neither the theorem nor the proposed training weights select a single estimate meeting both project targets.
* These are results for one price axis. They apply to ordered reports as prices vary within a deadline. They do not order the magnitudes reported as more seconds of a waveform arrive.
