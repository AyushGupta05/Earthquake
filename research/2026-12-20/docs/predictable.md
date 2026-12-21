# How much of the next error should we keep?

[Design](protocol-153.md) · [Estimator](../experiments/predictable.py) · [Grouped forecasts](../experiments/predictable_gains.py) · [Numerical design](protocol-154.md) · [Seismic design](protocol-155.md)

Suppose we have a model for a rare event and some independent groups of measurements. We need the expected gain of changing a decision. If the model is reliable, integrating over it avoids much of the noise in the observed gains. But if it is wrong, following it indefinitely can be disastrous. In the earthquake experiment a group is a sequence, with an arbitrary number of records from several stations. A single large earthquake can dominate a calculation based on recordings.

**Proposed answer.** Use the evidence from earlier groups to decide what fraction of the next group's discrepancy to keep. Start by relying on the supplied distribution. When the accumulated evidence makes the model look implausible, use more of the observed gains. Average the result over several orders. This can be done before a forecast is issued, using only calibration data. The test earthquake is never used as a calibration example.

This gives a proposed finite-sample **matrix** guarantee under a correct model and a sharp asymptotic price for that requirement under arbitrary misspecification. Neither the procedure nor the proof needs the covariance between records within a group. In contrast to the [pairing problem](menu-covariance.md), here we take a conditional model as given. The error being bounded is the error in **estimating gains**. A separate calculation below relates it to selecting a forecast. These results are open to independent review.

## 1. Setup

Condition on the entire fixed design. This includes candidate actions, contexts, analysis weights, the supplied laws and a group order chosen independently of the outcomes. There are $n$ independent groups. Their actual distributions need not be identical. The supplied model specifies marginal laws within each group. All dependence consistent with those marginals is allowed inside a group. Record weights $w_j$ are nonnegative and sum to one over the whole design. A group index on a sum selects the records in that group.

Let $g_j$ be a vector of gains at record j, $h_j$ its expectation under the supplied marginal and $G_i=\sum_{j\in i}w_j g_j$. Define

$$
A=\sum_i G_i,\quad H=\sum_j w_jh_j,\quad
X_i=G_i-\sum_{j\in i}w_jh_j,\quad S_t=\sum_{i\le t}X_i .
$$

The target is $\theta=E A$ under the **actual** distribution, always conditional on the design. At the null, meaning correct supplied marginals, $\theta=H$. Let $\mathcal R(L)=E[(L-\theta)(L-\theta)^\top]$. Work in a Euclidean space of any finite dimension, allowed to depend on n.

For example, compare a reference z to actions $q_k$. Use $g_k=|Y-z|-|Y-q_k|$ or $g_k=1_{\{Y\ge T\}}(|Y-z|-|Y-q_k|)$. The expected high gain is an unnormalized numerator. Use separate vectors in these experiments. A single joint guarantee across both endpoints would require putting both in the **same** vector and using one weight. The reported application makes no such joint covariance claim.

## 2. Transformation of a sequential test into an estimator

Let $E_t$ be a nonnegative supermartingale at the null with $E_0=1$ in the filtration of the groups. Put $M_t=\max_{0\le k\le t} E_k$. For any $0<\tau\le 1$ set

$$
a_i=\min(1,\tau M_{i-1}/2),\qquad
L=H+\sum_{i=1}^n a_i X_i.
$$

A hard alternative is $a_i=1_{\{M_{i-1}\ge1/\tau\}}$. Crucially, **the current observation cannot affect its own weight**. When an observation reveals a model failure it only changes the weights on later observations. Randomizing the order and averaging the estimators reduces sensitivity to which observation came first.

**Theorem 1.** For either choice, under correct supplied marginals,

$$
EL=\theta,\qquad \mathcal R(L)\preceq \tau\,\mathcal R(A).
$$

This holds simultaneously for all fixed linear contrasts, including the difference between any pair of gains. The covariance of A may be unknown, singular or identically zero. The claim holds for any convex combination of such estimators with weights fixed independently of the outcomes.

**Proof.** Each $a_i$ is measurable before group i and $E[X_i\mid\mathcal F_{i-1}]=0$. Thus cross terms in the second moment of the correction vanish by conditioning at their later index. Independence gives

$$
E[(L-H)(L-H)^\top]=\sum_i E[a_i^2]\,E[X_iX_i^\top].
$$

The maximal inequality for a nonnegative supermartingale gives $\Pr(M_t\ge u)\le1/u$ for $u\ge1$. This proves the hard version. With $c=\tau/2$, integrating the tail of $a_i^2$ gives

$$
E a_i^2\le c^2+\int_{c^2}^1 c\,z^{-1/2}\,dz
=2c-c^2\le\tau.
$$

Apply the scalar Jensen inequality to the squared error in each direction to justify averaging, even when the permutations reuse every record. The order can be fixed and the derivation does not require exchangeability. This proves the theorem.

A rule using the final maximum for every group cannot use the orthogonality argument. For a one-group example set $X=\pm1$ equally likely, $E_1=1+X$ and $\tau=1/2$. The predictable correction is $X/4$. Using the last maximum gives $1/2$ or $-1/4$ and bias $1/8$.

## 3. Ensuring recovery from a bad model

Take deterministic bounds $\|X_i\|\le b$ for every possible outcome and $E\|X_i\|^2\le v_i$ for each group under the null only. Put $V_t=\sum_{i\le t}v_i$ and $V=V_n$. If V is zero return A. At the null A then equals H almost surely. Otherwise put

$$
x=\log(8/\tau),\quad
\lambda=\frac1{\sqrt{V/(2x)}+b/3},\quad
\psi=\frac{\lambda^2}{2(1-\lambda b/3)} .
$$

Give at least half the starting weight to the process

$$
D_t=\cosh(\lambda\|S_t\|)\exp(-\psi V_t).
$$

The remaining weight may go to other tests that are nonnegative supermartingales at the null. Use the maximum of the **mixture**. This differs from taking the best test after seeing the data.

**Why D is valid.** Write $F(z)=\cosh(\lambda\|z\|)$. Its largest Hessian eigenvalue is $\lambda^2 F(z)$, since the tangential eigenvalue is $\lambda\sinh(\lambda\|z\|)/\|z\|$, with the continuous value at zero. Also $F(z+s u)\le F(z)e^{s\lambda\|u\|}$ for $0\le s\le1$. Taylor's formula with integral remainder gives for $\|u\|\le b$

$$
F(z+u)\le F(z)+\nabla F(z)^\top u+
F(z)\|u\|^2\frac{e^{\lambda b}-1-\lambda b}{b^2}.
$$

Use the continuous limit at $b=0$. The last scalar coefficient is bounded by $\psi$ by the exponential series, since $k!\ge 2\cdot3^{k-2}$ for $k\ge2$. Conditional expectation cancels the linear term and bounds the multiplier by $1+\psi v_i\le e^{\psi v_i}$. This is the classical hyperbolic-cosine argument for dimension-independent martingale concentration.

**Theorem 2.** For any actual data, under either weighting rule,

$$
\|L-A\|\le\sqrt{2Vx}+b(x/3+1).
$$

The inequality also holds for the average over orders with the same bounds.

**Proof.** If $a_i<1$, then $E_{i-1}<2/\tau$. But $E_{i-1}\ge D_{i-1}/2\ge \exp(\lambda\|S_{i-1}\|-\psi V)/4$. Hence

$$
\|S_{i-1}\|\le (x+\psi V)/\lambda=\sqrt{2Vx}+bx/3.
$$

One more increment adds at most b. Put $d_i=1-a_i$ and $d_{n+1}=0$. Summation by parts gives

$$
A-L=\sum_{i=1}^n (d_i-d_{i+1})S_i.
$$

The coefficients are nonnegative, sum to at most one and can be positive only where $a_i<1$. This proves the bound. The full correction need never activate. If a large early error is later canceled, the proof still applies. No expectation under the wrong forecast model was used.

## 4. Sharp leading constant

Consider equal contributions $G_i=g_i/n$ with $\|g_i\|\le a$ on their domains. Suppose $E\|g_i\|^2\le a^2\pi$ under both the actual and supplied laws, with $0<\pi=\pi_n\le1$, and $n\pi/\log n\to\infty$. For clustered data it suffices that each $g_i$ is a within-group convex combination and the corresponding record bounds hold. The parameter $\pi$ is a **second moment envelope**. A cap on the prevalence of actual high labels alone does not suffice. For growing dimension the bound a is for the norm of the vector, not a single coordinate.

Fix $r>0$. Among estimators satisfying Theorem 1 with $\tau=n^{-r}$ for every null in the class, the minimum worst-case trace risk over all actual and supplied laws in the class is

$$
(2r+o(1))\,a^2\pi\,\log n/n .
$$

The dimension can be arbitrary. If the requirement permits any fixed positive multiple of $n^{-r}$ the leading constant is unchanged.

**Upper bound.** Take $V\le a^2\pi/n$ using the supplied second moments and $b\le 2a/n$. For example, when the group is one observation use the supplied centered moment. For multiple records the next section gives a computable envelope. The trace risk of A is at most $a^2\pi/n$ by independence. By the triangle inequality in mean square and Theorem 2,

$$
\sqrt{\operatorname{tr}\mathcal R(L)}
\le a\sqrt{\pi/n}(1+\sqrt{2x}) + (2a/n)(x/3+1).
$$

The second term is smaller order than the leading term and $x=r\log n+O(1)$. A loose analyst-supplied bound V need not achieve the sharp constant. This rate statement assumes the displayed choice or a tighter valid bound.

**Lower bound.** It suffices to use one coordinate. The supplied law for $g_i/a$ assigns probability $\pi/2$ to each sign and $1-\pi$ to zero. Perturb the probabilities to $\pi(1\pm\rho)/2$. This can be realized by a high-label absolute-error contrast between z and $z+a$, with a cutoff below z. Use one outcome below the cutoff, a second in the interval from the cutoff to z, and a third above $z+a$. The second and third give $-a$ and $a$. The masses may also be spread continuously within these three regions.

The target moves from zero to $\theta=a\pi\rho$. For fixed $0<\delta<1$, choose $\rho=\sqrt{2r(1-\delta)\log n/(n\pi)}$. Under the perturbed law the log likelihood ratio of all n records has mean $[r(1-\delta)+o(1)]\log n$ by Taylor expansion of

$$
n\pi\{(1+\rho)\log(1+\rho)+(1-\rho)\log(1-\rho)\}/2
$$

and variance $O(n\pi\rho^2)=O(\log n)$. Its probability of exceeding $r(1-\delta/2)\log n$ therefore vanishes. Under the supplied law, Markov's inequality and the required null risk bound give $\Pr_0(|L|>\epsilon\theta)=O(n^{-r}/\log n)$ for fixed $\epsilon>0$. On the low likelihood event the change of measure multiplies this probability by at most $n^{r(1-\delta/2)}$. Add the vanishing probability of its complement under the perturbation. The perturbed law therefore has $|L|\le\epsilon\theta$ with probability tending to one. Squared error is then at least $(1-\epsilon)^2\theta^2$. Let $\epsilon,\delta$ decrease to zero after the limit. This proves the stated lower constant uniformly over estimators.

The logarithm is the price of demanding large variance reduction when the model happens to be correct. Without that requirement one can simply use A. With exactly zero allowable error at the supplied law any estimator must equal H almost surely there, hence also on every absolutely continuous alternative. A nonzero budget is essential for recovery.
## 5. Computation for a set of magnitude forecasts

For record j let $d_j=\|q_j-z_j\mathbf1\|$. The reverse triangle inequality gives $\|g_j\|\le d_j$ and for the high gains this vanishes below the cutoff. If $p_j$ is the supplied probability of reaching the cutoff (one for ordinary gains), then

$$
E\|g_j-h_j\|^2\le p_jd_j^2-\|h_j\|^2.
$$

The triangle inequality in mean square justifies

$$
v_i=\left(\sum_{j\in i} w_j\sqrt{(p_j d_j^2-\|h_j\|^2)_+}\right)^2,
\qquad b=\max_i\sum_{j\in i}w_j(d_j+\|h_j\|).
$$

No simulation of a joint earthquake is needed. This can be conservative when many stations have different conditional distributions. With equal group weights and record envelopes $p_jd_j^2\le a^2\pi$, it satisfies the upper bound in Section 4. For other weights use Theorem 2 directly. The squared group weights can dominate V. More recordings from the same earthquake need not add independent information.

A second source of evidence comes from binary events with model probability u. For a realized indicator I and fixed $c>0$, $c^I/(1+(c-1)u)$ has expectation one at the null, including $u=0,1$. A convex average of factors over the records in a group has the same property for any within-group dependence. Multiply these group averages as groups arrive. The [numerical design](protocol-154.md) uses eighteen such tests. Some use thresholds on the probability integral transform, which require a continuous supplied law or an appropriate treatment of atoms. The supplied histograms use a uniform law within each bin. If the **actual** catalogue has rounded or discrete magnitudes that is one reason to question the null. Marginal PIT uniformity alone does not validate the conditional hypothesis.

Per group order the arithmetic for the sequential estimator is linear in the number of groups times the number of actions and tests. The mixture can be evaluated with log-sum-exp. We use 16 orders and the independently calculated [posterior gain integrals](../experiments/exchange_numeric.py). A second implementation of the original observed and integrated gains checks their units and alignment. The neural computation at issuance is unchanged.

## 6. What the estimation result buys a decision

Here is one sufficient condition for a two-objective improvement on a fixed design. Let the two gain tables be accurate in maximum absolute error to $\epsilon_o,\epsilon_h$. These bounds must include any rounding. Every convex combination of the columns has the same error bounds. The [selection rule](../experiments/landmark.py) maximizes the product of the squared ordinary gain and the high gain among combinations having both estimated gains nonnegative, including the original reference. Let its attained product be P and the largest nonnegative entries in the two estimated tables be $B_o,B_h$.

If $P>\max\{\epsilon_o^2 B_h,B_o^2\epsilon_h\}$ then **both true gains are strictly positive**. Indeed an estimated ordinary gain at most $\epsilon_o$ would make the first product an upper bound. The second product rules out the corresponding high gain. The predicted point is the average of the two selected actions, with the selected weights. Convexity of absolute error means its gain is at least that of drawing the actions at random. A simpler test is to check the two actual estimated margins against their error bounds. To translate an expected high numerator into conditional high MAE the high probability must be positive. If the whole estimated high vector vanishes, selecting on ordinary gain alone gives no such guarantee.

One way to control simultaneous error is $\Pr(\max_k |L_k-\theta_k|>\epsilon)\le \operatorname{tr}\mathcal R(L)/\epsilon^2$, applying the union bound to the two vectors. Theorem 1 controls this under the supplied model. Under a wrong model one can combine Theorem 2 with a concentration bound for A since $\|L-\theta\|\le\|L-A\|+\|A-\theta\|$. These can be too loose to certify any gains. One cannot use the variance of an isolated coordinate **after** searching a menu without accounting for this search.

There is a more basic obstacle in the application. When several stations report **exactly the same catalogue label**, that random variable has only one conditional distribution given all their covariates. Different station-specific forecasts cannot all equal it if they disagree. Good calibration given each station separately does not fix this incompatibility. Theorem 1 permits arbitrary dependence when the supplied marginals are correct, which is a substantive requirement. For the seismic use the bound is a design motivation, not a claim of exact conditional validity.

Our application has fitted candidates. Even if the calibration groups are independent conditional on each block's frozen predictors, the three fits use overlapping data. The conditional mean of a refitted action can change. Annual transfer can change the target distribution. The bounded-design comparison above **does not certify** any of those tests. A later test earthquake remains outside the decision fit and has to be scored directly.

## 7. Relationship to existing work

| Prior result | What it supplies or challenges |
|---|---|
| [Howard et al.](https://arxiv.org/abs/1808.03204), [Martinez-Taboada and Ramdas](https://arxiv.org/abs/2409.06060) | Time-uniform martingale concentration and vector Bernstein bounds. Our proof uses known upper second moments. Neither the hyperbolic cosine nor the maximal inequality is proposed as new. |
| [Waudby-Smith and Ramdas](https://arxiv.org/abs/2010.09686), [Kilian et al.](https://arxiv.org/abs/2605.07964) | Confidence sequences using betting, including prior assistance. We use one specified model to reduce the variance of a point estimate under that model. |
| [Arnold, Henzi and Ziegel](https://arxiv.org/abs/2109.11761), [Podkopaev and Ramdas](https://arxiv.org/abs/2110.06177) | Testing calibration and monitoring risk over time. These predate using forecast errors to accumulate sequential evidence. |
| [van der Pas and Grünwald](https://arxiv.org/abs/1408.5724) | Switching, optional stopping and risk in nested model selection. The switch idea has substantial precedent. Here a switch determines which future residuals enter a single estimator. |
| [Armstrong, Kline and Sun](https://arxiv.org/abs/2305.14265), [Yao and Yin](https://arxiv.org/abs/2612.21641) | Adaptation to model bias and structural uncertainty with efficiency and worst-case goals. Their oracle-relative problems are important competitors. |
| [Li et al.](https://proceedings.mlr.press/v267/li25ak.html) | Adaptive shrinkage of prediction-powered estimators across multiple problems. That framing is distinct from assuming correct marginal laws for one fixed design and constraining its whole covariance matrix. |
| [Brown and Low](https://doi.org/10.1214/aos/1032181166), [Duchi and Ruan](https://proceedings.mlr.press/v130/duchi21a.html) | Risk constraints at one distribution as a tool to prove lower bounds elsewhere. The likelihood argument uses this tradition. |

The proposed contribution is the transformation of a model check into a predictable correction with a prescribed **fraction of an unknown error matrix**, its pathwise recovery bound, and a matching leading constant under misspecification. Each of the individual tools has precedents. This search does not establish priority, and the combination still needs comparison with other recent or unpublished constructions. A successful point estimate alone would not settle whether it is useful for earthquake decisions.
