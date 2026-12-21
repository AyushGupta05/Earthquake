# Can one simulated calibration set be enough?

[Estimation design](protocol-164.md) · [Numerical test](protocol-165.md) · [Earthquakes](protocol-166.md) · [Path alternative](origin.md)

A neural network gives a distribution over earthquake magnitude at each station. We can integrate the difference in absolute loss between forecasts under that distribution. We can also measure it on real data. How far should the second comparison be allowed to deviate from the first? What if the forecast is wrong about both the magnitude and the frequency of the rare events?

The statistical object here is a **vector of expected gains**, for instance one per alternative relative to the same reference forecast. The proposal uses independent simulations of the same comparison. A key detail is that the model mean is available by integration. This makes it possible to simulate **only the part of a correction that rarely matters when the model is right**. We give two different results. One characterizes all pointwise corrections of a specified form that cannot increase variance in any contrast under a correct model. The other reaches an oracle up to order $n^{-2}$ with just one extra simulation and has a sharp leading cost under a wrong model. The proofs are proposed research results for independent checking.

## 1. Two estimates with the same bias

Condition on all inputs, training data and any independent pilot randomness. Let A be the measured vector of gains and $C=E_Q A$ the exact average computed with a supplied law Q. Form $D=A-C$. Generate k independent copies $D_j=A_j-C$ from Q, independent of the observations given the inputs. Write c for a correction and $e(d)=d-c(d)$. Calculate

$$
 T_c=A-c(D)+\frac1k\sum_j c(D_j),\qquad
 T_e=C+e(D)-\frac1k\sum_j e(D_j).
\tag{1}
$$

Both have the same conditional mean even when Q is wrong. They differ by the average of the simulated discrepancies, a zero-mean control variate. In particular both are conditionally unbiased for C at a correct law, denoted the null. The correction can depend on the full panel being evaluated as well as d if the same rule is applied to each panel. For example take $c(D)$ to be D clipped at a limit based on the observed second moment in the panel. Extra information used by the correction must have the same conditional law in real and simulated panels at the null.

With actual conditional law P, the bias relative to $E_P A$ is $E_Q c(D)-E_P c(D)$. Under arbitrary P in the first expression D means the discrepancy for the law in the expectation. A correction that depends on d can have nonzero mean even under Q. Simply dropping its simulation term can therefore bias a comparison on which a forecast choice is based.

## 2. What rules can be trusted under every correct distribution?

**Theorem 1.** At a fixed k, consider a finite-valued Borel function c on a Euclidean space, common to all laws of D. The following are equivalent.

* For every mean-zero, finitely supported distribution of D, independent simulations from that law give $\operatorname{Cov}(T_c)\preceq\operatorname{Cov}(A)$.
* For some constant vector b, $c(d)=b+\alpha(d)d$ where $0\le\alpha(d)\le2k/(k+1)$ for each nonzero d, and $c(0)=b$.

The latter condition suffices also for all square-integrable laws. It still suffices if the scalar fraction depends on other measurements in the corresponding panel. The necessity is for a fixed function of d under the stated universal quantifier. A correction tailored to just one particular distribution need not have this form.

**Proof.** A constant added to c cancels. Use $c(0)=0$. At the null, by independence, the conditional covariance is exactly
$$
 V_c=\operatorname{Cov}(D-c(D))+k^{-1}\operatorname{Cov}(c(D)).
$$
For a radial correction this is bounded above by
$$
 E\left[\{(1-\alpha)^2+\alpha^2/k\}DD^\top\right].
$$
The scalar multiplier is at most one on the indicated interval.

For necessity first establish continuity at zero. Use probabilities $1/4,1/2,1/4$ on $-d,0,d$. Taking traces in $k^{-1}\operatorname{Cov}(c(D))\preceq\operatorname{Cov}(D)$ and using the two-copy variance formula gives $\|c(d)\|^2/8\le k\|d\|^2/2$. Now use probabilities p and $1-p$ on d and $-pd/(1-p)$ respectively. Divide the covariance comparison by $p(1-p)$, then let p tend to zero. Continuity at zero gives
$$
 (d-c(d))(d-c(d))^\top + k^{-1}c(d)c(d)^\top\preceq dd^\top .
$$
A vector perpendicular to d forces c(d) parallel to d. The resulting scalar inequality gives exactly the stated interval. No differentiability or distributional symmetry was needed.

There is a useful exact lower benchmark. For $\gamma=k/(k+1)$, expanding shows
$$
 V_c=\frac1{k+1}\operatorname{Cov}(D)
       +(1+1/k)\operatorname{Cov}(c(D)-\gamma D).
\tag{2}
$$
Within this class the best covariance at a correct law comes from simply averaging the observation and the k simulations. For k equal to one and arbitrary c the first formula in (1) can never go below **half** of direct conditional variance. The second formula can be zero at a correct law by always using the analytic expectation. The question is whether it can be almost that accurate while remaining robust to errors in Q.

### Practical choice

Let $V=E_Q\|D\|^2$. For the main empirical comparison take $\alpha(d)=\min(1,V/\|d\|^2)$, with zero correction when d is zero. At a small discrepancy use the model comparison plus its simulation correction. At a very large discrepancy the displacement toward the model tends to zero. This scaling resembles positive-part shrinkage, with a mean correction under Q. Theorem 1 covers $T_c$ conditional on the given law and V. It does not imply any particular worst-case guarantee for this choice. In particular, the empirical result should be compared to simply returning C and to the same shrinkage without simulation.

## 3. One-panel protection with an unknown effective sample size

Let $G_i$ be an independent vector per row conditional on the inputs, not necessarily identically distributed, and $A=\sum_i G_i/n$. Assume $\|G_i\|\le a$ at both actual and model outcomes, where $a>0$ is fixed conditionally. The supplied model generates independent rows given the inputs. For one panel form
$$
 S=\sum_i \|G_i/a\|^2,\quad h(v)=6+\log(1+v),\quad
 u(S)=\max\{v\in[0,n]: v-2\sqrt{v h(v)}\le S\}.
$$
Use the following radius and the second estimator with **one** simulation,
$$
 r(S)=\frac an\left[4+\sqrt{2u(S)h(u(S))}+\frac43 h(u(S))\right],
 \qquad c(D)=\operatorname{clip}_{r(S)}D.
\tag{3}
$$
Calculate S afresh in the simulated panel. The constants are conservative and the correction is often numerically the full discrepancy. The limit is on the real panel's part of the movement. The simulated excess can add a random amount and is analyzed below.

**Theorem 2.** Under the null, $E(T_e\mid X)=C$ and, conditionally on all inputs X,
$$
 \operatorname{Cov}(T_e\mid X)\preceq .725\,\operatorname{Cov}(A\mid X),
 \qquad
 E(\|T_e-C\|^2\mid X)\le 34 e^{-6}a^2/n^2 .
\tag{4}
$$
The second bound is below $.085 a^2/n^2$ regardless of dimension for a given norm envelope. The conditional expectation is exactly known under the model. Its sampling variation over X remains. For a deterministic envelope the unconditional mean squared error at a correct law lies between the risk of C and that risk plus $.085a^2/n^2$.

For arbitrary iid actual data with $n E_P\|G/a\|^2\le m$, using the same deterministic bound a for both sources and $m\to\infty$, the risk relative to the true unconditional target $\theta=E_P G$ satisfies
$$
 E_P\|T_e-\theta\|^2\le (2+o(1))\,a^2 m\log m/n^2.
\tag{5}
$$
The supplied model's frequency of high cases can be arbitrarily wrong. We do require the simulation to follow this supplied model and C to be its exact expectation. For independent nonidentically distributed observations the same calculation works with the average of their expectations as target and the sum of their normalized second moments as m.

### Proof of the additive bound

Condition on X and work under Q. Use units $a/n$, and write $W=nD/a$, $m_0=E_Q S$. The empirical-scale proof in [the path analysis](origin.md#3-estimating-the-scale-from-each-assignment) requires only independence and the moment envelope in the raw case. In these units we have
$$
 \begin{aligned}
 E\|W\|^4&\le4m_0+3m_0^2,\\
 P(\|W\|>t(m_0,x))&\le 2e^{-x},\quad
 t(v,x)=\sqrt{2vx}+4x/3,\\
 P(u(S)<m_0)&\le e^{-2h(m_0)} .
 \end{aligned}
$$
The last inequality is the lower-tail bound for a sum of independent variables in $[0,1]$. When $m_0=0$ the centered sum is zero. On $u\ge m_0$ the remaining norm in (3) is no larger than the positive excess over $t(m_0,h(m_0))$. Integrate the squared excess as in the path proof. On $u<m_0$ use the fourth moment and Cauchy–Schwarz. Adding the bounds gives
$$
 (n/a)^2 E_Q\|e(D)\|^2
 \le (8m_0+128/9+\sqrt{4m_0+3m_0^2})e^{-h(m_0)}
 \le17 e^{-6}.
\tag{6}
$$
Conditional on X the two excesses in (1) are independent and identically distributed at the null. This proves the additive bound and unbiasedness. Under any alternative, (6) still holds for the **simulated** excess conditional on the actual X because it was generated by Q.

### Proof of contraction for each contrast

A small absolute trace does not prove a reduction in every direction. The following argument also covers a direction of extremely small variance.

Let E be the event of nonzero excess in a real panel under Q. Condition arbitrarily on up to two of its rows, fixing their outcomes. Each fixed row contributes at most two to $\|W\|$ through its centered, normalized term. The offset four in (3) absorbs both. The remaining rows obey the same concentration inequalities, with their own second moment and an uncentered sum of squares no larger than S. The feasible upper scale using the full n and S cannot be smaller than the one for those remaining rows. Consequently
$$
 P(E\mid X,\text{any up to two rows})\le p=2e^{-6}+e^{-12}.
\tag{7}
$$
No union over the rows is needed.

Fix a linear contrast. Its value on W is a sum of centered independent scalars $Z_i$, with total variance $\sigma^2$. If $\sigma=0$ the excess contrast vanishes. Otherwise split each $Z_i$ into $B_i=Z_i1_{\{|Z_i|\le\sigma\}}$ and $H_i=Z_i-B_i$. The centered B sum has fourth moment at most $7\sigma^4$, by the variance sum and the $2\sigma$ bound on each centered term. Thus its $L^2$ norm restricted to E is at most $(7p)^{1/4}\sigma$. For the large terms, $\sum E|H_i|\le\sigma$. By (7) and independence,
$$
 E[1_E(\sum_i |H_i|)^2]\le p\{\sum_i E H_i^2+(\sum_i E |H_i|)^2\}
 \le 2p\sigma^2 .
$$
Centering these terms adds at most $\sqrt p\,\sigma$ in restricted $L^2$ norm. Since the excess is a radial fraction of the full fluctuation on E and zero otherwise, the variance of its contrast in normalized units is at most
$$
 \big[(7p)^{1/4}+(\sqrt2+1)\sqrt p\big]^2\,\sigma^2 .
$$
Two independent copies multiply this bound by two. The result is below $.725\sigma^2$. This proves the matrix inequality, including for a rank-deficient covariance.

### Arbitrary model error and sharpness

The original observation has risk at most $a^2m/n^2$. Its contribution to movement is at most $r(S)$ computed from **actual** data, and the simulated excess satisfies (6). Exactly as in [the empirical-radius calculation](origin.md#3-estimating-the-scale-from-each-assignment), $E S\le m$, $E S^2\le m^2+m$, $Eu\le(1+o(1))m$, $E u^2=O((1+m)^2)$ and $E[u h(u)]\le(1+o(1))m\log m$. The additive six affects none of these leading terms. Also $E h(u)^2=O(\log^2 m)$. The triangle inequality in mean square therefore yields (5).

The leading constant is necessary among estimators required to achieve the correct-law risk of C plus any fixed multiple of $a^2/n^2$, with the worst case including scalar absolute-error gains. Take the [signed example](origin.md#4-a-sharp-cost-tied-to-the-required-precision) at $\pi=m/n$. Under independence the true and supplied conditional means of the gain are zero at every input. Thus any eligible estimator has null risk at most a constant times $a^2/n^2$. Keep the supplied law fixed and tilt the actual label signs by $1+\rho XY$, now using $\rho=\sqrt{2(1-\delta)\log m/m}$. Neither marginal changes. The same likelihood argument with $d=m$ gives the lower constant two. This is a constrained minimax conclusion for fixed finite allowances admitting the proposed estimator. A direct measurement can have smaller worst risk if it need not approach the correct model oracle.

## 4. Related ideas and limitations

[Oberst and colleagues](https://arxiv.org/abs/2205.10467) examine combinations of a trusted noisy estimate and a potentially biased precise estimate. [Chen, Zhang and Ye](https://arxiv.org/abs/2109.10522), [Armstrong, Kline and Sun](https://arxiv.org/abs/2305.14265) and [Yao and Yin](https://arxiv.org/abs/2612.21641) study adaptive tradeoffs under different assumptions. [Li and Ignatiadis](https://proceedings.mlr.press/v267/li25ak.html) use prediction-powered adaptive shrinkage across estimation tasks. [Song and colleagues](https://arxiv.org/abs/2601.20819) analyze the relationship of prediction-powered inference to existing statistical methods. Shrinkage, Monte Carlo bias subtraction, control variates and likelihood lower bounds all have substantial prior art.

Our specific claims to check are the converse in Theorem 1 and whether a **single simulated excess** can combine simultaneous conditional covariance control, a scale-free additive bound and the sharp constrained price for arbitrary misspecification in Theorem 2. We make no priority claim for the generic operation of subtracting an estimated bias. The two theorems address different classes and cannot be interchanged. Neither proves that an action chosen after examining many noisy gains dominates its competitors on previously unseen earthquakes.
