# What can training views buy under an overall MAE constraint?

[Study findings](wave-theory.md) · [Fixed simulation design](wave-theory-plan.md) · [Unknown feature directions](wave-theory-direction.md) · [Hidden labels and links](wave-theory-labels.md)

This note gives an exact result in one statistical experiment. All parameters other than a common sign are known. The construction isolates the value of training observations when the test has **one view**, a continuous label, a tail goal and a strong baseline.

## 1. Experiment

Let $H$ indicate a rare event. Each label is conditionally uniform on $[-l,0]$ for $H=0$ and $[1,1+l]$ for $H=1$, with $l=0.1$. Thus $H$ agrees with $Y\ge 0.5$. Given $H$, the exact label and measurements are independent. The base score $B$ has law $N(aH,1)$ with $a=2.5$. Training views grouped by event $e$ have observations

$$
A_{ei}=d_{ei}(\theta m H_e+U_e)+V_e+\epsilon_{ei}.
$$

* $d_{ei}\in\{-1,1\}$ is an observed loading, fixed independently of event status. It represents different responses to the same source. It is unrelated to a choice of seismic coordinate frame.
* $\theta\in\{-1,1\}$ is unknown and shared across all events. $m>0$ is the training strength. At deployment use strength $\mu>0$ with the **same sign**, unless examining a reversal.
* $U_e,V_e,\epsilon_{ei}$ are independent centered Gaussians with variances $\tau^2,\nu^2,\sigma^2$, respectively. The sum is one and $\sigma^2>0$. $U$ varies along the signal and $V$ is a removable common disturbance. All events are independent. Private noise is independent across records. Unless otherwise stated, labels and base scores are independent draws conditional on $H_e$ in each record, independent of these disturbances. Knowing the labels reveals $H_e$. Repeated exact labels can reveal event matching, which will matter in Section 5.
* The deployment prevalence is $p$. Training prevalence is $\pi_s$ where needed. At test $X=dA$ satisfies $X\mid H\sim N(\theta\mu H,1)$ independently of $B$ given $H$. The loading gives no further information. Predictions may use any measurable function of these one-view inputs. Clipping to $[-l,1+l]$ weakly improves both errors.

Use $C(f)$ for common-label MAE and $T_\theta(f)$ for high-label MAE. Overall MAE is $R_\theta(f)=(1-p)C(f)+pT_\theta(f)$. The reference $b$ is the MAE-optimal predictor using $B$ alone at $p_0=0.01$. It stays frozen when $p$ changes. Success at $\theta$ requires

$$
T_\theta(f)\le t=(1-\gamma)T(b),\qquad R_\theta(f)\le R(b)
$$

with $0<\gamma<1$. The probability in the following results concerns the **training sample and learner randomization**. Both comparisons use the resulting predictor's population risks. Averaging the risks over successful and unsuccessful model fits answers a different question.

## 2. A three-way decision before learning anything

Let $F_\theta(t)$ be the minimum overall MAE at known sign subject to the tail limit. By reflection it is the same for either sign. Let $F_*(t)$ use the equally weighted mixture of the two test laws, with both risks measured under that mixture.

| Population comparison | Best worst-case probability of success |
|---|---|
| $F_\theta(t)>R(b)$ | Zero regardless of training sample |
| $F_*(t)\le R(b)$ | One with no training data |
| $F_\theta(t)\le R(b)<F_*(t)$ | One minus the minimax error of testing the training sign |

**Proof.** Success at both signs implies success on the mixture, by linearity in the data law. Conversely a feasible mixture predictor can be averaged with its reflection $f(B,-X)$. Convexity of absolute loss makes the resulting risks at either sign no larger than the original mixture risks.

In the last case the two sets of successful predictors are disjoint. Any trained predictor gives a sign test by checking which set it belongs to and breaking failures arbitrarily. This operation uses the two known candidate laws. Test error is bounded by the training procedure's failure probability at each sign. Conversely one can test the sign and deploy its feasible predictor. This proves equality, including randomized procedures. If the relationship between training and test signs could be kept or reversed with no observable difference in training, the minimax success probability here would be one half.

### Computing the two frontiers

Given log posterior odds $z$ for the high interval, the MAE-optimal median is

$$
M(z)=
\begin{cases}
-\frac{l}{2}(1-e^z),&z<0,\\
1+\frac{l}{2}(1-e^{-z}),&z\ge 0.
\end{cases}
$$

At zero, every point in $[0,1]$ is a median. The formula follows by integrating the two uniform densities. The use of conditional medians for absolute loss is classical, as reviewed by [Gneiting](https://arxiv.org/abs/0912.0902).

For $\lambda\ge0$ define $u=\log((p+\lambda)/(1-p))$. The minimizer of $R+\lambda(T-t)$ is the median with log odds

$$
z=u+aB-a^2/2+
\begin{cases}
\theta\mu X-\mu^2/2,&\text{known sign},\\
\log\cosh(\mu X)-\mu^2/2,&\text{mixture}.
\end{cases}
$$

For the reference take $u=\log(p_0/(1-p_0))$ with the last term omitted. As $u$ increases the median increases. The high loss decreases up to the high interval's median $1+l/2$. The tail risk is continuous in $u$ by bounded convergence and the continuous base score. It tends to $l/4$. For the tested $t>l/4$, use $\lambda=0$ if feasible, otherwise increase $\lambda$ until $T=t$. The achieved overall risk equals the optimum because $R+\lambda(T-t)\le R$ on the feasible set and equality holds at this solution.

For checks, if the log odds on a common record are $Z\sim N(v,s^2)$, let

$$
J(v,s)=\frac{l}{4}[\Phi(-v/s)+M_2(v,s)]
       +(1+l)\Phi(v/s)-\frac{l}{2}M_1(-v,s),
\qquad
M_j(v,s)=e^{jv+j^2s^2/2}\Phi(-v/s-js).
$$

Here $M_j=E[e^{jZ}{\bf1}_{Z<0}]$. The conditional common loss is $l(1+e^{2Z})/4$ below zero and $1+l-le^{-Z}/2$ above zero. Thus $J$ is its expectation. The high loss uses reflected log odds. For a correct known sign put $s=\sqrt{a^2+\mu^2}$. Common and high risks are $J(u-s^2/2,s)$ and $J(-u-s^2/2,s)$. The high argument gains $2\mu^2$ if the sign is wrong. For the symmetric rule integrate conditional on $|X|$ with $s=a$ and the mixture term added to $u$.

[Frontier calculations](../results/wave/theory_frontier.csv) use root finding followed by a witness $0.0001$ higher on the log-odds scale. An upper bound on both witness risks certifies feasibility in exact arithmetic. A lower bound on the Lagrangian objective above the overall cap rules out feasibility. The mixture calculation compares adaptive quadrature against monotone lower and upper sums on 262,144 equal intervals over $[0,12]$ and includes the possible loss above 12. These are binary64 computations with a $2\times10^{-11}$ numerical margin, scaled by $1+\lambda$ for the dual. They do not certify rounding by formal interval arithmetic. The [information inequality](wave-theory-direction.md) gives a separate exclusion for the focal symmetric law.

At $p=0.01$, $\mu=0.35$ and $\gamma=0.05$, the baseline risks are 0.03377979 overall and 0.79502849 high. The most permissive new high MAE is 0.75527706. The known sign achieves overall 0.03372125 on this boundary. The mixture requires 0.03383154 up to displayed rounding. These settings are therefore in the sign-learning regime. Changing $p$ to 0.001 makes the same relative improvement impossible even at known sign. At $p=0.05$, a common policy works. This last result partly reflects a reference calibrated for a different prevalence.

### A possible confusion about 5%

For fixed correct- and wrong-sign policies with respective high MAEs $T_+$ and $T_-$ and training sign error $q$, the **mean across training** is $T_++q(T_--T_+)$. By contrast the probability of selecting a jointly passing policy in this experiment is $1-q$. Neither condition implies the other in general. For the [focal witness](../results/wave/theory_test.csv), $T_+=0.75526194$ and $T_-=0.79143909$. The mean clears the 5% target only if $q\lesssim0.000418$. The witness just barely meets the target in the correct direction. A learner with 2.386% sign error passes on 97.614% of fits but averages only about 4.89% high improvement. The optimal probability result does not optimize that training-average quantity.

For several fixed competitors whose risks are identical at both signs, the same feasibility argument replaces $R(b)$ with the lowest overall MAE and $t$ with $(1-\gamma)$ times the lowest high MAE. The two minima need not belong to the same competitor. The numerical examples in this note use one baseline throughout.

## 3. The independent unit and the value of a view

Suppose the training high flags and event correspondence are known. For an event with $n$ views let $d$ be the vector of loadings, $s=\sum_i d_i$ and $\Sigma=\sigma^2 I+\tau^2 dd^\top+\nu^2{\bf1}{\bf1}^\top$. Define

$$
q=\frac{n-s^2/n}{\sigma^2}+\frac{s^2/n}{\sigma^2+n\nu^2},
\qquad w=d^\top\Sigma^{-1}d=\frac{q}{1+\tau^2 q}.
$$

To see this, first invert on the constant vector and its orthogonal complement, giving $q$ before adding $\tau^2dd^\top$. Solving after the rank-one change gives $w$. Summing log likelihoods, the log odds under equal prior sign probabilities are $2m S$ with

$$
S=\sum_e H_e d_e^\top\Sigma_e^{-1} A_e,\qquad
S\mid (H_e)_e\sim N(\theta m W,W),\qquad W=\sum_e H_e w_e.
$$

The other observations are ancillary for the sign given the flags. A sign threshold with a fair coin for $W=0$ is Bayes and has equal errors at both signs by symmetry. It is minimax. In the sign-learning regime, optimal failure conditional on the flags is exactly

$$
Q(m\sqrt{W})=\Phi(-m\sqrt{W}).
$$

The same rule works for every flag pattern, so averaging this expression gives the exact unconditioned minimax error.

* Every event contributes at most $1/\tau^2$ when $\tau^2>0$. With $K$ rare events, failure is at least $Q(m\sqrt K/\tau)$ even with unlimited views. For failure $\delta<1/2$ we need $K\ge \tau^2[\Phi^{-1}(1-\delta)]^2/m^2$. Views from one sequence can share additional noise across events. Counting those events as independent would be optimistic.
* Equal signs give $w=n/(\sigma^2+n(\tau^2+\nu^2))$. Perfectly balanced signs give $w=n/(\sigma^2+n\tau^2)$. Balance removes $V$ but preserves $U$. The error of a new single view still includes both disturbances.
* A singleton contributes one. Among all $n\ge2$ the most information per recording is attained by a balanced pair. It is $1/(\sigma^2+2\tau^2)$, exceeding one exactly when $\nu^2>\tau^2$. With an even number of **known high** records and unrestricted independent event access, all opposite pairs or all singletons are optimal according to this comparison. The algebra is closely related to ordinary paired-design variance reduction. A pure within-event contrast discards the second contribution to $q$, and all its sign information when all loadings in an event agree.

### Unequal numbers of views

Each high event provides an estimate $d_e^\top\Sigma_e^{-1}A_e/w_e$ of $\theta m$ with variance $1/w_e$. Combining them with weights $\omega_e$ that sum to one gives variance $\sum\omega_e^2/w_e$. Cauchy–Schwarz minimizes this at $\omega_e=w_e/W$. For $K$ balanced groups and $N=\sum n_e$ high records, equal weight per record and equal weight per event give, respectively,

$$
V_{\rm rec}=\tau^2\sum_e(n_e/N)^2+\sigma^2/N,\qquad
V_{\rm event}=\tau^2/K+\frac{\sigma^2}{K^2}\sum_e1/n_e.
$$

Record weighting reduces the private-noise contribution. Event weighting reduces the shared-noise contribution. For example, give one event two views and another fourteen with $(\tau^2,\nu^2,\sigma^2)=(0.15,0.65,0.20)$. At $m=0.35$ the two weighting schemes give sign error probabilities $Q(m/\sqrt V)$ of 16.56% and 13.84%. Using the optimal weights yields 13.32%. This arithmetic example concerns **training precision**. The primary evaluation still weights every recording equally.

## 4. Choosing records before knowing the labels

Spend an even budget $N$ of recordings across events with arbitrary predetermined sizes and loadings. Only afterwards are the flags revealed, independently high per event with probability $\pi_s\in(0,1)$. A cluster of $n$ records brings one chance to encounter a rare outcome.

The following is an exact finite calculation. Use [Craig's formula for the Gaussian tail](https://www.ece.ualberta.ca/~chintha/resources/papers/1999/803580.pdf). In polar coordinates for two independent standard normals, the radial survival probability integrates over the half-plane beyond the threshold. This gives $Q(x)=\pi^{-1}\int_0^{\pi/2}\exp(-x^2/(2\sin^2 t))\,dt$ for $x\ge0$. Averaging the conditional failure gives

$$
\mathcal E=\frac{1}{\pi}\int_0^{\pi/2}\prod_e u(c_t w_e)\,dt,\quad
u(x)=1-\pi_s+\pi_s e^{-x},\quad c_t=\frac{m^2}{2\sin^2 t}.
$$

In particular, failure is at least $(1-\pi_s)^{\#\text{events}}/2$. One cannot ignore the probability of seeing no high labels.

### All designs reduce to singles and balanced pairs

Let $w_2=2/(\sigma^2+2\tau^2)$ and $D(x)=-\log u(x)$. This function is increasing and strictly concave with $D(0)=0$.

1. If $w_2\le2$, every $w_e\le n_e$. For every $c>0$, $D(c w_e)\le n_eD(c)$. Replacing each event by singletons therefore decreases the error, strictly for any repeated event.
2. If $w_2>2$, take all events of size at least two. If their total size is odd, take one existing singleton as well. The resulting $2k$ records come from at most $k$ events. In the odd case, at least one original event had size at least three, which accounts for the extra singleton. Their total weight is at most $k w_2$ by Section 3. Pad their weights with zeros to length $k$. Concavity and Jensen's inequality give $\sum D(c w_e)\le kD(c w_2)$ within this block. Thus replacing the block by balanced pairs weakly reduces the error, simultaneously for every integration angle.

It suffices to compare $k=0,\ldots,N/2$ opposite pairs and $N-2k$ singletons. The integrand is $u(c_t)^N [u(c_t w_2)/u(c_t)^2]^k$, a convex function of $k$. A mixture of the two event sizes can be strictly optimal at finite $N$. A [separate deterministic test](../tests/test_wave_theory.py) finds a four-record case where the endpoints tie and the interior wins. The main table includes enumeration checks at 2, 4, 6 and 8 records.

### A strength threshold beyond the variance comparison

For $w_2>2$, write $z=e^{-c}$. At angle $t$ a pair improves on two singles exactly when

$$
\frac{1-z^{w_2}}{1-z}> 2-\pi_s+\pi_s z
\qquad (c=c_t).
$$

There is one crossing $z_*\in(0,1)$. The left side equals $1+z(1-z^{w_2-1})/(1-z)$. The multiplier of $z$ is increasing and at least one by convexity of $z^{w_2-1}$. The right side has slope $\pi_s<1$ and the endpoint comparisons are opposite.

If $m\ge\sqrt{-2\log z_*}$, singletons are optimal at every finite budget. Strict inequality in their favor holds on a set of angles of positive measure even at the threshold. For $0<m<\sqrt{-2\log z_*}$, pairs are eventually optimal for all sufficiently large even budgets. Indeed the last increment from $N/2-1$ to $N/2$ pairs integrates

$$
u(c_t w_2)^{N/2-1}[u(c_t w_2)-u(c_t)^2].
$$

The bracket is negative near $\pi/2$. On the positive region the exponential base is uniformly smaller than on a smaller closed subinterval of that negative region. Hence the last increment is eventually negative and convexity handles all earlier increments. Equivalently the best asymptotic exponent per recording is $\max\{D(m^2/2),D(m^2 w_2/2)/2\}$, by bounding the integral from above at $\pi/2$ and from below on intervals approaching it.

This change in ordering is possible because some observations are purchased on common events. A stronger training signal makes it more valuable to find any rare event. The general optimal binary-testing exponent with selectable controls is already known from [Nitinawarat, Atia and Veeravalli](https://arxiv.org/abs/1205.0858). The finite reduction here also handles arbitrary predetermined group sizes before assigning an equal cost to a pair or two singleton events. The allocation claim excludes adaptive choice after hearing the first record.

## 5. Why acquiring views and knowing the pairing are separate advantages

Take two rare events in each independent batch. Each event has two records. All high flags are known. Write $X_i=d_i A_i$. An opposite pair has correlation $r=\tau^2-\nu^2$ after this transformation. A same-loading pair has correlation $R=\tau^2+\nu^2$. Both transformed means are $\theta m$.

**No benefit from correspondence.** If every pair has opposite loadings, the oracle statistic is the sum of all $X_i$ divided by $1+r$. Any matching preserving this layout gives the same score. Pooled records reach the oracle even when each record lacks an event ID.

**Strict benefit from correspondence.** Use loadings $(+,+,+,-)$. One uniformly random positive record $j$ pairs with the last record. The other two form a same-loading pair. All candidate assignments preserve group sizes, loading frequencies, per-group composition and high status. The grouped statistic in a batch is

$$
S_j=\frac{X_j+X_4}{1+r}+\frac{\sum_{i\ne j,\,i<4}X_i}{1+R}.
$$

When $\nu^2>0$, two assignments give nonproportional linear forms. There is an open set where the preferred signs differ. Each Gaussian density is positive there. If $f_{\theta,j}$ denotes its density, the optimal equal-prior error with matching integrates the average of $\min(f_{+,j},f_{-,j})/2$. Hidden matching instead integrates half the minimum of the two averaged densities. That quantity is pointwise at least as large and strictly larger on the open set. The assertion extends to several batches by varying one batch while keeping the others near zero. Reflection gives equal error at both signs. Thus **even the best learner** pays for losing the pairing here. An independently drawn pseudo-matching gives no extra information. This is a strict instance of [comparison of statistical experiments](https://doi.org/10.1214/aoms/1177729032).

**Centering can help or hurt.** The contrasts discard the same-loading pair. With $b$ independent batches the grouped oracle, pooled and true-centered error probabilities are $Q(m\sqrt w)$ with respective weights

$$
b\!\left(\frac{2}{1+r}+\frac{2}{1+R}\right),\quad
\frac{4b}{1+\tau^2},\quad
\frac{2b}{1+r}.
$$

An independent shuffled centered score uses the genuine opposite pair in $K\sim\operatorname{Bin}(b,1/3)$ batches. In the rest the two transformed observations come from different, independent events. Conditional error is $Q(2bm/\sqrt{2(b+rK)})$. Thus true centering beats shuffled centering for $r<0$, ties for $r=0$ and loses for $r>0$. It beats pooling exactly when $\nu^2>\sigma^2+2\tau^2$ by the displayed weights. This last threshold is stronger than the design threshold in Section 3.

For the simulation the exact hidden likelihood averages all three assignment densities independently in each batch. Its excess sign error over the oracle is

$$
E\big[|\tanh(m S)|\,{\bf1}_{\{\text{decisions differ}\}}\big].
$$

Indeed the oracle's posterior odds are $\exp(2mS)$ where $S$ sums the true batch scores. Choosing the other sign raises conditional error by the posterior probability gap. The integrand is even under reflection, so simulation at the positive sign suffices. The [table](../results/wave/theory_correspondence.csv) reports both the raw indicators and this lower-noise paired calculation. The success probability in Section 2 uses the sign error. The last two columns instead average correct and wrong deployment risks over training. The centered estimators are proxies for the effect of a contrast on a slope. They do not reproduce a particular trained encoder.

**Limits of the control.** If all continuous labels within an event were identical, a learner seeing the full labels could recover the matching by equality almost surely. The strict example uses independent within-class label variation and no other linking metadata. Shuffling that preserves high membership can also preserve all useful sign information in a balanced design. The [hidden-label analysis](wave-theory-labels.md) makes this distinction precise.
