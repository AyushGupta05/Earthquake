# Can a fixed rare-target objective compare information?

[Scope of this proof](wave-order-plan.md) · [Exact arithmetic](../experiments/wave_order.py) · [Tests](../tests/test_wave_order.py) · [A particular training experiment](wave-uniform.md)

**A pass or fail on one dataset says little about the general value of a training signal. Requiring that an alternative always be able to match a success is an extremely strong demand.** In a symmetric two-population problem the demand recovers the classical Blackwell comparison of information, even when we fix rare prevalence at 1%, the required rare MAE improvement at 5%, the overall tolerance at zero and the reference at a unique conditional median. Only the prediction task changes.

We first describe the exact two-objective decision, then give a small family that can distinguish any violation of the information ordering. The explicit reduction is the part to assess for originality. Binary experiment comparison, the posterior characterization, weighted medians and the positive-part representation all have precedents.

## 1. What a training experiment means

A sign $\theta\in\{-1,1\}$ indexes the two possible populations. A training experiment $\mathcal E$ supplies data $D$ with law $P_\theta$ on a standard Borel space. We call it symmetric when a measurable involution exchanges its two laws. A prediction task supplies a single observation $X$ in a standard Borel space and a bounded response $Y\in[0,1]$. Their joint distribution is independent of $D$ given $\theta$. A rule $f(D,X)$ is fixed before observing any deployment labels or any other deployment records. The two laws and the relation between training and deployment are known. This is an information comparison between all possible rules.

Use $H=\mathbf1_{\{Y\ge1/2\}}$ with $P_\theta(H=1)=p$ under both signs. For fixed $\theta$ let $R_\theta=E_\theta|Y-f|$ and $T_\theta=E_\theta[|Y-f|\mid H=1]$. They average over training data, a new record and any learner randomization. Predictions can be clipped to $[0,1]$. The benchmark $f_0$ is the lower conditional median given $X$ under the fair mixture of the two populations, without $D$. This convention fixes the choice even at a tie. The target is

$$
R_\theta(f)\le R_\theta(f_0),\qquad T_\theta(f)\le(1-c)T_\theta(f_0)
\quad\text{for each }\theta.
$$

We use symmetric prediction tasks. There is a measurable involution on $X$ exchanging the two joint laws while leaving $Y$ unchanged. The lower median is invariant almost surely under this exchange, so the reference risks $R_0,T_0$ are common to both signs. Success for the fair average is equivalent to existence of a rule successful under both signs. Average any candidate with its reflected version and use convexity of both losses. The rule may depend on the known task. The comparison does not require a single decision function to work for different tasks.

With a fair prior on $\theta$, write $W=E[\theta\mid D]$. Its distribution is symmetric. Define

$$
C_{\mathcal E}(t)=E[(W-t)_+].
$$

The [binary comparison theorem](https://www.vmsta.org/journal/VMSTA/article/99/read) yields

$$
\mathcal E\succeq\mathcal F
\quad\Longleftrightarrow\quad
C_{\mathcal E}(t)\ge C_{\mathcal F}(t)\ \text{for all }0\le t\le1.
$$

Here $\succeq$ means that the observations of $\mathcal F$ can be simulated from those of $\mathcal E$ by a random transformation independent of the true sign. To see why the posterior curves suffice, conditional averaging under a garbling gives the convex order by Jensen. Conversely these positive parts generate all convex functions by approximation with convex piecewise linear functions, using $E W=0$ and $C(-t)=C(t)+t$. In a binary experiment the posterior is sufficient, and convex order of posteriors gives a mean-preserving coupling in which the less informative posterior is the conditional mean of the more informative one. Simulate the less informative posterior using that coupling and then its data given that posterior. The sign-specific laws are preserved because their densities relative to their mixtures are $1\pm W$.

## 2. What part of that curve matters to one task?

For $0\le u\le1$, let $b_u(Y)=1-u+uH/p$. For prior sign mean $w$, define the smallest weighted excess over the reference requirements by

$$
J_u(w)=\inf_h E_w[b_u(Y)|Y-h(X)|]-(1-u)R_0-u(1-c)T_0 .
$$

The optimizing $h$ is any weighted conditional median. Both expected requirements are attainable if and only if

$$
\max_{0\le u\le1} E[J_u(W)]\le0. \tag{1}
$$

Indeed the left side is the minimum over $f(D,X)$ of the larger of the two fair-average excess losses. Write the larger as a maximum over convex combinations. To exchange the minimum and maximum, the functions taking values in $[0,1]$ form a weakly compact convex subset of $L^2$ of the joint mixture input law. Each risk is convex and norm continuous by bounded weights, hence weakly lower semicontinuous. The expression is affine and continuous in $u$, so the minimax theorem applies. For fixed $u$, conditioning on $D$ gives $J_u(W)$. Conditional independence is essential here. A measurable median may be obtained from the lower conditional quantile, setting the action to zero where total conditional weight vanishes. Compactness gives attainment, including at a boundary. Symmetrization finishes the proof.

There is also an exact formula for the value of a signal. Let $\nu$ be the mixture law of $X$. Let $d_\pm(x,z)$ be densities with respect to $\nu$ of the signed measures

$$
E_{\pm}[b_u(Y)(2\mathbf1_{\{Y>z\}}-1)\mathbf1_{\{X\in dx\}}].
$$

Choose jointly measurable versions by multiplying each sign's marginal density of $X$ relative to $\nu$ by the integral of the weighted sign at cut $z$ under its regular conditional law for $Y$ given $X$. Write $m=(d_++d_-)/2$, $v=(d_+-d_-)/2$. Absolute loss integrates classification error over cuts $0\le z\le1$. At each cut the weighted median chooses the lower-cost side, so the optimized loss equals one half of one minus the integral of $|m+w v|$ over $\nu(dx)\,dz$. The normalizing one follows from $E_\theta b_u(Y)=1$. By symmetry of $W$, the average of $|m+Wv|$ equals the average of $\max(|m|,|Wv|)$. Hence

$$
J_u(0)-E[J_u(W)]
=\frac12\int_{|v|>0}|v|\,E\!\left[(|W|-|m|/|v|)_+\right]\,\nu(dx)\,dz . \tag{2}
$$

For nonnegative thresholds $t$, $E[(|W|-t)_+]=2C_{\mathcal E}(t)$. Formula (2) weights portions of the posterior curve according to the task. If both sign worlds prefer the same side of almost every cut, then $|m|\ge|v|$ and the information has zero value for this particular weight. Extra information about the sign can matter only where the two worlds disagree about what to predict. Equations (1) and (2) are exact for this expected-risk setting.

## 3. A fixed-target family is already sufficient

**Theorem.** Fix any $0<p\le1/4$ and $0<c\le1/2$. For symmetric binary training experiments on standard Borel spaces, $\mathcal E\succeq\mathcal F$ if and only if, in every symmetric one-record prediction task described above, the existence of a successful rule using $\mathcal F$ implies existence of one using $\mathcal E$. For the converse it suffices to allow four observable input values, a continuous conditional density for $Y$ on $[0,1]$, and a unique sign-mixture conditional median. The marginal laws of $X$ and $Y$ separately can be identical across the two signs.

If there is a garbling, simulate $\mathcal F$ from $\mathcal E$ and apply the successful rule. Taking its conditional mean over the simulation removes the extra randomness by Jensen. We prove the converse by constructing a task for every failed posterior inequality.

### Extract a separating threshold

Suppose for some $0\le t<1$ that $C_{\mathcal E}(t)<C_{\mathcal F}(t)$. Write

$$
a=\Pr(W_{\mathcal F}>t),\quad \eta=\frac{C_{\mathcal F}(t)-C_{\mathcal E}(t)}{2},\quad
r=t+\frac{C_{\mathcal F}(t)+C_{\mathcal E}(t)}{2a}.
$$

Then $0<a\le1/2$, $0<\eta\le1/4$ and $t<r<1$ since $C_{\mathcal F}(t)\le(1-t)a$. Use constants $\alpha=c/2$, $\beta=c-\alpha(1+r)a$ and $\gamma=1-\alpha-\beta$. Here $\beta>\alpha>0$ and $\gamma>0$.

### Define four input values and a binary response

First use the high flag $H$ as the outcome. The following table defines the complete test law. The challenge group has two equally probable inputs indexed by a fair sign $P$. Draw $X$ independently of training and the population sign.

| Observed input | Mass | Conditional high probability |
|---|---:|---:|
| Near tie | $N=2p\beta+p\alpha\eta$ | $p\beta/N$ |
| Challenge, $P=+1$ | $M/2$ | $(1+\theta)/[2(1+r)]$ |
| Challenge, $P=-1$ | $M/2$ | $(1-\theta)/[2(1+r)]$ |
| Remaining input | $L=1-M-N$ | $p\gamma/L$ |

Use $M=2p\alpha(1+r)$. The high rate is $p$ at both signs. The last conditional probability is smaller than $1/[2(1+r)]$, because

$$
L-2p\gamma(1+r)
=1-2p[1+r(1-\beta)]-p\alpha\eta
>1-4p+p(2\beta-\alpha\eta)>0 .
$$

All pooled conditional high probabilities are strictly below one half. Thus the binary reference is uniquely zero, with $R_0=p$ and $T_0=1$. The test involution interchanges the two challenge inputs.

### Rule using the stronger signal at this threshold

For a rule using either experiment, take expectations under the fair prior. Write

$$
x=\frac{E[f\mathbf1_{\{X\ne\text{near tie}\}}]}{M},
\qquad b=\frac{E[PWf\mathbf1_{\{\text{challenge}\}}]}{M}.
$$

The input sign $P$ is used only on the challenge. The rule for $\mathcal F$ predicts one on the near tie, one on a challenge if $PW_{\mathcal F}>t$, and zero otherwise. Thus $x=a$ and $b=ta+C_{\mathcal F}(t)=ra+\eta$. Against the zero reference, predicting one on the near tie costs $p\alpha\eta$ in overall error and saves $\beta$ in conditional high error. The challenge changes the overall risk by $2p\alpha(rx-b)$ and saves $\alpha(x+b)$ in conditional high error. Consequently

$$
R-p=-p\alpha\eta,\qquad T-(1-c)=-\alpha\eta .
$$

This rule is invariant under the two simultaneous reflections, so the same strict savings hold under each sign.

### Lower bound for every rule using the weaker signal at this threshold

Take any rule for $\mathcal E$, allowing fractional predictions. On the near tie the overall cost is nonnegative and the high error saving is at most $\beta$. On the remaining input the high probability is at most $1/[2(1+r)]$. For $0\le f\le1$, the change in expected binary absolute error at a given input is $f(1-2\Pr(H=1\mid D,X))$. This gives

$$
R-p\ge 2p\alpha(rx-b),\qquad
T-(1-c)\ge\alpha[(1+r)a-x-b].
$$

On a challenge, $PW$ has the same distribution as $W$. Since $t\ge0$, the positive-part inequality gives

$$
b\le tx+C_{\mathcal E}(t)=t(x-a)+ra-\eta .
$$

It follows that

$$
\begin{aligned}
R-p&\ge2p\alpha[(r-t)(x-a)+\eta],\\
T-(1-c)&\ge\alpha[(1+t)(a-x)+\eta].
\end{aligned}
$$

If $x\ge a$ the overall requirement fails. If $x\le a$ the high requirement fails. Either failure on average precludes a joint pass for both signs. Equivalently, with $\lambda=2p(r-t)/(1+t)$ the weighted excess satisfies

$$
R-p+\lambda[T-(1-c)]\ \ge\ 2p\alpha\eta(1+r)/(1+t)>0.
$$

### Continuous targets

Draw a fresh independent $U$ with density $6u(1-u)$ on $[0,1]$. Set

$$
\epsilon=p\alpha\eta/4,\qquad Y=(1-\epsilon)H+\epsilon U .
$$

The high threshold $1/2$ still recovers the flag perfectly. Each conditional density is continuous including the endpoints of its support. The pooled conditional median lies uniquely in $(0,\epsilon)$ because the lower interval has probability strictly greater than one half. For any fixed rule both MAEs move by at most $\epsilon$. Each reference error moves by at most $2\epsilon$ after updating the median. Hence each excess moves by at most $3\epsilon$. This preserves the strict success for $\mathcal F$ and the failure for $\mathcal E$, even if its rule is designed for the smoothed task. The theorem follows.

## 4. A check with crossing experiments

Consider two ways to learn the sign. One reveals it perfectly with probability 0.2 and supplies no information otherwise. The other always supplies a sign that is correct with probability 0.75. For $t\in[0,1]$, the curves are $0.1(1-t)$ and $(0.5-t)_+/2$. Their crossing gives two tasks with the **same** 1% prevalence and 5% goal. Each experiment succeeds where the other provably cannot.

| Cut | Successful signal | Overall saving | High saving beyond 5% | Best weighted excess for the other signal |
|---:|---|---:|---:|---:|
| 0 | Noisy sign | 3/160000 | 3/1600 | 111/1600000 |
| 1/2 | Occasional reveal | 1/160000 | 1/1600 | 1/48000 |

These are the binary-stage gaps before smoothing. In the last column the optimum equals the displayed dual lower bound plus $\min(p\alpha\eta,\lambda\beta)$. Indeed the remaining input is never selected, the challenge takes $PW>t$ and the near tie can either incur its overall cost or give up the high saving. The [code](../experiments/wave_order.py) uses rational arithmetic. The [tests](../tests/test_wave_order.py) also enumerate all endpoint policies for both examples. They check the inequalities on a grid of finite experiments, including $p=1/4,c=1/2$.

~~~sh
python -B -W error -m experiments.wave_order
python -B -W error -m unittest discover -s tests -p 'test_wave_order.py'
~~~

## 5. Precedents and limits

[Blackwell](https://digicoll.lib.berkeley.edu/record/112749/files/math_s2_article-08.pdf#page=1) established the decision-theoretic framework. [Gushchin and Borzykh, Proposition 2](https://www.vmsta.org/journal/VMSTA/article/99/read) describe comparison of binary experiments. [Leskelä and Vihola](https://arxiv.org/abs/1404.0999) discuss the martingale characterization of convex order. [Alsan](https://arxiv.org/abs/1312.3876) describes the symmetric convex order and equivalence to degradation for symmetric binary channels. [Reid and Williamson](https://www.jmlr.org/papers/v12/reid11a.html) develop the representation of information and binary decision risks through elementary losses.

The specific claim here is that an implication involving just **one fixed pass criterion**, over a small class of regression tasks, detects every crossing relevant to the symmetric binary order. The construction allows the input probabilities and conditional response laws to vary with the experiments. It uses a population with two separated response intervals and tiny margins. It does not require the training and prediction distributions to coincide. It assumes the learner knows both possible worlds, and the same hidden sign connects training to deployment. Allowing access to a calibration stream, changing the reference, or imposing a fixed smooth family of response laws changes the problem.

The result does not rank two practical methods on one catalogue. It does explain why assigning a single value to the number of repeated views or the average accuracy of a training signal can be misleading. For one task, the relevant part of the signal depends on where the two candidate worlds favor different predictions, as in (2). The [hidden-link example](wave-uniform.md) supplies a separate calculation where one fixed population model and one fixed assessment task already distinguish access to event correspondence.
