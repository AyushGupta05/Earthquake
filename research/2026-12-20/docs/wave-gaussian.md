# How strong must a Gaussian training signal be?

A learner sees one training statistic $G\sim N(\theta s,1)$, where the strength $s\ge0$ is known and the direction $\theta\in\{-1,1\}$ is unknown. It must then make predictions from **one station at a time**. In the [fixed deployment model](wave-mean.md), there is a unique critical strength

$$
\boxed{0.555 < s_* < 0.556}.
$$

* Below $s_*$ every learner misses at least one of the two expected error requirements in at least one population.
* At $s_*$ a learner can meet both. Every successful learner must attain both limits exactly in each population.
* Above $s_*$ some learner strictly improves on both limits in each population.

The result concerns unrestricted decision rules and population risks averaged over training. It gives no success probability for a particular fit and no earthquake error estimate. The interval comes from [outward numerical bounds](../results/wave/gaussian.csv). See the [scope of the calculation](wave-blocks-plan.md), [code](../experiments/wave_gaussian.py) and [independent checks](../tests/test_wave_gaussian.py).

## 1. Keep the test law and both targets fixed

Conditional on the sign, the training statistic and the new record are independent. As in the [expected-risk example](wave-mean.md), let $P(H=1)=p=0.01$. The response is uniform on $[-0.1,0]$ given $H=0$ and equally likely to be 1 or 1.1 given $H=1$. The observed station context $Z$ is a fair sign, and its amplitude is

$$
A=aH+\theta bZ+\epsilon,\qquad a=2.5,\quad b=0.25 .
$$

Here $Z$ and the standard Gaussian noise $\epsilon$ are independent of each other and of $(H,Y)$. The learner knows both candidate laws. A prediction may use $(G,A,Z)$ with no deployment history, calibration sample or other records.

Write $R_\theta(f)=E_\theta|Y-f|$ and $T_\theta(f)=E_\theta[|Y-f|\mid H=1]$. These include the randomness of $G$, the new record and the learner. The reference is the conditional median given $A$ alone. Its overall and high errors $R_0,T_0$ are sign independent. The same rule must satisfy

$$
R_\theta(f)\le R_0,\qquad T_\theta(f)\le t=0.95T_0
\quad\text{for both }\theta.
$$

The overall comparison allows zero deterioration. The high comparison demands a 5% reduction.

## 2. Why there is exactly one crossing

Define $V(s)$ as the smallest possible maximum of the four excesses $R_\theta-R_0$ and $T_\theta-t$ over the two signs. For prior sign mean $w$ and $u\in[0,1]$, set

$$
j_u(w)=\inf_h\{(1-u)(\bar R_w(h)-R_0)+u(\bar T_w(h)-t)\}.
$$

Here $h$ uses $(A,Z)$ and the barred risks use a mixture with probabilities $(1\pm w)/2$ on the two signs. Because the high prevalence is the same in each population, both losses of a fixed rule are affine in $w$.

Under equal priors the training posterior mean is $W_s=\tanh(sG)$. The [symmetric minimax calculation](wave-order.md) gives

$$
V(s)=\max_{0\le u\le1}E j_u(W_s).
$$

For clarity, changing $(G,A,Z)$ to $(-G,A,-Z)$ exchanges the two laws and preserves $Y$. Averaging any rule with its reflection makes each sign's two risks at most the original fair-average risks, by convexity. Hence the worst-sign value equals the fair-average value. Clipping to $[-0.1,1.1]$ suffices. This bounded convex set of rules is weakly compact in the mixture input $L^2$ space. Both risks are convex and weakly lower semicontinuous, so the minimum is attained and the usual convex minimax exchange with $u$ applies. Conditional on $G$ one obtains $j_u(W_s)$. Each $j_u$ is concave and even. Uniformly bounded losses also give joint Lipschitz continuity in $(u,w)$.

For $u<1$ write $\lambda=u/(1-u)$, $\tau=\log(1+\lambda/p)$ and $\rho=e^\tau/99$. Define

$$
f_v(x)=\tfrac{1+v}{2}\phi(x-b)+\tfrac{1-v}{2}\phi(x+b),\qquad
L_v(x)=\rho\,\frac{f_v(x-a)}{f_v(x)},
$$

where $\phi$ is the standard Gaussian density. With $v=wZ$, the tilted conditional median is

$$
m_v(A)=
\begin{cases}
(L_v(A)-1)/20 & L_v(A)<1,\\
1 & L_v(A)\ge1.
\end{cases}
$$

This is the [weighted median formula](wave-mean.md) for $R+\lambda T$. The reference has $w=0,\tau=0$. Each likelihood ratio is strictly increasing since the log derivative is at least $a-2b>0$. The median is unique except on the null crossing. At the known signs $w=\pm1$ the jump locations for fixed $Z$ are $a/2+wZb-\log(\rho)/a$. They differ by $2b$. The input densities are positive in both populations. No single action function can attain both separate minima. Since the middle mixture has an optimizer, $j_u(0)>\{j_u(1)+j_u(-1)\}/2$. In particular $j_u$ is nonaffine for **every** $u<1$.

For $0\le s<s'$ couple the experiments by taking

$$
G_s=(s/s')G_{s'}+\sqrt{1-(s/s')^2}\,N
$$

with $N$ an independent standard Gaussian. Then $E[W_{s'}\mid G_s]=W_s$, and the conditional law of $W_{s'}$ has support throughout $(-1,1)$. Jensen's inequality is strict for every such $j_u$. Equality would force it to agree with a supporting line on this entire interval, and by continuity at the endpoints as well.

The remaining weight $u=1$ gives $j_1=0.05-t$, since the two high atoms are equiprobable independently of the inputs given $H=1$. This is below $-R_0$, whereas $j_0\ge-R_0$, so $u=1$ never maximizes. Taking a maximizing weight at $s'$ now proves **strict decrease** of $V$. For continuity one may use $G_s=\theta s+N$ for all $s$ and the uniform Lipschitz bound on $j_u$.

At zero signal the unique equal-mixture overall optimum is the reference, which misses the high target. Attainment gives $V(0)>0$. The finite upper witness below gives $V(0.556)<0$. Thus a unique zero exists, with feasibility at the zero by attainment. The maximizing weight there is interior. Indeed the weight $u=0$ gives zero at $s=0$ and is strictly decreasing, and $u=1$ was excluded above. At the zero any successful rule must have its positively weighted fair-average excess equal to zero. Each of the four excesses must then vanish.

## 3. How the numerical bounds are certified

We use one fixed log-odds tilt $\tau=0.24575$, giving $\lambda=0.01(e^\tau-1)$. The tilt selects a supporting loss for the lower bound and an explicit action for the upper bound. It does not change either error requirement. Floating quadrature placed the crossing near 0.5555 and helped choose the proof parameters. In preliminary calculations 24 and 32 subdivisions were too coarse for a positive lower chord bound. The certificate uses 64 subdivisions and the full remaining tail. It does not assume that the chosen tilt is optimal for either strength.

### Cell masses and posterior moments

Partition $|G|$ into intervals of length $1/16$ from zero to four, plus $[4,\infty)$. For $[x,y)$ put

$$
P_+=\Phi(y-s)-\Phi(x-s),\qquad P_-=\Phi(y+s)-\Phi(x+s),
\qquad M=P_++P_-,\quad B=P_+-P_- .
$$

Here $\Phi(\infty)=1$. Under the positive sign $P_+$ and $P_-$ are the probabilities of positive and negative observations in that magnitude cell. They exchange under the negative sign. With equal priors, $M$ is the cell mass and $B=E[|W_s|\mathbf1_{\rm cell}]$ by posterior averaging. Conditional on the cell and the observed sign of $G$, the posterior mean is $\operatorname{sign}(G)B/M$.

### Impossibility at 0.555

Set $J(w)=(1+\lambda)j_{\lambda/(1+\lambda)}(w)$. In each cell the posterior magnitude ranges between $l=\tanh(sx)$ and $h=\tanh(sy)$, taking $h=1$ in the last cell. By evenness and concavity, the cell contribution to $EJ(W_s)$ is at least

$$
\frac{hM-B}{h-l}J(l)+\frac{B-lM}{h-l}J(h).
$$

The [certified sum](../results/wave/gaussian.csv) is greater than $4.4234\times10^{-8}$. This lower bound applies even when the learner observes the exact, continuous $G$. Dividing by $1+\lambda$ gives $V(0.555)>4.41\times10^{-8}$. Thus no rule can protect the overall error and meet the high improvement at both signs.

### Feasibility at 0.556

The rule stores the signed magnitude cell. Let $q$ be the rational approximation to $B/M$ returned by the code for that cell, within $10^{-12}$. Predict $m_v(A)$ at $v=Z\,\operatorname{sign}(G)q$, with the same tilt. Assign either sign on the null event $G=0$. This rule is invariant under simultaneous reversal of $G$ and $Z$, so its fair-average risks equal those under **each** sign.

| Population comparison | Lower bound on permitted MAE | Upper bound on rule's MAE | Guaranteed slack |
|---|---:|---:|---:|
| Overall | 0.03405021150 | 0.03405017525 | $3.62\times10^{-8}$ |
| High | 0.78940211794 | 0.78939294074 | $9.17\times10^{-6}$ |

The larger excess is below $-3.62\times10^{-8}$. These are small mathematical margins in an exactly specified synthetic experiment.

### Error accounting

For a fixed clipped action either loss has slope at most $1.2/2=0.6$ in absolute value as a function of the sign mean. For the lower bound the optimized weighted loss is therefore $0.6(1+\lambda)$-Lipschitz. For the upper witness the action is held fixed at the rounded mean when comparing it under the true and rounded priors. Each error is at most $10^{-12}$ after summing with total mass one. The chord endpoints and all cell means used for the actions are rounded only after enclosing their true values. The chord weights use unrounded interval inputs.

For each rational prior magnitude, average the single-record risks over both contexts. The calculation reuses the [outward arithmetic and midpoint enclosure](wave-mean.md) with $\rho=e^{0.24575}/99$ in place of the earlier penalty's odds. The code verifies the jump lies in $[2,4]$ for every evaluation. The same derivative bounds hold because $\rho$ does not affect the derivatives of the log odds. All Gaussian CDF inputs are within the verified range $[-5,5]$. The sign-specific policy check in the tests independently integrates the original absolute loss against each actual Gaussian shift.

~~~sh
python -B -W error -m unittest discover -s tests -p 'test_wave_gaussian.py'
python -B -W error -m experiments.wave_gaussian --verify
~~~

The proof concerns only a Gaussian training experiment with this fixed one-station deployment law. A separate reduction is required to transfer any critical strength to a model with hidden links.
