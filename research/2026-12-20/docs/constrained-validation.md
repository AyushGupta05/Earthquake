# Can the required forecast error be bounded from validation data?

[Score definition](constrained-regret.md) · [Reference-sensitive decision](constrained-baseline.md) · [Exact solver](constrained-exact.md) · [Audit code](../experiments/constrained_validation.py) · [Tests](../tests/test_constrained_validation.py)

This is a statistical check of an assumption in the theory, developed after inspecting the empirical results. It addresses the same population decision. Neither empirical procedure was modified or retested. A raw test score includes irreducible variation. The required input to the solver is instead an upper bound on the **excess** conditional score. Independent repetitions at the same input let us separate these two quantities.

The calculation works on a finite known design and includes a lower bound on what any such validation procedure can report, even when the forecast is perfect. It deliberately makes no claim that the assumptions hold for the earthquake data. Coarsening an input to manufacture repeated values changes the conditional probability law and the decisions to which the calculation applies.

## Sampling assumptions and target

The deployment input law $\nu$ and the source law $\mu$ are known on finitely many inputs. Require $\nu\ll\mu$. A fixed forecast $Q_x$ is independent of $n\ge2$ validation pairs drawn independently with joint law $\mu(x)P_x(dy)$. Use the **same** conditional laws $P_x$ in deployment. Let $M=\max_x \nu_x/\mu_x$, $R=\sum_x(\nu_x/\mu_x)^2$, with zero ratios where $\nu_x=0$. All outcomes are real numbers in $[-1,1]$ and the high indicator is $J=\mathbf 1_{Y\ge0}$. The target is

$$
 Z=\sum_x\nu_x D_d(P_x,Q_x),\qquad
 D_d(P,Q)=\int_{-1}^1(F_P-F_Q)^2dt+d_P(r_P-r_Q)^2,
$$

where $w(y)=1+3J$, $d_P=E_Pw$, $r_P=E_P[w|Y|]/d_P$. The scaled and tagged training loss on the empirical grid is a separate object.

## An upper confidence bound

Write the following residual as one function and one scalar. The squared norm integrates the squared function and adds the squared scalar.

$$
 \psi_x(y)=\left(t\mapsto\mathbf 1_{y\le t}-F_{Q_x}(t),\quad
                 w(y)(|y|-r_{Q_x})\right),\qquad m_x=E_{P_x}\psi_x(Y).
$$

The residual has squared norm at most $2+16=18$. For $\theta=\sum_x\nu_x\|m_x\|^2$,

$$
 Z\le\theta=\sum_x\nu_x\left[D_0(P_x,Q_x)+d_{P_x}^{\,2}(r_{P_x}-r_{Q_x})^2\right]\le4Z .
$$

For distinct sample indices $i,j$, use

$$
 K_{ij}=\mathbf 1_{X_i=X_j}\frac{\nu_{X_i}}{\mu_{X_i}^2}
 \langle\psi_{X_i}(Y_i),\psi_{X_j}(Y_j)\rangle,\qquad
 U=\frac{1}{n(n-1)}\sum_{i\ne j}K_{ij}.
$$

Then $EU=\theta$. The sum excludes each self-pair but includes distinct observations that happen to have identical input and label. The statistic can be negative. Its expected value is zero at a correct forecast, even in the presence of outcome noise.

**Proposition.** For $0<\alpha<1$, set $A=72M/(\alpha n)$, $B=648R/(\alpha n(n-1))$, and $u=\max(U,0)$. A valid upper bound on $Z$ with probability at least $1-\alpha$ is

$$
 \widehat z = \min\{6,\ u+A/2+\sqrt{A^2/4+Au+B}\}.
$$

**Proof.** Conditioning on the first observation gives $(\nu_x/\mu_x)\langle\psi_x(y),m_x\rangle$, whose second moment is at most $18M\theta$. The kernel's second moment is at most $324R$ by summing over matching inputs. In the variance of the pair average, terms involving four different indices vanish. An identical or reversed pair contributes the kernel variance. Pairs sharing one index contribute the variance of its conditional mean. Thus

$$
 \operatorname{Var}(U)=\frac{2\operatorname{Var}(K_{12})+
 4(n-2)\operatorname{Var}(E[K_{12}\mid X_1,Y_1])}{n(n-1)}
 \le\frac{72M\theta}{n}+\frac{648R}{n(n-1)}.
$$

Chebyshev's inequality implies $\theta\le u+\sqrt{A\theta+B}$ with probability at least $1-\alpha$. Solving the quadratic when $\theta>u$ gives the formula. The truncation uses $Z\le2+4=6$, which need not bound $\theta$. This proves the result.

On that event, set the solver input $z=\widehat z$ directly. It is a deployment bound and includes the effect of the sampling design. No additional multiplier $M$ is needed. With a positive high probability and a valid fixed upper bound on that probability, the same [decision and gain proof](constrained-baseline.md) applies. A bound of one on prevalence is always available. An estimated upper prevalence limit requires its own coverage budget. Nothing in the argument authorizes choosing $Q$ using the validation outcomes.

For fixed confidence the variance inequality and the same argument in the other direction give

$$
 \widehat z = O\!\left(\min\{1,\ Z+\sqrt{MZ/n}+\sqrt R/n\}\right)
$$

with high probability, with a constant depending on the confidence levels. In particular the upper bound at $P=Q$ is of order at most $\min(1,M\sqrt N/n)$ when there are $N$ deployment inputs. This is a statement about certifying the score tolerance. A direct paired test of a single fixed action can avoid estimating a conditional score.

## Why the design size matters even at a perfect forecast

Fix $p=1/8$. For every even $N\ge2$, ratio limit $M\ge1$ and $n\ge2$, there is a design with $N$ deployment inputs for which **any** uniformly valid $1-\alpha$ upper bound on $Z$ must, at a perfect forecast, be at least

$$
 2\min\left\{p^2,\ \frac{M p(1-p)\sqrt N}{4n}\right\}
$$

with probability at least $1-\alpha-\tfrac12\sqrt{\exp(1/16)-1}>1-\alpha-0.13$. This matches the order in $M,N,n$ at fixed confidence for the worst design. It gives no optimality claim for constants or for certifying the gain directly.

**Proof.** Give each deployment input probability $1/N$ and source probability $1/(MN)$. Use an extra source-only input for the remaining probability. Outcomes are $\pm1$. Under the null, every forecast and truth has probability $p$ of $+1$. Pair adjacent deployment inputs. For each pair independently choose a fair sign $\sigma_j$ and use true probabilities $p+\sigma_j h,p-\sigma_j h$ throughout the experiment. The forecast stays fixed. Set $h^2$ equal to the minimum in the display. Every alternative has the same deployment prevalence $p$ and divergence $2h^2$ because $|Y|=1$ in both populations. The extra input is unchanged.

For two independent sign vectors $\sigma,\tau$, the null expectation of the product of their one-observation likelihood ratios is

$$
 1+\frac{2h^2}{MNp(1-p)}\sum_{j=1}^{N/2}\sigma_j\tau_j .
$$

Raise this nonnegative quantity to power $n$ and average over both sign vectors to obtain one plus the chi-squared divergence of the mixture of the sample laws from the null. Bounding $1+x$ by $e^x$ and $\cosh(t)$ by $\exp(t^2/2)$ gives an upper bound of

$$
 \exp\left(\frac{n^2h^4}{M^2Np^2(1-p)^2}\right)\le\exp(1/16).
$$

Consequently the total variation distance is below 0.13. Under the mixture an honest upper bound must be at least $2h^2$ with probability at least $1-\alpha$. Transfer that event back to the null to finish the proof. The same two-point outcome laws also have a positive ordinary gap against the zero reference. Thus knowing prevalence or ruling out threshold ties does not remove this sampling obstacle.

## Implementation and a deliberately favorable example

The [implementation](../experiments/constrained_validation.py) uses exact fractions. Inside each input, it evaluates the sum of inner products as the squared norm of the summed vectors minus the sum of their squared norms. The CDF calculation sweeps the sorted union of forecast and label knots and never constructs all sample pairs. The square root is rounded upward by the [existing solver](constrained-exact.md). It is essential that each multiplicity count real independent observations. Replicating one observation by a weight would break the proof.

~~~python
from experiments.constrained_validation import audit
from experiments.constrained_exact import Table, certify

q = Table(["1/8", "7/8"], [-1, 1], [[0, 1], [1, 0]])
for n in (1000, 10000, 100000, 1000000):
    rows = [(0, 1, n//8), (1, -1, n-n//8)]
    check = audit(q, q.x, rows, alpha="1/20")
    answer = certify(q, [-1, 1], check.upper, upper="1/8")
    print(n, float(check.upper), float(answer.lower), answer.issued)
~~~

The true law equals the forecast in this example. Prevalence is known. The baseline is wrong by two on every observation. The table uses one possible sample count vector at each size and the resulting score bound rounded upward for display. The gain uses the full-precision bound and rounds down for display. The labels are deterministic given the input, so the pair statistic is zero for every sample. The gain if the correct action is issued is two.

| Independent rows | Upper budget | Certified high gain, rounded down | Action |
|---:|---:|---:|---|
| 1,000 | 1.457799 | 0 | Retain baseline |
| 10,000 | 0.145779 | 0 | Retain baseline |
| 100,000 | 0.014578 | 0.0681 | Issue proposal |
| 1,000,000 | 0.001458 | 1.3891 | Issue proposal |

These values demonstrate how conservative the generic pipeline can be. The sample sizes are specific to this example. The observed tasks have no verified deployment gain.

The [tests](../tests/test_constrained_validation.py) compute the inner product independently via the energy identity, enumerate all 775 ordered samples at sizes two through four for a five-outcome source, compare the exact variances, check the sign-mixture likelihood identity by enumeration, check upward rounding and exercise the resulting decision.

## Precedents and limits

The ingredients have clear precedents. [Paninski](https://doi.org/10.1109/TIT.2008.928987) and [Diakonikolas et al.](https://arxiv.org/abs/1611.03579) study coincidence statistics and the cost of large discrete alphabets. [Jitkrittum et al.](https://proceedings.mlr.press/v124/jitkrittum20a.html) develop kernel goodness-of-fit tests for conditional laws. [Muandet et al.](https://proceedings.mlr.press/v124/muandet20a.html) use kernels for conditional moment testing. [Calibration tests beyond classification](https://arxiv.org/abs/2210.13355) considers probabilistic forecast calibration. The calculation here connects a design-weighted confidence bound for one conditional excess score to the existing population procedure. The collision principle and square-root dependence on alphabet size are established ideas.

Independent validation of a fixed conditional forecast, known input masses and stable conditional laws are strong assumptions. No part of the empirical benchmark supplies all three. This analysis explains one route to satisfying the score premise and the cost of demanding such information. It does not turn an observed training or test score into a safety guarantee.
