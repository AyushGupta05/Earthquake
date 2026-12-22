# Can a positive gain over this particular baseline be certified?

[Constrained regret](constrained-regret.md) · [Mass near the cutoff](constrained-margin.md)

Choosing a good action and certifying an improvement are different statistical problems. The benchmark asks expressly for improvement relative to a specified reference. The following result studies that second question. It is a statement about information in population scores. It introduces no further model in the experiments.

## Main claim

Retain the finite design, bounded labels, information set and parameters from the [first theorem](constrained-regret.md). Write

$$
 G_P=H_P(b)-V_P(b).
$$

A certificate reports a nonnegative number $L$ and an action $a$ based only on the supplied information. For **every** law consistent with that information it must satisfy

$$
 A_P(a)\le A_P(b),\qquad H_P(a)\le H_P(b)-L.
$$

The pair $(0,b)$ is always allowed. Measure the amount of improvement left uncertified by $G_P-L$. Take the infimum over valid procedures and the supremum over problem instances as in the previous theorem. This definition simultaneously requires a feasible action and a lower bound on its gain.

**Proposed theorem.** The minimax missed gain is of order
$\min\{1,\ B+\sqrt z/g\}$ where $z=M\delta$. The same order holds for minimax absolute error in estimating $G_P$ without an action requirement. As before $0<\pi\le1/8$, $0<g\le1/16$, $z>0$. The margin column uses only $\Pr_{\nu P}(|Y|\le r)\le C r^\alpha$ for $0<r<1$, $0<\alpha\le1$, $C\ge 4^\alpha$. Define

$$
 R=C^{1/(2\alpha+1)}z^{\alpha/(2\alpha+1)},\qquad
 S=C^{(\alpha+2)/(3\alpha+2)}z^{2\alpha/(3\alpha+2)} .
$$

| Forecast information | $B$ without a margin | $B$ with a margin |
|---|---|---|
| CRPS | $1$ | $R/\pi$ |
| CRPS with weighted distance | $1$ | $\min(R,S)/\pi$ |
| CRPS with cutoff Brier | $\sqrt z/\pi$ | $\sqrt z/\pi$ |
| Relative entropy | $\sqrt{z/\pi}$ | $\sqrt{z/\pi}$ |

Every lower bound uses two truths with the same inputs to the procedure, one with **exactly zero** available gain and one with positive gain of the stated order. Thus a procedure that correctly refuses to certify positive gain when there is none must sometimes abstain at a positive gain of that size. For $g_P=0$ the earlier tie construction gives an order-one obstruction even with relative entropy and a margin.

For fixed positive $\pi,g$, the weighted distance supplement permits vanishing constrained regret without a margin. It does not permit a uniformly consistent estimate of the improvement. Under the margin condition, when $0<\alpha<1$ and $C$ is fixed, the exponent $2\alpha/(3\alpha+2)$ for certification is strictly smaller than $(\alpha+1)/(\alpha+4)$ for constrained regret. These coincide at $\alpha=1$. The ordinary-risk and high-risk objectives themselves have not changed.

## A valid certificate and its error

Set $e=\sqrt{2z}$. Let $\widetilde H_Q$ denote the forecast's high contribution divided by $\pi$ for the first three scores. Use the forecast's own high probability as divisor for relative entropy. Let $U$ be a known upper bound on $\sup_a|H_P(a)-\widetilde H_Q(a)|$ uniform over all possible truths.

Minimize $\widetilde H_Q(a)$ under $A_Q(a)\le A_Q(b)-2e$. If this is infeasible return $(0,b)$. Otherwise form $D=\widetilde H_Q(b)-\widetilde H_Q(a)$ and issue the minimizer with $L=D-2U$ if this number is positive. Return $(0,b)$ in all other cases. The uniform error bounds imply validity. For $4e\le g$, the witness from the first proof passes the tightened constraint, and by the same convexity argument its true high risk is at most $V_P+8e/g$. It follows that

$$
 D\ge G_P-8e/g-2U,\qquad 0\le G_P-L\le8e/g+4U .
$$

Otherwise missed gain is bounded by two. This gives the upper bound on estimation error as well. For $z\ge1$ use the trivial certificate.

**Obtaining $U$.** The earlier proofs give $\sqrt{2z/\pi}$ under relative entropy, $(e+\sqrt z)/\pi$ for the Brier supplement and $(e+2R)/\pi$ for CRPS under a margin. The last also works with the distance supplement. For both unrestricted order-one entries, $(0,b)$ suffices for the order claim.

For the remaining improvement use $m=m_{Q_x}$, $\Delta_x=|s_{P_x}-s_{Q_x}|$, the [margin proof](constrained-margin.md) and $E_\nu(m\Delta_x)^2\le121z$. For $0<u<1$,

$$
 \nu(m<u)\le8Cu^\alpha+2z/u^2,\quad
 E_\nu[1_{\{m\ge u\}}/m^2]\le32Cu^{\alpha-2}+z/u^4 .
$$

The explicit constants follow by summing the two geometric series from that proof. On $m<u$, apply its CRPS smoothing argument with radius $u^2$ and integrate only on these inputs. This costs at most $C u^{2\alpha}+\sqrt{z\nu(m<u)}/u$. On $m\ge u$ use Cauchy–Schwarz with the second displayed moment. Thus

$$
 E_\nu\Delta_x\le C u^{2\alpha}
 +\sqrt{8z C u^{\alpha-2}+2z^2/u^4}
 +11\sqrt{32z C u^{\alpha-2}+z^2/u^4}.
$$

Choosing $u=(z/C)^{1/(3\alpha+2)}$ bounds this by $70S$. In particular, $U=(e+\min(2R,70S))/\pi$ works. There is no restriction on the baseline action. That freedom is the reason the interval restriction from the regret proof is insufficient here.

## Paired lower bounds

Use the same source dilution as before, which preserves the deployment design and divides its score by $M$. The procedures see the same global high prevalence, even in the forecast. If the two possible gains are $0$ and $\gamma$, any valid certificate must give $L=0$ in both worlds, and any numerical estimate incurs absolute error at least $\gamma/2$ in one of them.

**Near-optimal ordinary prediction.** Take two equally likely inputs. At each use masses $1/2+s_i,1/2-s_i-\pi,\pi$ at $-1,-1/4,1$ respectively. Use $s_1=s_2=2g$ in the first world and forecast. In the second change only $s_2$ to $2g+h$ where $h=\min(g/2,\sqrt{z/6})$. Probabilities are nonnegative. The second-input CRPS divergence is $3h^2/4$, the distance term adds at most $9h^2/16$, and the Brier term vanishes. Conditional KL is at most $6h^2$ by the chi-squared bound and the two forecast probabilities being at least $1/2$ and $1/4$.

Set $b=(-1/2,-1/2)$ and let $l_i=a_i+1$. The population ordinary cost above its minimum is $\sum_i s_i l_i$ for $0\le l_i\le3/4$ and at least that outside. Conditional high improvement over the baseline is $(l_1+l_2-1)/2$. The baseline ordinary gap is $(s_1+s_2)/2\ge g$. In the first world the ordinary constraint forces $l_1+l_2\le1$ and the gain is zero. In the second world take

$$
 l_1=3/4,\qquad l_2=1/2-\frac{2g}{4(2g+h)}.
$$

This exhausts the ordinary budget and improves high error by $h/[8(2g+h)]$. The construction obeys the margin condition and gives the ordinary-room term.

**Prevalence for CRPS, Brier and logarithmic loss.** The earlier rare-target examples already have the required two gains. In the first world each baseline high action is optimal. In the second, moving A to one and paying for it at D yields twice the corresponding minimax regret lower bound. This includes the CRPS margin construction. Without a margin the final example in the [first note](constrained-regret.md) gives gains one and zero at arbitrarily small positive CRPS or distance discrepancy.

**Prevalence for the distance supplement with a margin.** Put $z'=z/4$. Evaluate $R,S$ at $z'$ and set

$$
 a=\min(\pi,R,S),\quad \rho=(a/C)^{1/\alpha},\quad
 d=\sqrt\rho,\quad \lambda=\min(1,\sqrt{Ca}),\quad t=a/\lambda .
$$

Here $a$ denotes a scalar mass, not the decision. Use masses $\lambda/8,\lambda/8,1/4,3/4-\lambda/4$ for inputs A through D. At A and B put $1-t$ at $-d$. Of the remaining mass $t$, put all at $+\rho$ at A and all at $-\rho$ at B in the first world. Swap them in the second. The common forecast splits $t$ equally at each input. At C put probability $4(\pi-a/8)$ at one and the rest at $-1$. At D put all mass at $-1$. This defines probabilities since $t=\max(a,\sqrt{a/C})<1$. The mass at radius $\rho$ is $a/4\le C\rho^\alpha$ and the total at or below $d$ is $\lambda/4\le C d^\alpha$.

At either affected input, writing $v=t/2$, the CRPS part is $2\rho v^2$. The weighted distance term is at most $(3\rho+3d)^2v^2$ since $r_Q\le d$. The combined deployment average is at most $38\lambda d^2t^2/16\le4a^2\rho/\lambda$. When $\lambda=1$ the bound is at most $z$ by $a\le R(z')$. Otherwise it is at most $z$ by $a\le S(z')$.

Use baseline $(-1,\rho,1,0)$. The common action $(\rho,\rho,1,-1)$ achieves zero high error in both worlds. The saving at D alone covers the additional ordinary cost at A, and $g_P\ge1/2$ in both. The gain is $a(1+\rho)/(8\pi)$ in the first world and zero in the second. This supplies the matching order. As in the other bounds, taking the larger of the two lower bounds recovers the sum up to constants.

## Interpretation

The result provides an explicit population decision and a limit on any certificate based on this information. Estimating the excess score of a learned conditional law, validating the shift model, handling an estimated baseline and estimating the relevant deployment prevalence are separate tasks. An observed reduction in test MAE is not an input to this certificate. The examples describe two populations with a common forecast, not paired experiments on historical earthquakes.
