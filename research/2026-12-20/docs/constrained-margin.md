# What changes when outcomes rarely fall near the threshold?

[Main theorem and notation](constrained-regret.md) · [Scope of the empirical test](decision-protocol.md)

An objection to the unrestricted lower bound is that it places mass arbitrarily close to the cutoff. This note studies that objection directly. It is an extension of the analysis, with no change to the benchmark. All statements are about bounded conditional laws and population losses, with a known tolerance on the excess conditional score.

## Proposed result

Keep the minimax problem, $0<\pi\le1/8$, $0<g\le1/16$ and $z=M\delta>0$ from the main theorem. Impose the following condition on the **deployment marginal** of the true response, with $0<\alpha\le1$ and $C\ge 4^\alpha$.

$$
 \Pr_{\nu P}(|Y|\le r)\le C r^\alpha\qquad(0<r<1).
$$

It can hold with $\alpha=1$ if there is a bounded density near zero and $C$ is large enough. It allows discrete labels separated from the cutoff by a gap. It excludes a point mass exactly at the cutoff. No conditional density bound and no condition of this type on the forecast are needed.

Up to universal positive constants, the minimax high-MAE regret under the exact overall constraint is

$$
 \min\{1,\ B_D(\pi,z,C,\alpha)+\sqrt z/g\}.
$$

| Divergence | $B_D$ |
|---|---|
| CRPS | $C^{1/(2\alpha+1)}z^{\alpha/(2\alpha+1)}/\pi$ |
| CRPS with weighted distance | $\min\{z^{1/4},C^{3/(\alpha+4)} z^{(\alpha+1)/(\alpha+4)}\}/\pi$ |
| CRPS with cutoff Brier | $\sqrt z/\pi$ |
| Relative entropy | $\sqrt{z/\pi}$ |

For fixed positive $\pi,g$ and $C$ with $\alpha=1$, the small-error powers are $1/3,2/5,1/2,1/2$. The distinction between the two square-root rates is the prevalence dependence. Comparing divergences at equal numeric values is an information comparison. Learning at an equal sample size can give very different divergence values.

## Upper bounds

Use the same tightened ordinary constraint and witness as in the main proof. By the unconditional bounds it suffices to consider $0<z<1$ and $4\sqrt{2z}\le g$. The divergence is integrated over the source law. Every deployment average of that divergence is at most $z$.

**CRPS.** Write $\Delta_x=|s_{P_x}-s_{Q_x}|$. For $s_P>s_Q$, compare the CDFs on $[0,r]$. The difference $F_Q(u)-F_P(u)$ is at least $\Delta_x-P_x(|Y|\le r)$ there. For the opposite sign use $[-r,0)$ and reverse the order. Integrating and applying Cauchy–Schwarz gives

$$
 E_\nu\Delta_x \le C r^\alpha+\sqrt{z/r}.
$$

Choose $r=(z/C^2)^{1/(2\alpha+1)}$. Use the high-loss comparison in the Brier part of the main proof with this bound in place of the Brier error. This is the familiar smoothing of a discontinuous indicator, here with an integrated squared CDF difference. Related bounds for Wasserstein metrics are studied by [Gaunt and Li](https://arxiv.org/abs/2201.12087).

**Weighted distance.** Write $m=m_{Q_x}$, $W=W_x$. From the earlier proof,
$E_\nu W^2\le 2z$ and $E_\nu(m\Delta_x)^2\le121 z$.
If $m\le r$ and $W\le r$ then $m_{P_x}\le2r$ and at least half the true conditional mass lies within $4r$ of zero. Consequently, at every $r>0$,

$$
 \nu(m\le r)\le 8 C r^\alpha+2z/r^2.
$$

For $4r\ge1$ the right side already exceeds one. For the other radii the bound follows by applying the marginal condition and Markov's inequality. Summing over $2^j u\le m<2^{j+1}u$ for $j\ge0$ gives

$$
 E_\nu[1_{\{m\ge u\}}/m^2]\ \lesssim\ C u^{\alpha-2}+z/u^4 .
$$

The implicit constant is uniform since $\alpha\le1$. The quotient is defined as zero off the indicated set. Where $m<u$, restrict the action to the interval $[-2u,2u]\cap[-1,1]$. As in the main proof, replacing the witness by zero where needed preserves the forecast constraint. Its high-loss cost times $\pi$ is at most $u\nu(m<u)+E_\nu W$. For each allowed action the high-loss approximation error times $\pi$ is at most

$$
 E_\nu W +2u\nu(m<u)
 +\sqrt{E_\nu(m\Delta_x)^2}\sqrt{E_\nu[1_{\{m\ge u\}}/m^2]} .
$$

Combining gives, up to universal constants, the following total numerator.

$$
 \sqrt z+C u^{1+\alpha}+z/u+\sqrt{z C u^{\alpha-2}}+z/u^2 .
$$

Take $u=(z/C)^{1/(\alpha+4)}$. Each term is then bounded by a constant times $C u^{1+\alpha}$. The unrestricted result is also valid. The procedure can use the better of the two deterministic radius choices based on the specified class bounds. The Brier and relative-entropy arguments already give the other rows.

## Lower bounds

Use the same change of measure as before. The examples below give the two truths and the common forecast identical marginal high prevalence. In the earlier small-$g$ construction replace the atom at zero by $+1$ at the first input. Moving toward $+1$ still improves conditional high error by the distance moved. The initial cost, attainable improvement, coupling and divergence bounds are unchanged. All labels are at least $1/4$ from zero. This proves the $\sqrt z/g$ term for every row. Replacing zero by $+1$ in the zero-room example also preserves its nonvanishing regret obstruction.

**Common design for the prevalence lower bounds.** Fix $0<t\le1/8$, $0<u\le t/2$, $0<\rho\le d\le1$ and $0<\lambda\le1$ with $\lambda t\le\pi$. Give A and B probability $\lambda/8$ each, C probability $1/4$, and D the rest. Two possible truths use opposite signs. The forecast sets $u=0$.

| Input | $+1$ | $+\rho$ | $-\rho$ | Remaining mass |
|---|---:|---:|---:|---|
| A | $t$ | $t\pm u$ | $t\mp u$ | $-d$ |
| B | $0$ | $t\mp u$ | $t\pm u$ | $-d$ |
| C | $4(\pi-3\lambda t/8)$ | $0$ | $0$ | $-1$ |
| D | $0$ | $0$ | $0$ | $-1$ |

Use baseline $(\rho,\rho,1,0)$. Changing D to $-1$ releases at least $1/2$ of ordinary MAE, enough to attain the true high optimum at A while leaving B and C at their high optima. The two high objectives at A have opposing slopes on $[\rho,1]$. A common action incurs worst-case high regret at least $\lambda u(1-\rho)/(16\pi)$. The CRPS divergence at either changed input is $2\rho u^2$.

* **CRPS.** Set $\lambda=d=1$, $t=\min(\pi,C^{1/(2\alpha+1)}z^{\alpha/(2\alpha+1)})$, $u=t/2$ and $\rho=(t/C)^{1/\alpha}\le1/4$. The marginal probability inside $[\!-\rho,\rho]$ is $t/2$. The deployment divergence is $\rho t^2/8\le z$.
* **Brier and relative entropy.** Use $\lambda=d=1$, $\rho=1/4$ and $t=\pi$. The squared probability discrepancy is $u^2$ at A and B. Relative entropy is at most $2u^2/t$ by the chi-squared bound. The choices $u=\min(\pi/2,\sqrt{z/2})$ and $u=\min(\pi/2,\sqrt{z\pi/2})$ suffice respectively. The margin condition holds because no label is closer than $1/4$.
* **Weighted distance.** Take $d=t$, $\rho=t^2$, $u=t/2$ and $\lambda(t)=\min(1,Ct^\alpha)$. Up to radius $t$ the only possible interior mass before reaching $t$ is $\lambda t/2$ at distance $t^2$. This is bounded by $C(t^2)^\alpha$ since $\alpha\le1$. From $t$ to just below one the mass is at most $\lambda/4$. Thus the margin holds. At either affected input $r_Q\le 5t+5t^3$, and $|B_P-B_Q|=3\rho u$ in the notation of the main proof. Hence
  $D_d\le2t^2u^2+(3\rho+3r_Q)^2u^2\le258t^2u^2$.
  The average is below $20\lambda t^4$. Choose the largest $t\le1/8$ with $\lambda t\le\pi$ and $20\lambda t^4\le z$. The first bound caps $\lambda t$ at $\pi$. At the second boundary it is $\min\{(z/20)^{1/4},C^{3/(\alpha+4)}(z/20)^{(\alpha+1)/(\alpha+4)}\}$. The $1/8$ limit costs at most another constant because $\lambda(1/8)/8\ge1/16$.

Combining the larger of the two independent obstructions gives the asserted sum up to constants. The extension is theoretical. It presupposes a bound on mass near the true cutoff, which the experiments do not assume. In particular, the frequently rounded magnitude labels can place a positive atom exactly at the threshold. A finite sample histogram cannot verify a margin condition at every radius.
