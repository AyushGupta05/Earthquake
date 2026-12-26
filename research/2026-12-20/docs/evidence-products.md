# From products of evidence to a sharp covariance bound

[Protocol](protocol-175.md) · [Leave-one-out lemma](leave-out.md) · [Application](protocol-178.md)

A calibration test can detect specific ways a model misjudges the gains of a forecast. If several tests accumulate contrary evidence, should the measured gains receive more weight? Simply plugging a data-dependent coefficient into an average can make the resulting estimate biased even if the model is right. Using all other groups for each weight fixes that bias under independence. It still leaves **covariance between the terms**.

Here is a proposed bound that prices this covariance explicitly. It permits test factors of unbounded variance. It does not require independence between the tests within a single group.

## 1. A conversion rule

Use the setting of [the lemma](leave-out.md#1-what-goes-wrong-when-every-group-uses-every-other-group). Each independent group i provides $Y_i$, with $E Y_i=H_i$ under the null, and nonnegative test factors $L_{ik}$ satisfying $E L_{ik}\le1$. Each factor may use the same group's observations. Their specifications and common prior probabilities $\pi_k$ are fixed given the design. There are finitely many tests. Take $0<\alpha<1/2$. Define
$$
 U_{-i,k}=\prod_{j\ne i} L_{jk}^{\alpha},\qquad
 w_i=F_i(U_{-i}),\qquad T=n^{-1}\sum_i(H_i+w_i(Y_i-H_i)).
$$
Require $F_i(0)=0$ and Lipschitz constant at most c in $\|z\|_\pi=(\sum_k\pi_k z_k^2)^{1/2}$. For instance, take $w_i=\min(1,c\|U_{-i}\|_\pi)$.

**Theorem.** With $\kappa=1/(1-2\alpha)$ and $C_\alpha=\kappa e^{-2\alpha}$, under the null
$$
 ET=EA,\qquad \operatorname{Cov}(T)\preceq c^2 C_\alpha\operatorname{Cov}(A),\qquad A=n^{-1}\sum_i Y_i.
\tag{1}
$$
The constant is sharp, even when restricted to a single test and nonnegative shares, and for the clipped rule if c can be arbitrarily small. At $\alpha=1/2$ no uniform constant multiplying $c^2$ exists. For a covariance budget $\eta$, the theorem allows $c=\sqrt{\eta/C_\alpha}$. At $\alpha=1/4,\eta=1/4$, this gives about .454.

**Proof.** Apply the lemma separately at each i. By contraction of the squared norm and of each conditional variance, $\mathcal E(w_i)\le c^2\sum_k\pi_k\mathcal E(U_{-i,k})$. Fix k and drop it from notation. For $Z_j=L_j^\alpha$ write $a_j=EZ_j$ and $b_j=EZ_j^2\le1$. If some $b_j=0$ among $j\ne i$, the product is zero almost surely. Otherwise by independence
$$
 \mathcal E(U_{-i})=\prod_{j\ne i} b_j
 \left(1+\sum_{j\ne i}(1-a_j^2/b_j)\right).
\tag{2}
$$
Hölder interpolation between moments $\alpha$ and 1 gives
$$
 b_j\le a_j^{(1-2\alpha)/(1-\alpha)}
       (E L_j)^{\alpha/(1-\alpha)}
 \le a_j^{(1-2\alpha)/(1-\alpha)}.
$$
Consequently $a_j^2/b_j\ge b_j^\kappa$. Put $s=-\sum_{j\ne i}\log b_j$. The right side of (2) is at most $e^{-s}(1+\kappa s)$ because $1-b^\kappa\le-\kappa\log b$. This function has maximum $C_\alpha$ at $s=2\alpha$. The lemma now gives (1).

**Sharpness.** Use a Bernoulli variable of probability $p=\exp[-2\alpha\kappa/(n-1)]$ for each group, with $Y_i$ that variable, $H_i=p$ and $L_i=Y_i/p$. Then $b_i=p^{1-2\alpha}$ and $a_i^2/b_i=p$. Equation (2) is
$$
 p^{(1-2\alpha)(n-1)}[1+(n-1)(1-p)]\longrightarrow C_\alpha.
$$
By the binary equality case of the lemma this is the variance ratio divided by $c^2$ for the linear weight. With clipping choose $c\le p^{\alpha(n-1)}$ and obtain exactly the same result. At exponent one half use $p=1/2$ for all n and allow c small enough to avoid clipping. The ratio divided by $c^2$ is $1+(n-1)/2$. This also explains why bounding the second moment of the weights alone by the desired fraction is insufficient.

## 2. If the mean budget is smaller than one

For $E L_{jk}\le u_{jk}\le1$ normalize each factor by its upper bound before applying the result. The product is multiplied by a deterministic constant. Hence
$$
 \mathcal E(w_i)\le c^2 C_\alpha
 \sum_k\pi_k\prod_{j\ne i}u_{jk}^{2\alpha}.
\tag{3}
$$
If a budget is zero the corresponding factor vanishes almost surely and this interpretation applies without dividing by zero.

For example suppose $\|Y_j\|\le a$, with $a>0$, and let $m_j=E\|Y_j/a\|^2$. Mix each test with a fraction $\lambda$ of $1-\|Y_j/a\|^2$. Then $u_j=1-\lambda m_j$ is a valid bound, even though we do not know $m_j$. Equation (3) gives a factor at most $c^2C_\alpha e^{-2\alpha\lambda(m-m_i)}$ for $m=\sum m_j$. For $0<\lambda\le1$ this can be much smaller than the adaptive fraction in [P170](restart.md). It relies on the null. The price can be very poor in a wrong model.

For a concrete failure take $Y_j=\pm1$ with equal chances under the model, $H_j=0$ and an identically one base test. At any fixed positive discount the product weights vanish exponentially even if every realized sign is positive. Under that alternative the resulting estimate tends to zero although the correct mean is one. No sharp robustness property follows from (3). The [separate guard](protocol-176.md) studies that requirement explicitly.

## 3. Where the tests come from

For candidate z and reference x let $d=|z-x|$ and $G=|y-x|-|y-z|$. The score $(1+G/d)/2$ is a number in $[0,1]$, with $1/2$ used for tied actions. Use either sign of G. We may restrict to a high stratum by multiplying by its indicator. The mean p of each resulting score u is determined by the expected gain and the stratum probability. Those probabilities can sometimes be recovered from the [gain comparisons alone](menu-geometry.md). For fixed $\gamma>0$ take
$$
 L=\frac{1+(\gamma-1)u}{1+(\gamma-1)p}.
$$
This nonnegative factor has mean one if the supplied moment holds. Average the factors inside an earthquake group with fixed nonnegative weights summing to one. No assumption of independent stations in a group is necessary. Correct individual moments conditional on the design are a stronger assumption than correctness of the total gains in a group.

P178 uses the two signs against the reference for each alternative and six values of the odds multiplier. The high estimation also includes the mask as a score. The factors need no access to the exact label distribution once their means are supplied. An incorrect mean may make them unreliable.

### Relation to existing work

[Safe testing](https://arxiv.org/abs/1906.07801) and [decisions based on e-values](https://arxiv.org/abs/2205.00901) are established. [Prediction-powered e-values](https://arxiv.org/abs/2502.04294) use predictions to construct evidence. [Cross-weighting in multiple testing](https://arxiv.org/abs/1701.05179) estimates weights from other folds. [Prediction-powered adaptive shrinkage](https://arxiv.org/abs/2502.14166) uses estimates of risk to choose shrinkage across tasks. Our proposed result is the **exact uniform price for using a powered product of evidence from all other groups to weight each centered observation** in estimation, with simultaneous bounds for every linear contrast. These comparisons do not establish priority.
