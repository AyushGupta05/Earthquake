# What one high-label summary buys and how to require a common rule

26 December 2026 · [Definitions and the four-variable program](direction-average.md) · [Diagnostic protocol](direction-signal-plan.md)

**Status** · Proposed results. The following reductions are claims to audit, with numerical checks on finite constructed problems. A finite optimization problem is only as useful as the information one can supply to it. In particular, the required lower bounds are unknown on an unseen catalogue.

## One extra conditional mean

Continue to fix the marginal law of $(Z,J)$ under the movement-weighted measure, a bound $-\mathbb E L(V,Z)\ge S$, and $0<p=\Pr(J=1)\le1$. Suppose we additionally know that

$$
\mathbb E[V\mid J=1]\ge R,\qquad 0\le R\le1.
$$

The bound refers to the **clipped** action. It summarizes its realized high MAE gain in units of the available movement $E[d\mid Y\ge T]$. Knowing it exactly from scored labels would already tell us whether the original clipped action helps on average. The remaining question is how well any transformation of it could do. A future study should compare the cost of learning this number with that of testing the actions directly.

**Claim.** Replace $e$ in (4) by
$$
e_R=\max\{R,(S-m+p)_+/p\}.
$$
All ordinary constraints remain unchanged. This is sharp even though we have removed some adverse joint distributions. In particular there is no improvement in the best robust ordinary saving $\max(S,S_0)$. Knowing the tail mean alone cannot turn a negative aggregate credit into ordinary slack.

### Proof

The admissible high laws of $V$ are precisely those of mean at least $e_R$ by the construction in the [average result](direction-average.md). This gives the high objective in (4), with an affine minorant $a+cv$ as before. At $e_R=1$ we can either take limits or use the separate endpoint argument below. The old ordinary bound is sufficient. The key is whether it is necessary under this further information.

Consider only an adverse subclass for the ordinary constraint. **Set $V=1$ on every high case**. This satisfies any bound $R$. Keep the non-high pairing unrestricted except for the global saving. For $S<m$, choosing $V=Z$ everywhere is strictly feasible, so the same compact separation argument yields a multiplier $l\ge0$. Write

$$
\phi(z)=\max_v\{L(q(v),z)-lL(v,z)\},\qquad
\psi=l-q(1).
$$

For this subclass the ordinary cost bound must still hold for the dual value
$$
-lS+\mathbb E[(1-J)\phi(Z)]+p\psi.
$$

For $0\le l\le1$, take $k=\max(0,-\min\phi,q(1)-l)$. Then $0\le k\le1-l$. The previous pairwise argument gives $\phi(z)\ge-k$, $\phi(z)\ge-\min\phi-2(1-l)z$ and $\phi(z)\ge-2(1-l)z$. To see the last inequality, evaluate at $v=z$, which gives $\phi(z)\ge-(1-l)z$. Evaluating at $v=1$ gives $\phi(z)\ge q(1)-l-2(1-l)z$. Thus $\phi(z)\ge k-2(1-l)z$. Evaluating at $v=z$ with the affine minorant gives the third plane $a+(c+l-2)z$. Also $a+c\le q(1)\le k+l$. Replace the minorant with $k+lv$ if $a<k$, improving both endpoints of the line. All three required bounds therefore hold for non-high labels. At $Z=1$ their maximum is $-k$ since $k+l\le1$ and $a+c\le k+l$. Crucially $\psi\ge-k$ holds **even on the restricted high support**.

For $l>1$ the proof in (4) uses only $v=z$ and the lower bound $(l-1)z+\max(0,a+(c-1)z)$. That choice is also available on high labels where $z=1$. Replacing $l$ by 1 and $k$ by zero again works. If $e_R=1$ the objective is simply $q(1)$. No minorant is needed. For $l\le1$ the single line $k+lv$ just constructed dominates $q(1)$ at one. For $l>1$ the identity gives that endpoint and satisfies the cap by the same lower bound. At $S=m$, $V=Z$ is forced, giving the identity as before. This completes necessity and sufficiency, including the case where there are no non-high labels of positive weight.

One corollary is a value-of-information curve. For fixed $\mu,S,p,B$ the optimal robust high movement as a function of $R$ is nondecreasing, convex and 1-Lipschitz. Each feasible scalar rule supplies the maximum of a constant and a line of slope $c\in[0,1]$ in the objective. The feasible set is independent of $R$. For a finitely supported law there are finitely many pieces. A reduction in the certainty of the high mean by $\eta$ can therefore cost at most $\eta$ of the movement, holding other summaries fixed. This statement is in normalized units and assumes a feasible cap. The optimum of (4) uses the second line for its guarantee. If the other line is larger at $e_R$, replacing the second line by the first gives at least that value.

## A simpler geometric description and a necessary condition for nonlinearity

After solving the archive LPs we noticed that the best affine control essentially always tied the general rule. The following result explains **when** this must happen. The explanation and its diagnostic threshold are post hoc. They do not depend on the numerical comparison for their mathematical validity.

Keep $S$ in its original meaning. Let $W$ be the sharp ordinary cost of a uniform floor from (1), including the option to ignore $V$ when $S\le S_0$. The best robust high guarantee in (4) with the extra mean has the equivalent representation

$$
\max_{\rho,c\in[0,1]}\{c e_R+(1-c)\rho:
-c S+(1-c)W(\rho)\le B\}. \tag{5}
$$

Thus **one point and one curve** determine the upper frontier. A constructive optimum mixes the supplied suggestion with the best uniform-floor action. For sufficiency take exactly that mixture. Convexity controls ordinary cost and linearity on high labels gives the stated high benefit. For necessity use any feasible $(k,l,a,c)$ in (4). If $c=1$, the identity is forced. Otherwise let $\rho=a/(1-c)$, $\lambda=(l-c)/(1-c)$ and $k'=k/(1-c)$. The constraints give $0\le\rho,\lambda\le1$ and $0\le k'\le1-\lambda$. Its action is

$$
q(v)=cv+(1-c)\max\{\rho,\lambda v+k'\}.
$$

Factor $(1-c)$ out of the three planes in (4). Their residuals are precisely those in (2) with parameters $(\lambda,k',\rho)$. Their expectation minus $\lambda S$ is at least $W(\rho)$ by the upper bound for this particular floor converter and optimality of (1). The original upper cost is therefore at least $-c S+(1-c)W(\rho)$. This proves (5). The same conclusion holds for $S=m$, since the identity is optimal.

Set
$$
S_{\rm aff}=\int_0^1 (2H(x)-H(0))_+\,dx .
$$
If $S\le S_{\rm aff}$, **some affine rule is optimal for every feasible cap and every $R$**. For $S\le S_0$ the floor rule can be constant. Otherwise choose $h\ge H(0)$ in (1), which is possible by continuity and the definition of $S_{\rm aff}$. Then the first crossing $a$ in (1) is zero. At a positive interior floor the intercept of that rule equals $\rho$, so the maximum with $\rho$ is redundant on $[0,1]$. The remaining cases are affine as well. Mixing with the identity preserves the claim. The inequality is sufficient for an affine optimum. Exceeding the threshold alone does not imply a nonlinear gain.

The following examples were constructed to illustrate strict differences, after seeing the archive ties. With the full gap to the cutoff, take masses $(0.55,0.25,0.15,0.05)$ at $(0,0.1,0.9,1)$, all ones high, $S=0.1$, $R=B=0$. Here $S_{\rm aff}=0.045$ and the unrestricted optimum is 0.16729 versus 0.15254 with the best affine rule.

For a second example, use masses $(0.55,0.4,0.05)$ at $(0,0.1,1)$, high mass 0.001, $S=0.081$, $R=0$ and $B=0$. This permits non-high mass at one because some movement caps can be shorter than the distance to the cutoff. The optimal value is about 0.12766 versus 0.08990 with an affine rule. The example uses a finite LP as an independent check. It was chosen to illustrate the theorem and does not estimate a real effect. When $d=(T-b)_+$ exactly and $J=1$ iff $Z=1$, any such illustration must respect the entire upper atom being high.

## A strong affine control

The allowed mixtures of zero, identity and one have the form $q(v)=a+c v$ with $a,c\ge0$ and $a+c\le1$. Their guaranteed movement is $a+c e_R$. To price the worst ordinary loss, use a multiplier $l\ge0$ on the ordinary credit. It suffices to take $0\le l\le c$. For $l>c$, maximizing $L(q(v),z)-lL(v,z)$ chooses $v=z$ even for high cases. Increasing $l$ beyond $c$ then adds $(l-c)(m-S)\ge0$ to the bound. For $l\le c$, the two arms have maxima at $v=0$ and $v=1$. On high labels the maximand is $-a+(l-c)v$ so its maximum in expectation under the separate high constraint uses mean $R$. At $z=1$ the generic non-high maximum is $-a$. Hence minimize

$$
-l S+\mathbb E_\mu\max\{-a,\ a+c-l-2(1-l)Z\}-p(c-l)R
$$

over $0\le l\le c$. Strong duality follows by the same compact separation when $S<m$, treating the high restriction as part of the compact feasible set. With $S=m$ use $l=c$. Imposing $a=0$ gives the pure shrinkage control. An additional hindsight shrinkage control can see the entire dependence in the empirical law, so it can outperform a rule with fewer summaries.

## Several environments with one converter

It is usually unjustified to fit a separate converter for each future environment. Here is an exact finite-law reduction for **one** continuous rule $q$ across a prespecified set of environments. The simple four-scalar form for one environment need not be simultaneously optimal. The following uses only piecewise linearity and finite moment duality. Novelty should be assessed primarily for the single-environment sharp results and for any demonstrable statistical advantage.

In environment $i$, let $w_{ij}$ be the **non-high** mass at residual $z_j$ under its normalized law. Allow some non-high mass at one. Write $p_i$ for high mass there, $S_i$ for an ordinary lower bound, $R_i$ for a high movement lower bound, $B_i$ for the allowed ordinary excess in normalized units. The high objective is at least $h_i$ of movement. All comparisons may use different units and references after conversion. Assume $p_i>0$. If $p_i=0$, omit its high objective and any need for a high summary, and keep the ordinary comparison. Let $\mathcal K$ be the union of all residual supports plus zero and one in increasing order. The following LP finds feasibility or maximizes a common affine high objective encoded through $h_i$.

* Use **shared** variables $0\le q_j\le1$ on $\mathcal K$. Set $e_i=\max(R_i,(S_i-m_i+p_i)_+/p_i)$ when $p_i>0$. Introduce a line $a_i+c_i v$ with $c_i\ge0$, $a_i$ free, $a_i+c_i z_j\le q_j$ on all knots, and $a_i+c_i e_i\ge h_i$.
* For ordinary risk take $l_i,t_i\ge0$, unrestricted $\phi_{ij}$ and $\psi_i$, and require

$$
\begin{aligned}
\phi_{ij}&\ge L(q_k,z_j)-l_i L(z_k,z_j)  &&\text{for all } k \text{ and residual knots }j,\\
\psi_i&\ge(l_i+t_i)z_k-q_k &&\text{for all }k,\\
-l_i S_i-t_i p_i R_i+\sum_j w_{ij}\phi_{ij}+p_i\psi_i&\le B_i .
\end{aligned}
$$

Here $L(q_k,z_j)=\max(-q_k,q_k-2z_j)$ is two linear constraints. The second multiplier adds $t_i J(V-R_i)$ to the maximized loss, an upper bound in expectation for every feasible adversary. This enforces the high conditional mean in the ordinary adversary. At $p_i=0$ omit its terms.

**Why no signal grid error occurs.** First restrict the adversary to $V\in\mathcal K$. Any continuous feasible rule then gives feasible knot values. The restricted high and ordinary problems are finite transportation programs with attainable optima, and their duals are exactly the displayed constraints. The admissible high laws on these knots still have only a mean restriction since the non-high best choice $V=Z$ is available. Conversely interpolate $q$ linearly between knots. The minorant and high ordinary inequalities interpolate linearly. With $z_j$ fixed, $L(v,z_j)$ is affine between consecutive knots because the kink $z_j$ belongs to the grid. There $L(q(v),z_j)$ is convex, so the difference minus $l_i L(v,z_j)$ reaches its maximum at an endpoint. Thus the constraints suffice on the entire unit interval. A continuous optimum exists. The argument also bounds arbitrary measurable rules by their values on these knots. The result assumes exact finite marginals, not binned versions of unknown continuous laws.

**Linear-size representation.** The apparent quadratic comparison across residual and suggestion knots can use two envelopes $U^\pm_{ij}$ per environment. Require $U^\pm_{ij}\ge\pm q_j$ and $|U^\pm_{i,j+1}-U^\pm_{ij}|\le l_i(z_{j+1}-z_j)$. The smallest admissible values are $\max_k(\pm q_k-l_i|z_j-z_k|)$. Hence $\phi_{ij}\ge U^-_{ij}+l_i z_j$ and $\phi_{ij}\ge U^+_{ij}+(l_i-2)z_j$ are equivalent after projection. This gives $O(I|\mathcal K|)$ scalar constraints and variables for $I$ environments. It is not a runtime guarantee. For testing the theorem, a dense direct LP, the compressed LP and an explicit high and ordinary adversary should agree.

## Limits under shift

The simultaneous conditions preserve signed improvements under mixtures of the listed environments **if** the same baseline, cutoff policy, inputs and rule apply, and every environment has the stated summaries. Mixing the original signed numerators is essential. Do not average high MAEs across populations with different high prevalences and call that a mixture guarantee. Named environments do not cover a new law whose summaries leave the assumed set.

There is no claim that storing summaries is preferable to seeing full paired calibration data. Value is most plausible when only coarse aggregate information can be shared, or when the joint dependence is expected to change while the stated summaries remain defensible. Exact weighted residual histograms can reveal individual observations. This is not a differential privacy result.
