# Optimizing the conditional gain directly

P2 and P3 optimize the worst *numerator* of an average over rare cases. Under a fixed distribution, minimizing that numerator is equivalent to minimizing conditional error. Under a family of admissible laws, the adversary can change the denominator. This matters even though every high label benefits or is unchanged. It can put relatively more high labels on cases with small improvements.

This note derives the calculation implemented for P6. Robust fractional programming itself is well established. See [Gorissen](https://arxiv.org/abs/1508.04805), [sharp bounds on conditional expectations](https://arxiv.org/abs/2401.00090) and [robust conditional portfolio decisions](https://tintin.hec.ca/pages/erick.delage/RobustifyingCondPortfolio.pdf). The particular structure here comes from ordered absolute-error improvements against a reference. The formulas below assume a continuous histogram with finite support, independent choices of the conditional law at each input, fixed nonnegative input weights summing to one and a strictly positive lower bound for aggregate high-label probability.

## From a ratio to a scalar root

Use the same action interval and mean budget as [P2](method.md). Write \(S_i(y)=|r_i-y|-|a_i-y|\) for the saving. For any fixed \(a\), the target is
\[
 G(a)=\inf_{Q}\frac{\sum_i w_i E_{Q_i}[S_i(Y)\mathbf1\{Y\ge T\}]}
                        {\sum_i w_i Q_i(Y\ge T)} .
\]
At a proposed saving \(g\), compute
\[
 b_i(a_i,g)=\inf_{Q_i}E_{Q_i}[(S_i(Y)-g)\mathbf1\{Y\ge T\}],\qquad
 V(g)=\max_{\sum_iw_i C_i(a_i)\le c}\sum_iw_i b_i(a_i,g).
\]
The cost \(C_i\) is the worst all-record change and \(c\) is the fixed budget. Positivity gives \(G(a)\ge g\) exactly when the weighted score of \(a\) is nonnegative. The unique zero of \(V\) is the optimal conditional saving. Each saving is concave in the action. Infima preserve concavity, so each inner optimization is convex in the usual maximization convention.

## What the adversary does

Drop the input index. Set \(d=a-r\), \(p=1-F(T)\), \(L=1/\rho\), \(D=\rho-L\). At high labels \(S(y)\) increases up to the plateau \(d\). Write \(m=Q(Y\ge T)\). To use the smallest savings for a given \(m\), give every outcome density ratio \(L\) and allocate the extra ratio \(D\) to the lowest nominal tail quantiles, of nominal mass \(B=(m-Lp)/D\). Any inversion can be swapped to weakly reduce the expectation. Allocate the remaining mass anywhere feasible below \(T\). The mass bounds are
\[
 m_0=\max(Lp,1-\rho(1-p)), \qquad m_1=\min(\rho p,1-L(1-p)).
\]
They are sharp. Write \(B_j=(m_j-Lp)/D\). Increasing the extra mass is beneficial to the adversary until \(S(y)\) reaches \(g\).
If \(d\le g\), choose \(B=B_1\). Otherwise choose
\[
 B=\operatorname{clip}\big(F((r+a+g)/2)-F(T),\, B_0,B_1\big).
\]
Indeed \(S(y)=d-2(a-y)_+\) on the tail whenever \(r<T\). For \(r\ge T\) the feasible movement is zero, so choose the largest tail mass. This last case matters even though it contributes nothing to the numerator.

For an integral implementation set \(J(v)=\int_T^{v}(F(t)-F(T))\,dt\) for \(v\ge T\), \(u=F^{-1}(F(T)+B)\) clipped below at \(T\), \(v=\max(a,T)\), \(z=\min(u,v)\). Then for \(r<T\)
\[
 b(a,g)=m(d-g)-2\{LJ(v)+D[J(z)+B(v-z)]\},\qquad m=Lp+DB.
\]
The second term integrates the hinge over the full tail and the part with extra mass. If the reference is already above \(T\), the answer is \(-m_1 g\).

## Fitting two numbers

Given \(g\), minimize \(C(a)-k b(a,g)\) separately per input. Below \(T\) the two slopes of \(b\) are \(m_1\) for \(d<g\) and \(m_0\) for \(d>g\). Clamp \(r+g\) between the corresponding two quantile solutions of \(2U(a)-1=k m_j\), then project onto the feasible part of the interval below \(T\). If the right derivative of the objective at \(T\) is still negative, solve above \(T\). For \(a>T,\ r<T\) write \(s=F(a)-F(T)\). A right derivative of \(b\) is
\[
 L(p-2s)+D[B-2\min(s,B)].
\]
At \(d=g\), use the \(d>g\) limit of \(B\) for this one-sided derivative. The formula follows by differentiating with the optimizing law fixed on smooth pieces, then taking right limits. Concavity of \(b\) makes the derivative of \(C-kb\) nondecreasing. Bisection gives a coordinate optimum. At \(g=0\) this calculation agrees with P2 at the same price.

Increase \(k\) to the largest affordable price. For a feasible action its weighted score lower bounds \(V(g)\). For any positive \(k\), an upper bound is
\[
 c/k+\sum_i w_i\max_{a_i\in I_i}\{b_i(a_i,g)-C_i(a_i)/k\}.
\]
These bounds are numerical because the scalar optimizations use floating point. No strong-duality assumption is needed to compare them. In a flat region or at a discrete jump in the quantile, the interval of optimizing actions may require extra care. The implementation reports the actual gap and whether the stopping criterion was reached.

Let the total tail probability lie in \([p_0,p_1]\) using the corresponding weighted sums of \(m_j\). For \(h>0\), \(V(g+h)\) lies between \(V(g)-hp_1\) and \(V(g)-hp_0\). Thus a positive lower bound \(v\) at \(g\) gives a lower bound \(g+v/p_1\) on the root. For negative \(v\) use \(p_0\). For upper bounds exchange those denominators. Intersect the brackets and propose the next gain using the current worst-case mass or the midpoint. Deployment needs the selected \(g,k\), the nominal posterior and the reference. No test-set prevalence is used.

[Tests](../tests/test_conditional.py) compare arbitrary actions against independent linear programs over density weights, scalar minimizers and the P2 limiting case. The numerical upper and lower bounds apply only to the stated model and inputs. They are unrelated to coverage of a future confidence interval.
