# Protecting two different tails

Let \(L_\xi(a,y)=(|a-y|-\xi)_+\), with \(\xi\ge0\). The mean of the largest 5% of absolute errors and the mean absolute error on high labels are generally different. In the development run the latter fell on GEOFON at 5 s, while P2 increased the mean of the worst 1% by about 0.00095. This motivated the extra constraints.

The results below refer to conditional models on a fixed, weighted set of inputs. They are independent of the particular neural architecture. A model-based inequality on these inputs is not a statistical guarantee for future earthquakes.

## A common worst case for a continuum

Consider upward actions \(a_i\in I_T(r_i)\) as in [the decision method](method.md). For any convex function \(\ell\), the increment \(\ell(v+d)-\ell(v)\) is nondecreasing in \(v\) for \(d\ge0\). Substitute \(v=r-y\) and \(d=a-r\). Thus any such excess is nonincreasing in \(y\), including every stop-loss difference. This argument works at atoms. On the protected interval, excess absolute loss multiplied by **any bounded nonnegative nondecreasing function of the label that vanishes below \(T\)** is nonincreasing as well. This follows from its nonpositive sign on the protected labels.

Suppose the nominal conditional laws are \(F_i\) and the ratio bounds hold separately at each \(i\), with fixed normalized input weights \(w_i\). Write \(U_i\) for the simultaneously attainable upper CDF from [Section 2](method.md). These laws maximize every one of these expected increments simultaneously. No union bound over thresholds or worst-case sampling is needed. In particular, requiring nonpositive expected stop-loss changes for **all** admissible laws and thresholds is equivalent to checking them at \(U\) alone. For the full threshold range this is increasing convex order of the absolute errors. The same statement for ordinary loss levels instead of relative losses generally fails.

Define \(J_i(v)=\int_{-\infty}^v U_i(t)\,dt\). For the continuous histograms used here, the least-favourable change is

\[
S_\xi(a)=\sum_i w_i
\{J_i(a_i-\xi)-J_i(r_i-\xi)+J_i(a_i+\xi)-J_i(r_i+\xi)-(a_i-r_i)\}.
\]

It equals the robust MAE change at \(\xi=0\). Each term before weighting has derivative \(U_i(a_i-\xi)+U_i(a_i+\xi)-1\) in its action. The expression follows either by integrating this derivative from \(r_i\) or splitting the stop loss into upper and lower hinges.

## Why a bounded range of thresholds can suffice

For any error \(E\), use [Rockafellar and Uryasev's variational representation](https://sites.math.washington.edu/~rtr/papers/rtr187-CVaR2.pdf)

\[
\operatorname{CVaR}_{\alpha}(E)=\min_v\{v+(1-\alpha)^{-1}\mathbb E(E-v)_+\}.
\]

Fix any admissible law \(Q\) and choose a minimizing reference quantile \(v_Q\) of \(|r-Y|\). Evaluate the candidate expression at that **same** quantile. Then
\[
\operatorname{CVaR}_{\alpha,Q}(|a-Y|)-\operatorname{CVaR}_{\alpha,Q}(|r-Y|)
\le S_{v_Q}(a)/(1-\alpha).
\]
Consequently a sufficient safeguard uses every possible reference quantile, including those of laws other than \(U\). The test is conservative. Maximizing the difference of two CVaRs and maximizing a stop-loss increment are distinct operations.

For \(p_i(v)=F_i(r_i+v)-F_i(r_i-v)\) under continuous binning, the smallest and largest possible probabilities of reference error at most \(v\) are
\[
P_-(v)=\sum_iw_i\max\{p_i/\rho,1-\rho(1-p_i)\},\quad
P_+(v)=\sum_iw_i\min\{\rho p_i,1-(1-p_i)/\rho\}.
\]
Both bounds are pointwise sharp by filling the central event or its complement first. The law attaining an error bound need not equal \(U\), and can vary with \(v\). The true quantiles for all levels from \(\alpha\) through \(\beta\) lie within
\(B=[P_+^{-1}(\alpha),P_-^{-1}(\beta)]\).
The implementation brackets outward. For discrete predictions the interval probability must include both ends. This step uses the full probability-ratio model. An upper CDF bound on \(Y\) alone does not give these two-sided central-probability bounds.

## Fitting the action

The price \(k\) is fixed by P2 on the training panel. Let \(C=S_0\), \(H\) be the worst unnormalized excess on large labels and \(d=\sum_iw_i(a_i-r_i)\). P3 solves the priced convex problem
\[
\min_{a_i\in I_i} C+kH,\qquad C+\eta d\le0,\qquad S_\xi+\eta d\le0\quad(\xi\in B),
\]
where \(\eta=10^{-5}\), \(\alpha=.95\) and \(\beta=.99\). It can always use the reference. The extra numerical reserve is proportional to the movement. It is not an uncertainty estimate. This formulation does not retain the original P2 expenditure inequality as a hard constraint.

For finitely many constraints at \(\xi_j\) and multipliers \(\lambda_0,\lambda_j\ge0\), the derivative of the scalar Lagrangian per unit weight at \(a\), for \(r<T\), is

\[
(1+\lambda_0)[2U(a)-1]+
k\{2[U(a)-U(T)]_+-1+U(T)\}
+\sum_j\lambda_j[U(a-\xi_j)+U(a+\xi_j)-1]+\eta\sum_{j\ge0}\lambda_j.
\]

It is nondecreasing. Find the minimum by bisection with endpoint checks, then use the panel constraint values as dual gradients or supergradients. Use the restricted dual to obtain a numerical lower bound. Find the most violated threshold over the entire band and iterate. A feasible solution plus a small dual gap certifies proximity to the model optimum up to numerical accuracy, without needing strict feasibility of the infinite program. The code limits the number of added constraints to ten and uses contraction if needed. Gaps near zero can have either sign due to floating point arithmetic and approximate scalar minimization. The saved diagnostics include every multiplier, knot, gap, bound and fallback.

**Exact separation in real arithmetic.** For each input the density of \(U_i\) is constant between bin edges and at most one added likelihood-ratio junction. Hence \(S_\xi\) is a continuously differentiable piecewise quadratic in \(\xi\). Each term \(sJ(x+v\xi)\), \(s,v\in\{-1,1\}\), contributes a curvature jump \(sv\Delta f(b)\) at \(\xi=v(b-x)\). Initialize the value, first derivative and right-hand curvature at the left endpoint. Sort all interior jumps, integrate the constant curvature between them and check the endpoints plus any stationary point inside a concave piece. The computed right endpoint is independently checked against the integral. With \(K\) knots the scan costs \(O(K\log K)\) time and \(O(K)\) memory. Unchanged rows contribute zero. This is implemented in [stoploss.py](../experiments/stoploss.py).

At deployment use the frozen multipliers and one scalar root per record. No empirical tail quantile from the test catalogue is used. P3 inherits the unconditional pointwise high-label and M3.95 protections regardless of the numerical prices, as long as its interval is respected.

## Empirical check on all confidence levels

For \(n\) test errors, a worst fraction \(u/n\) has CVaR equal to the sum of the largest \(\lfloor u\rfloor\) errors plus the fractional part of \(u\) times the next error, divided by \(u\). The difference of two such curves is a ratio of an affine function to \(u\) between consecutive integers. Its maximum on an interval occurs at an endpoint or an integer. [guard_audit.py](../experiments/guard_audit.py) checks every such breakpoint from \(0.01n\) through \(0.05n\). This gives a separate empirical comparison from the project's ceil convention. Neither one substitutes for uncertainty about future sequences.
