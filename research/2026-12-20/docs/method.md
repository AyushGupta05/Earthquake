# Improving large-event forecasts subject to a mean-error constraint

## The decision problem

Suppose a reference model has already issued a scalar estimate \(r(x)\). A second model or a collection of models supplies a predictive CDF \(F_x\). Both must see only the available prefix and admissible station information. Define the true-label tail by \(Y\ge T\), where \(T\) is fixed in advance. Work with **excess absolute error** relative to the reference,

\[
D(a,r;y)=|a-y|-|r-y|.
\]

The scientific target has three distinct parts.

1. Protect every event with \(y\ge T\), even under a wrong predictive model.
2. Reduce mean absolute error in that group as much as possible subject to a constraint on overall mean absolute error.
3. Avoid silently changing the existing M4 alert. Check other thresholds separately.

The first and third are deterministic. The second is a statistical problem. If \(r\) is already the unique conditional median almost surely, changing it on any positive-probability set must increase population MAE. No unqualified universal claim of joint improvement is possible. The method seeks places where a more informative or better calibrated forecast corrects a reference undercall. It must be tested against equally expensive ensembles.

## 1. The largest admissible interval

For arbitrary real \(y\ge T\), \(D(a,r;y)\le0\) holds simultaneously **if and only if**

\[
a\in I_T(r)=[r,\ r+2(T-r)_+].
\]

For \(a<r\), take \(y\) large. For \(r\ge T\), take \(y=r\). For \(r<T\), testing \(y=T\) gives the upper endpoint. Conversely \(D\) is nonincreasing in \(y\) when \(a\ge r\), so its worst value over the tail is at \(T\). This characterizes the maximal interval without knowing the largest possible target.

For an M6 threshold and a reference of 5.8 the safe interval is [5.8, 6.2]. At 6.2 an event exactly at M6 ties the original absolute error. An event at 6.4 is now 0.2 units away instead of 0.6. If the reference is already at or above M6, it cannot change.

Consequences hold for any weighting of records, events, or sequences **within the protected tail**, every higher magnitude cutoff, and any increasing transform of absolute error within that tail. Strict aggregate improvement additionally needs a nonzero move on some actual tail records with a strict gain. The result says nothing by itself about overall MAE, incorrect alerts, or the largest errors among all records.

A conservative alternative (P1) stops at \(T\). In this smaller interval every tail record gains exactly \(a-r\). Its ceiling is real. On the 103 Chile M6+ records, even the infeasible operation of moving every low forecast up to M6 while ignoring all non-tail costs leaves 5 s MAE of 0.5073. The previous structured model achieves about 0.4723 there. Using the full interval is necessary to challenge that result under pointwise protection.

## 2. A common adverse distribution

For a fixed input, let the nominal predictive law have CDF \(F\). As a sensitivity model, consider conditional laws \(Q\) whose density ratio with respect to the nominal law lies between \(1/\rho\) and \(\rho\) with \(\rho\ge1\). For any \(t\),

\[
Q(Y\le t)\le U(t)=\min\{\rho F(t),\ 1-(1-F(t))/\rho\}.
\]

The first inequality follows by integrating the upper density bound on the left of \(t\), the second by integrating the lower bound on the right. For a continuous \(F\), \(U\) itself is attained. Put density ratio \(\rho\) below nominal quantile \(1/(1+\rho)\) and \(1/\rho\) above it. For atoms split the mass at the junction as necessary. This moves probability toward smaller values. The same upper bound on expectation of a nonincreasing loss difference works for any law with CDF at most \(U\), including discrete labels, provided the inequality and its one-sided limits really hold.

The important observation is about **relative** losses. Although absolute loss is V-shaped, \(D\) is constant, then linearly decreasing, then constant in \(y\) for every upward move. Further, \(D\mathbf1\{y\ge T\}\) is nonincreasing exactly when a nonzero upward move satisfies \(D(a,r;T)\le0\). Otherwise the indicator creates an upward jump at \(T\). Thus the full interval from Section 1 makes one and the same \(U\) simultaneously worst for both objectives, for all choices of \(a\) and all nonnegative tail multipliers. This argument extends to multiple upper thresholds at or above \(T\). Outside the interval it can fail.

This is a model of uncertainty, not an assertion of calibration. A literal continuum density-ratio assumption fails for discrete recorded magnitudes against a smooth histogram. For rounded labels one can use a discrete forecast or test the weaker CDF inequality on relevant intervals. The empirical models in this study use the historical uniform-within-bin convention. A single misspecified forecast near the boundary can violate its assumed bound. Quantities called model costs in the tables are **not statistical upper confidence limits**.

## 3. Closed-form act and one training-only price

Let \(C(a)=E_U[D]\) and \(H(a)=E_U[D\,\mathbf1\{Y\ge T\}]\). For \(r<T,\ a\in I_T(r)\) under the continuous convention,

\[
\begin{aligned}
C(a)&=2\int_r^a U(t)\,dt-(a-r),\\
H(a)&=-(a-r)[1-U(T)]+2\int_T^{\max(a,T)}[U(t)-U(T)]\,dt .
\end{aligned}
\]

Both are zero when \(r\ge T\). \(H\) is unnormalized. For a fixed law the tail denominator is action independent. Under ambiguity, maximizing the worst-case **unnormalized** benefit differs from optimizing worst-case conditional MAE. We use the former to choose an action and report the actual conditional MAE separately.

Given a representative set of training inputs \(x_i\) with positive weights \(w_i\), solve the convex program

\[
\min_{a_i\in I_i} \sum_i w_i H_i(a_i)
\quad\text{subject to}\quad
\sum_i w_i C_i(a_i) \le (1-b)\sum_i w_i C_i(a_i(0)).
\]

\(I_i\) intersects the protected interval with any fixed alert-preserving cap. \(a(0)\) minimizes \(C\) over this interval. \(b\) is the fraction of the model's estimated mean improvement that may be used for the tail. Since \(r\in I_i\), the right-hand side is nonpositive. With a strictly negative minimum and \(0<b<1\), strict feasibility gives strong duality. The multiplier on tail risk below is the reciprocal of the usual positive constraint multiplier. A zero constraint multiplier corresponds to the pure tail limit.

For \(k\ge0\), minimize \(C+kH\) separately per input. The optimum is the median under \(U\) with weight \(1+k\) above \(T\), projected onto \(I_i\). Put \(u=U(T)\) and \(h=[1+k(1-u)]/2\). In the continuous case the quantile level is

\[
z =
\begin{cases} h & h\le u\\ u+(h-u)/(1+k)& h>u .\end{cases}
\qquad
a(k)=\Pi_{I_i}\,F^{-1}\!\left[\max\left\{z/\rho,\ 1-\rho(1-z)\right\}\right].
\]

For atomic forecasts use the weighted generalized inverse with weight at the cutoff included. This is a one-dimensional decision, with no change to model probabilities or seismological labels. Neither a scaled waveform nor a model's likelihood is assumed to encode the true final magnitude exactly.

To see why bisection works, take optimal actions at \(k_1<k_2\), write both optimality inequalities and add them. Then \(H_2\le H_1\) and \(C_2\ge C_1\). With positive continuous density across the relevant support and convex action intervals, the weighted cost is continuous. Choose the largest affordable \(k\). If a quantile jumps across an empty bin, the implemented bisection returns an affordable side of the jump. Interpolation between tied minimizers at a discontinuity can be needed for exact constrained optimality. The code caps \(k\) at 256, makes 23 bisections, and falls back to zero price for negligible minimum savings. These are numerical safeguards, so claims of exactness refer to the analytical scalarized act and the stated regular case.

### The frozen P2 implementation

* Five probability vectors come from the unstructured baseline, the free mixture with a learned prior, its equivariant counterpart, and the free and equivariant distance-supervised alternatives. Each uses three trained seeds in the five historical catalogues. The reference is the median of the first vector. The nominal CDF is the equally weighted pool.
* If \(r<3.95\), impose \(a\le(r+3.95)/2\). Otherwise upward moves already preserve the historical alert indicator. This is a conservative extra cap. The higher-cutoff sensitivity further restricts forecasts below \(T-0.05\) to 90% of the gap to that point and freezes others. Crossing other thresholds remains possible.
* Use \(\rho=1/0.88\) and \(b=0.25\) globally, selected on Chile and GEOFON. The constant \(\rho\) puts the lower robust median at the nominal 44th percentile. It has no confidence-level interpretation.
* Fit one scalar \(k\) per training fold and deadline on at most 24,000 of that fold's training inputs. Stratify by \(Y<T-1,\ T-1\le Y<T,\ Y\ge T\), up to one quarter of the sample for each higher stratum, and weight back to the original training-record counts. Labels are used for sampling. The price uses predicted costs, not observed validation errors. In-sample forecasts can be overconfident. No test-set mean, prevalence, neighbouring station or future deadline enters prediction.
* The constraint holds on the weighted training panel under the proposed model. Generalization to fresh covariates and the validity of the envelope are separate questions. A positive mean change in **any** test cell fails the requested empirical criterion regardless of the predicted cost.

## 4. Local alternative and tighter error criteria

P1 uses \(U_1=\min(1,F+0.06)\), an additive upper bound over the traversed interval, and the smaller interval ending at \(T\). Let \(c\) be its projected median. If \(q\) is the nominal probability of labels in the threshold bin or above and \(p\) their training prevalence, raise the action as far as possible while retaining \(p/(p+q)\) of the improvement \(C(c)\). If the action changes the M4 flag, revert it to the reference. This uses a separate constraint per record. P2 permits moving further on rare promising records by pooling the decision constraint over training covariates.

For high absolute errors, fix \(\xi\ge0\). The excess stop-loss cost for \(L_\xi(a,y)=(|a-y|-\xi)_+\) is also nonincreasing in \(y\) for upward actions. The same worst-case distribution applies, with derivative

\[
\frac{d}{da}E_U[L_\xi(a,Y)-L_\xi(r,Y)]=U(a-\xi)+U(a+\xi)-1
\]

away from atoms. Linear combinations give a monotone derivative, hence a scalar root. If the cumulative stop-loss cost does not increase at the **true reference** error quantile for level \(\alpha\), the variational formula for CVaR implies nonincrease of CVaR at that level. A guessed quantile does not give that implication. A bound at every \(\xi\) would imply increasing convex order. The fixed P1 and P2 procedures optimize mean absolute error, and CVaR95 and CVaR99 are independently evaluated.

## 5. What to test next

The strongest threats are an equally effective ordinary weighted ensemble, selection from the historical five catalogues, inaccurate conditional cost estimates, sparse independent sequences, label-scale mismatch and timing leakage. A lower decision loss does not establish that rupture size was physically determined in the observed prefix. A publishable claim would involve a transferable decision result, a serious comparison to parameter- and latency-matched baselines and prospective evidence, including failures.
