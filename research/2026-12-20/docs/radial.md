# Relative MAE when the magnitude can cross the cutoff

[Plan](protocol-263.md) · [Solver](../experiments/radial.cpp) · [Interface](../experiments/radial.py) · [Checks](radial-checks.md) · [Fitting experiment](protocol-264.md)

**How much could the loss on high labels increase if an event reported as M5.0 might actually be M4.99?** We may want to allow 4.99 without letting the worst case put every event at the far edge of its rounding bin. We also want the stations to agree about whether this earthquake belongs to the high group. Conditioning changes the denominator. Even integrating exact conditional scores at every possible rounding width can get the **sign** of the comparison wrong.

We propose a finite calculation for this comparison. Its main results are an algorithm with no numerical integration over magnitude, a counterexample to averaging conditional scores, and a bound on that discrepancy that is attained by two earthquakes. The model is a sensitivity analysis. A rounded label provides no evidence about the distribution of its physical error by itself.

## Setup

Index events by e, with reported value $c_e$, half width R and sequence $g(e)$. Rows i in event e have positive weights $w_i$ adding to $W_e$. Use one latent outcome $Y_e$ for every row in the event. Require
\[
   P(|Y_e-c_e|\le s)\ge s/R \quad(0\le s\le R).
\]
When R is zero take $Y_e=c_e$. Allow any law satisfying this condition for each event. A point mass at the center and the uniform law on the interval are both allowed. Concentrating all probability at the far edge is excluded. The condition is equivalent to the triangular possibility model with contour $(1-|y-c_e|/R)_+$. Indeed the upper bound on mass outside a central interval is the largest contour there, with open or closed endpoints obtained by taking limits. For an arbitrary set, use its least distance from the center. Any dependence between different events is allowed. Only their marginal distributions enter the expected losses below.

For proposals $a_i$ and references $b_i$, let
\[
 d_e(y)=W_e^{-1}\sum_{i\in e}w_i(|a_i-y|-|b_i-y|).
\]
Select a class K equal to the whole line, $[T,\infty)$ or $(-\infty,T)$. For each sequence choose a fixed multiplier $\lambda_g\in[1,\Gamma]$, where $\Gamma\ge1$. Our score is the supremum
\[
 Q_K(a)=
 \sup_{\lambda,P}
 \frac{\sum_e\lambda_{g(e)}W_e E_P[\mathbf 1_K(Y_e)d_e(Y_e)]}
      {\sum_e\lambda_{g(e)}W_e P(Y_e\in K)} .
 \tag{1}
\]
We assume a strictly positive lower bound on the denominator. The [fit](protocol-264.md) stays at the reference if this fails. This is the difference between two conditional mean losses on the same weighted population. Sampling a whole new catalogue, computing a mean over the realized members and then taking its expectation is a different operation.

## Put the averaging inside the ratio calculation

Write $I_e(s)=[c_e-s,c_e+s]$. A law is admissible exactly when we can couple a uniform $S$ on $[0,R]$ with Y so that $Y\in I_e(S)$ almost surely. One implication follows by inclusion. Conversely the quantile of the distance at probability u is at most $Ru$. Couple that quantile to $S=Ru$ and sample the original conditional sign given the distance. This preserves atoms. The coupling can be chosen for every event separately.

At a fixed radius s the event is absent if $I_e(s)\cap K$ is empty, required if $I_e(s)\subseteq K$ and optional otherwise. For present events define
\[
 h_e(s)=\sup_{y\in I_e(s)\cap K}d_e(y).
\]
For a proposed upper limit q let
\[
 f_e(s,q)=
 \begin{cases}
 0 &\text{absent},\\
 h_e(s)-q &\text{required},\\
 [h_e(s)-q]_+ &\text{optional}.
 \end{cases}
\]
Let $B_g(q)=\sum_{e:g(e)=g} W_e E_S f_e(S,q)$. Then **(1) is the unique zero** of
\[
 F(q)=\sum_g\big(B_g(q)+(\Gamma-1)[B_g(q)]_+\big).
 \tag{2}
\]
For the hard interval comparator put S at R. For observed labels put S at zero.

**Proof.** Subtract q times the denominator from the numerator. For fixed multipliers each event maximizes a scalar function at each S. Optional events can contribute zero by leaving the class. The construction below gives measurable selectors, or a limiting sequence for an open endpoint. Select the larger multiplier on sequences with positive integrated contributions. The multiplier is fixed per sequence, so the positive part in (2) must come **after** integration and addition over events. This gives the supremum of the difference. A strictly positive lower bound m on the denominator makes F strictly decreasing, with $F(q)-F(q+t)\ge mt$ for positive t. Its continuity follows from a finite upper bound on mass. The two signs of F characterize being above or below the supremum in (1). This is the generalized Bayes rule for the conditional upper expectation.

The two separately maximized class changes upper bound the corresponding changes under any particular law. Thus, if both are nonpositive, overall MAE cannot rise even after multiplying the masses of the two classes by arbitrary positive factors. This is a statement about the calibration records when used in fitting.

## Calculate every integral without a radius grid

Fix a single event and suppress the subscript. Its relative loss d is continuous and linear between the combined knots of the two sets of forecasts. A sorted scan gives values and slopes. As s grows, the permitted interval expands. The high interval includes the cutoff. Treat the low interval as closed at T **only for a supremum after establishing that it is nonempty**. In particular, if its lower endpoint is exactly T, no low label is possible.

1. Cut the radius axis at zero, R, $|T-c|$ and the distances from c to every forecast of either kind, keeping only interior breakpoints besides the endpoints. On each resulting open interval $(l,r)$, membership type is constant. The two permitted endpoints are affine in s. Loss at each endpoint is also affine there.
2. For this interval the record high value $h(s)$ is the upper envelope of at most three lines. Use the best value inherited from the left endpoint and the two current endpoint losses. On first entry use the limiting endpoint value. To prove the reduction, all points already allowed at l are represented by the inherited value. Every newly covered part between l and s has no interior knot and its maximum is at one end. Update the inherited point at r. Keep a maximizing target along each selected piece.
3. On a required piece integrate the affine height minus q. On an optional piece keep only its positive part. These integrals are trapezoids or triangles. At a constant height equal to q an optional piece can be skipped. This gives the selected numerator and mass for each sequence. Apply the multiplier from (2).
4. Update q to the ratio of those totals. This is a fractional programming iteration. At any q the selected ratio is a feasible value or a limiting feasible value, and $|F(q)|/m$ bounds the distance to the optimum. In exact arithmetic, after the first update the ratios are nondecreasing and the remaining gap contracts by at least the factor in the estimate $Q-q_{\rm next}\le(1-m/M)(Q-q)$, where M is an upper bound on mass. This follows from $q_{\rm next}-q=F(q)/D$ with $D\le M$. The implementation stops at residual divided by forced mass at most $2\times10^{-13}$ or raises an error after 100 iterations.

A maximizing target on a piece is constant, $c+s$ or $c-s$. Its selected distribution is a sum of atoms and uniforms. The uniform parts have disjoint interiors since their absolute displacements use disjoint radius ranges. Sort the atoms and the uniform pieces separately, keeping prefix masses and first moments. For each row the mass strictly below its candidate report, minus the mass at or above it, gives a valid absolute-loss subgradient when multiplied by the row and sequence weight and divided by total selected mass. Summing after multiplication by the affine features gives a plane supporting (1) at an exact maximizer. At any approximate maximizer it still gives a lower plane through the attained value. Recompute the loss using the same masses and moments. At an open endpoint the limiting expression is valid by continuity of the row losses. There is no need to differentiate the changing maximizing law.

With n total reports and J ratio updates, the cost is $O(n\log n+Jn)$ time and $O(n)$ working space, excluding multiplication by forecast features. We use exact integration of linear pieces with floating-point arithmetic for their values and the scalar root.

## How far off can averaging conditional scores be?

For this section fix the sequence weights. Let $q_s$ be the worst conditional change for a single common **hard** radius s. Let $m>0$ and $M$ bound the included mass below and above over the hard-radius scenarios at almost every s. Let $q_-,q_+$ be the essential range endpoints of $q_S$. Then
\[
 \boxed{
 |Q_K-E q_S|\le (q_+-q_-)
 \frac{\sqrt{M}-\sqrt m}{\sqrt{M}+\sqrt m}.}
 \tag{3}
\]
Attainability holds in **both directions** within this relative absolute-loss problem. This is a conditional comparison. With fixed membership, m and M can be taken equal and averaging works.

**Proof.** Let $F_s(q)$ be the supremum of numerator minus q times mass at fixed s. Each affine function in the supremum has slopes in $[-M,-m]$. The same bounds hold for every secant of $F_s$. At $Q=Q_K$ write $F_s(Q)=D_s(q_s-Q)$ with $m\le D_s\le M$, taking any such value on ties. Equation (2) with fixed multipliers gives $E F_S(Q)=0$. Thus Q is the mean of $q_S$ tilted by $D_S$. This is an effective secant weight, which need not equal the optimal included mass at either endpoint. With $\mu=E D_S$, the difference of the two means is bounded by the range times
\[
 \frac{E(D_S-\mu)_+}{\mu}
 \ \le\ \frac{(M-\mu)(\mu-m)}{(M-m)\mu}
 \ \le\ \frac{\sqrt M-\sqrt m}{\sqrt M+\sqrt m}.
\]
The first inequality is the chord over $[m,M]$. The second maximizes at $\mu=\sqrt{mM}$. The same constant is familiar from [sharp total variation bounds in Hilbert's metric](https://arxiv.org/abs/2309.02413). The point here is how the secant arises from moving membership and whether the extremizers are physically realizable as relative MAEs. The formula does not interchange integration and the choice of a sequence multiplier.

**Sharp examples.** Set $T=0$, $R=1$ and $p=\sqrt m/(\sqrt m+\sqrt M)$ with $m<M$. Give a required event of mass m center 2 and unchanged predictions. For the remaining event of mass $M-m$ use the following choices.

* With center $-(1-p)$ the event can enter the high class on the final fraction p of radii. Change prediction from 0 to $-1$, giving constant excess 1 for every included outcome. The maximum uses mass M on this final part and m elsewhere. The largest conditional change receives the larger weight.
* With center p the event is required on the first fraction p of radii. Change prediction from $-1$ to 0, giving constant excess $-1$ on inclusion. The maximum drops this event as soon as possible. It uses mass M on the first part and m elsewhere. Now the smallest conditional change receives the larger weight.

In both cases the tilted fraction of the part of size p is $1-p$. The difference in fractions is exactly the factor in (3).

**A sign reversal.** Use two events of equal mass in one sequence with $R=1$, $T=0$. For the first, center 3, report .13 instead of 0. The excess is $-.13$ throughout. For the other, center 0, use three stations with relative weights $(1,1,2)$. Their original predictions are $(-1,1,-1)$ and the new predictions $(0,0,-1.75)$. At radius s in $(0,1]$ the second event can be excluded or attain excess $(s-.25)/2$ on inclusion. The latter always exceeds $-.13$. The mean of the worst conditional changes at fixed radii is $(-.13+.125)/2=-.0025$. But the correct root satisfies
\[
             -.13-Q+(.75-2Q)^2/4=0,\qquad 0<Q<.375 .
\]
The true worst conditional excess is about **+.0061**. The maximizing law leaves the class on a small portion of radii, and this changes how the mandatory event contributes after normalization. The [unit checks](../tests/test_radial.py) include the reversal.

## Prior work and limits

[Chassein and Goerigk](https://arxiv.org/abs/1610.05127) study compromise solutions averaged over uncertainty sizes. [Guillaume, Kasperski and Zieliński](https://arxiv.org/abs/2111.14071) and their [later framework](https://arxiv.org/abs/2210.15193) study distributional ambiguity induced by possibility models. [Conditional models and inference, §2.5](https://people.idsia.ch/~zaffalon/papers/2010jspi-regular.pdf) give the generalized Bayes rule. Learning from [imprecise annotations](https://arxiv.org/abs/2609.34285) and measuring improvement relative to [a reference decision](https://arxiv.org/abs/1805.08593) are established areas.

Our candidate contribution is the specific combination of shared continuous targets, a changing outcome class, compared absolute losses, a fast supporting-plane calculation and a sharp characterization of a tempting shortcut. This literature check cannot establish priority. The choice of concentration envelope is substantive. There is no reason to assume an archive has no errors larger than half its reported step. If the application concerns physical uncertainty, the half width and shape must be validated separately.
