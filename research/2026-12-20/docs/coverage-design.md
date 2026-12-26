# How much average regret buys one decision with two small errors?

[Study plan](protocol-229.md) · [Earlier price-by-price question](class-design.md)

Suppose an algorithm fits a library of possible magnitude estimates. Now we want one estimate with high accuracy on large earthquakes and no increase in mean error. This is different from asking whether the algorithm's designated output at every possible training weight was the correct one. We can reuse a candidate trained at any weight. We may also average the predictions of two candidates.

Here is a proposed sharp result about this difference. Work in units in which the **two risks** each belong to [0,1]. For example, labels and reports in an interval of width M give this property for MAE divided by M, including conditional MAE. A dataset with zero high labels does not define a conditional risk. The theorem needs both risks defined. All statements concern the risks under **one fixed law**.

## From a library to a single forecast

Let A be the attainable pairs of risks and let B be a nonempty subset of available pairs. Use compact sets, taking closures and limiting solutions if needed. For price t in [0,1], write
\[
 L_t(a)=(1-t)a_0+t a_1,\quad V(t)=\min_{a\in A}L_t(a),\quad
 H(t)=\min_{b\in B}L_t(b),\quad D(t)=H(t)-V(t).
\]
The need for a higher risk to match an arbitrary comparator is
\[
 \delta=\max_{a\in A}\min_{b\in\mathrm{conv}(B)}\max_{i=0,1}(b_i-a_i)
       =\max_{t\in[0,1]}D(t).
\]
Indeed the maximum over coordinates equals the maximum weighted sum over t. For fixed a, bilinear minimax exchanges that maximum and the minimum over the convex hull. Then maximize jointly over t and a. We can replace A by its convex hull. Geometrically this is the one-sided additive epsilon indicator of the convex upper sets, or their Hausdorff distance in the maximum norm since they are nested. The upper sets include arbitrary nonnegative increases of either coordinate.

A minimizer for a fixed a can be taken on the exposed lower face at some maximizing t in its minimax problem. This face is a point or segment. Two available predictions suffice with **one common mixture weight**, even when different records have different predictions. Randomization gives the displayed risks. For convex losses such as MAE, the deterministic weighted average of the two outputs is at least as good in both coordinates. It can be strictly better. This argument requires no ordering along the path.

If a candidate somewhere in A improves on a reference by at least $s_0,s_1$ in the two risks, some two-member mixture improves by at least $s_0-\delta,s_1-\delta$. In particular we need $s_0\ge\delta$ and $s_1>\delta$ to infer the project's strict criterion from this argument. A comparator exactly matching overall error might lack the required margin. This is an existence statement. No method can guarantee strict high improvement against a reference that is already optimal there.

## Exact price design

For **every** such problem,
\[
  \boxed{\quad \delta^2 \ \le\ \tfrac34 D(0)+\int_0^1 D(t)\,dt+\tfrac34D(1).\quad} \tag{1}
\]
Equivalently the squared worst loss is at most **2.5** times the average loss for probabilities .3 at either endpoint and .4 spread uniformly. No probability design allows a smaller universal factor. The bound also holds if the right side substitutes a larger, measured regret $L_t(b_t)-V(t)$ for each D(t), when all issued $b_t$ are in the library. This latter version can be loose if the library assigns bad prices to its own good candidates. It says nothing about the worst *assigned* prediction, a question addressed [separately](class-proof.md) under stronger structure.

### Upper bound

Take a maximizer t with $d=D(t)>0$ and choose an a optimal at t. In either direction, D dominates the positive part of the difference between H and the line $L_v(a)$. By concavity of H it even dominates the difference using the chord from t to the endpoint in place of H. Thus on the left and right, at distance x from t, D is at least
\[
 (d-Lx)_+,\quad (d-Rx)_+,\qquad
 L=\frac{H(t)-H(0)}{t}-(a_1-a_0),\quad R=\frac{H(t)-H(1)}{1-t}+(a_1-a_0).
\]
Use only the defined side at an endpoint. The slopes of both envelopes are bounded by one in absolute value. Consequently $L,R\le2$, and $L+R\le2$ at an interior maximum. Defined slopes are nonnegative by maximality of d.

A side of length s and decline k contributes at least
\[
 J(s,k)=\int_0^s (d-kx)_+\,dx+\tfrac34(d-ks)_+
       \ \ge\ \min\{\tfrac34d, d^2/(2k)\}.
\]
For positive k, J is concave up to $s=d/k$ and constant thereafter, so its minimum is at zero or the breakpoint. Use only the first alternative for k zero or a missing side of length zero. When both sides take the second alternative their sum is at least $2d^2/(L+R)\ge d^2$. Otherwise one contributes at least $3d/4$, the other at least $d^2/4$ and $d\le1$. This proves (1).

### Matching lower bound within absolute-error regression

For any design with factor C, let $\nu$ be its probability measure multiplied by C. It must integrate each gap below to at least the square of its maximum. Use low and high conditional MAE on binary labels 0 and 1.

| Input and available forecasts | Gap | Required integral |
|---|---|---:|
| Uninformative signal, only the constant 1 | $D_0(t)=(1-2t)_+$ | 1 |
| Same, only the constant 0 | $D_1(t)=(2t-1)_+$ | 1 |
| Signal reveals label, both constants available | $D_m(t)=\min(t,1-t)$ | 1/4 |

A contains all [0,1]-valued functions of the signal. The missing decisions and the two constant predictions also give equality for deterministic averaging in the relevant worst comparisons. Since $D_0+D_1+2D_m=1$ identically, $C\ge2.5$. These are three different tasks under one design.

For overall MAE and high MAE with high prevalence p, prices for the conditional problem become $p+(1-p)t$. Letting positive p tend to zero recovers all three lower bounds by uniform convergence. This proves sharpness **uniformly in prevalence** for a single design. It does not assert optimality when the design can depend on a fixed positive p. The conditional version alone also covers the full problem with low and high risks as the two coordinates.

## Which features of the design are necessary?

* **Uniform only costs 4.** D is 2-Lipschitz. From a maximizer there is a side at least 1/2 long, hence its area alone is at least $d^2/4$. The first binary task attains this.
* **With equal endpoint masses e and uniform remainder**, the sharp factor is $\max\{4/(1+2e),1/(1-2e)\}$. The lower bounds follow from the table. Up to e=.3, interpolate the uniform bound with (1) in probability units. Above .3 interpolate the .3 design with a measure supported only at the endpoints, using nonnegativity. At e=.5 the middle gap is completely invisible. Thus .3 is unique in this family.
* **There are multiple optimal designs in general.** The proof below gives continuous freedom to move some probability. No claim of universal uniqueness is needed.
* **No better power is possible.** For any design and any exponent $\gamma<2$, no finite factor can bound $\delta^\gamma$ by its mean gap in every problem. Partition [1/4,3/4] into n equal intervals. Some open interval has mass at most $1/n$. In that interval, a gap shaped like a tent of height proportional to $1/n$, vanishing at the ends and outside, forces the ratio to grow at least as $n^{2-\gamma}$.

For the last example put switches at the left and right ends l and u, with midpoint t and $m=\max(t,1-t)$. Conditional on the low label, give two signals probabilities $l/(2m),u/(2m)$. Conditional on high, give them probabilities $(1-l)/(2m),(1-u)/(2m)$. Give leftover mass to class-revealing signals. For price v and a signal with switch r, reporting 0 costs $v(1-r)/(2m)$ while 1 costs $(1-v)r/(2m)$, with linear interpolation between. The library must predict the same value for both switches, the oracle can split them. Both can be perfect on leftover signals. The gap rises and falls linearly with peak $(u-l)/(4m)$. The construction also shows why fixed finite fitting weights cannot certify arbitrarily accurate coverage without a mesh term.

### An explicit second optimal design

First strengthen the chord bound. At an interior peak write $h=H(t)$. Each available risk line has coordinates in [0,1] and value at least h at t. Thus
\[
 H(0)\ge[(h-t)/(1-t)]_+,\qquad H(1)\ge[(h-1+t)/t]_+.
\]
Substitution gives $L+R\le1/\max(t,1-t)$. For example if $t\le1/2$, the bound as a function of h increases to $1/(1-t)$ at $h=t$, stays there until $h=1-t$, then decreases. Reflect for the other side.

In the unnormalized measure of (1), shift one tenth of the uniform component within [0,1/4] to the two ends of this subinterval, half to each. Do the same in [3/4,1]. This preserves total mass. If the peak is in [1/4,3/4] or at 0 or 1, the lower tent used in the proof is convex on both shifted intervals. Its integral can only increase by replacing uniform mass by equal endpoint masses. If the peak is in the open outer quarters, $L+R\le4/3$. The two-second-alternative proof now gives at least $1.5d^2$. With a first alternative it gives at least $.75d+3d^2/8\ge1.125d^2$. The changed measure still dominates .9 times the old measure and $.9(1.125)>1$. This proves the claim, and any mixture of the two designs works.

## Numerical and statistical qualifications

With endpoints included, replace the integral in (1) by the trapezoid rule with largest spacing h. Add **$h^2/4$** to the right side. Indeed the integral of V dominates its trapezoid. For concave H, a downward slope jump of size c at x within [a,b] contributes $c(x-a)(b-x)/2\le c h^2/8$ above the chord. Integrate against its nonnegative curvature measure, whose total mass is at most two. This proves the bound without a smoothness assumption. A symmetric hidden interval of length h around the midpoint attains equality in the squared bound when the library has both constants on the two switches above. A different question is how to choose the finite grid itself, covered by [P230](protocol-230.md).

For a fixed finite library of K candidates and a fixed reference, consider independent evaluation groups with known nonnegative weights summing to one separately per risk. Let the group-level normalized losses be in [0,1]. Evaluate each candidate's paired excess over the reference, then optimize any mixture by the **linear average** of these excesses. With probability at least $1-\eta$, simultaneously for every mixture, the true excess is bounded above by the calculated excess plus
\[
 \sqrt{2\log(2K/\eta)\sum_g w_{ig}^2}
\]
in coordinate i. This is the one-sided weighted Hoeffding inequality for ranges of width two and a union bound, followed by linearity. For a deterministic average, convexity gives the same one-sided upper bound. It can be extremely wide. The argument needs independence at the group level and candidates chosen outside that evaluation sample. Only fixed weights, or weights fixed under the conditioning defining the target, qualify. It does not automatically cover ratio estimates with random denominators, adaptive training on those groups or repeated inspection of the same test catalogue. The earthquake comparisons remain exploratory.
