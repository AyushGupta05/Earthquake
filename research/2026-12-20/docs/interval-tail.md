# Comparing upper tails when the true label is uncertain

[Plan](protocol-256.md) · [Original paired comparison](paired-shortfall.md) · [Native sweep](../experiments/interval_tail.cpp) · [Witness](../experiments/interval_tail.py) · [Which other risks work?](label-spectra.md)

If a catalogue magnitude is rounded, both forecasts still refer to the **same** earthquake. Granting the candidate its most unfavorable label and the reference its most favorable one independently can give a very loose bound. Here we solve for a common label. The loss in this calculation is the absolute residual. MAE on earthquakes above a cutoff is a separate question.

## Setup and result

We have n rows, candidate reports $a_i$, baseline reports $b_i$ and possible outcomes $y_i\in I_i=[L_i,U_i]$. Each supplied population j gives probability weights $w_{ji}$ to the same rows. They can overlap. Use the same population mixture $\pi$ and labels for both reports. Let $S_p$ denote the mean of the largest p fraction of a loss distribution, splitting mass at ties. Write $0<l\le p\le u\le1$. We seek
\[
 D=\max_{\pi,p,y}\{S_p(|a-y|;\pi)-S_p(|b-y|;\pi)\}.
\]

**Proposed result.** There is an exact search using at most three reference thresholds per row. Each threshold gives one deterministic label vector, simultaneously for every population mix and tail size. Even if each row could split its mass among arbitrary labels in its interval before scoring, the largest gap would be the same. With M populations the sweep takes $O(nM\log^2(2n)+nM^2)$ time and $O(nM)$ space. Recovering the actual population and tail-size witness can use the existing paired solver. All these statements concern a finite problem. Different observations of one event have separate intervals here, so the result is an upper bound if their labels must also agree with each other.

## The reduction

For one reference threshold s and one row, suppress subscripts and put
\[
 d=\operatorname{dist}(b,I),\quad \beta(s)=(d-s)_+,\qquad
 J(s)=I\cap[b-\max(d,s),\,b+\max(d,s)].
\]
Set $A(s)=\max_{z\in J(s)} |a-z|$ and choose an endpoint $z^*(s)$ attaining it. Then, for **every** candidate threshold t,
\[
 \sup_{y\in I}\big\{(|a-y|-t)_+-(|b-y|-s)_+\big\}
     =(A(s)-t)_+-\beta(s). \tag{1}
\]

Indeed projection of y onto $J(s)$ reduces the reference hinge to its minimum $\beta(s)$. The reduction is exactly the distance moved. The candidate hinge is 1-Lipschitz, so this change cannot reduce the difference. The farthest endpoint maximizes all the candidate hinges together. This last detail permits one common label even before minimizing over t. It also bounds every randomized conditional law of the label by the same deterministic choice.

The reference expected shortfall is a minimum over s of its threshold objective. Subtracting it produces a maximum. Apply (1) at that s. With $E_j$ denoting expectation under supplied population j, obtain
\[
 D=\max_{s,\pi,p}\left\{S_p(A(s);\pi)-s-p^{-1}\sum_j\pi_j E_j\beta(s)\right\}.
 \tag{2}
\]
The maximizing labels from (1) also achieve D in the original problem. Their reference threshold objective can only fall on minimization, and D was an upper bound. In particular no interchange of a generic label maximization and threshold minimization has been assumed.

Set $\lambda=\pi/p$. The admissible set is a simplex truncated to $1/u\le\sum_j\lambda_j\le 1/l$. At fixed s the objective before minimizing over t is affine in $\lambda$ and convex continuous in t on a compact interval containing the loss range. The same minimax step as in the [paired comparison](paired-shortfall.md) gives
\[
 D=\max_s\min_t\max_{\substack{1\le j\le M\\q\in\{l,u\}}}
 \left[t-s+\frac{E_j(A(s)-t)_+-E_j\beta(s)}q\right]. \tag{3}
\]
The earlier support theorem applies after the maximizing labels have been fixed. Some worst case uses one population at any admissible p, or at most two populations at an endpoint of the band. For a fixed mixture the statement about labels holds without this change of coordinates.

### A finite set of s

Take the union of $d_i, |L_i-b_i|, |U_i-b_i|$ across rows. On the interval between successive values the two endpoints of each $J_i$ are affine, so $A_i(s)$ is convex and $\beta_i(s)$ is affine. For fixed $\pi,p$, $S_p$ is convex and coordinatewise nondecreasing in the loss vector. It maximizes a weighted sum over allocations of p mass. Expression (2) is therefore convex on this interval and its maximum is at an endpoint. Reference thresholds below the smallest possible loss or above the largest are unnecessary. This argument uses (2), since minimizing convex functions without joint convexity would not generally preserve convexity.

Checking just the corners of the **label box** can fail. Take three equally weighted rows, all intervals $[-2,2]$, $p=1/2$, $a=(1,-3,-3)$ and $b=(1,1,2)$. The largest gap at the eight corners is 4. At $y=b$ it is $14/3$. This is optimal because the difference is at most the upper-tail mean of $|a-b|$ by the triangle inequality and subadditivity.

## A sweep with two changing lists

Let r and R be the nearer and farther distances from b to the endpoints of I. Write $A_0=|a-\operatorname{clip}(b,I)|$, $A_1=A_0+r-d$ and $A_\infty=\max(|a-L|,|a-U|)$. The path starts constant at $A_0$. If b is inside I, the expanding interval initially reaches length s on the side moving away from a, and the path rises at unit speed to $A_1$ at r. If b is outside, $d=r$ and there is no first rise. From r to R the path equals the larger of $A_1$ and $A_\infty-(R-s)$. Indeed, the remaining endpoint can only overtake the old maximum while moving away from a, at speed one. Thereafter the path is constant. There can be **two** rises. For $b=0,a=.5,I=[-.2,2]$ they are separated by a plateau.

Each path therefore switches a constant number of times between a fixed value and $s+c_i$. Sort all switches and the test thresholds. Maintain two ordered lists of possible coordinates, one for fixed values and one for moving intercepts. Store suffix mass and first moment for each population with Fenwick trees. Delete and insert when a row switches. The remaining reference term $E_j(d-s)_+$ needs only the weight and first moment of the still larger d values.

For any t the two trees return candidate hinge expectations and their right derivatives in $O(M\log(2n))$. The maximum in (3) has right derivative equal to the largest right derivative of its active terms. Binary search the fixed keys and the shifted moving keys separately for the first nonnegative right derivative, retaining the tightest bracket and the ends of the candidate range. Unoccupied keys only subdivide the intervals. On the final bracket all $2M$ functions in (3) are affine. The minimum of their upper envelope is the largest of the following lower bounds.

* For each line use its own minimum on the bracket.
* For each two lines with opposite strict slopes use the value of their unique constant convex combination.

At a boundary minimum an active line has the required sign. At an interior minimum the active slopes bracket zero. This proves the last step and gives the stated complexity. To skip rows safely, lower-bound both tail thresholds using the smallest upper-u quantile across populations of each report's minimum possible loss. A row with **both** maximum losses strictly below their respective bounds can be replaced by the same mass at zero on both sides. Its probability is retained.

The implementation normalizes the loss scale for the sweep. At the selected s it reconstructs actual labels and recomputes the maximum over the band and mixtures with the fixed-label solver. The audit then integrates the returned witness directly on all original rows.

## Which outcomes admit this simplification?

Let $C(x,y)$ be continuous, zero on the diagonal, and strictly increasing in y's distance from x on each side separately. Use the same loss on both forecasts on a real interval. A randomized label replaces a row with a distribution of labels in its admissible interval, each shared by both reports.

**Proposed characterization.** Fix any $0<p<1$. Randomized labels never increase the worst difference of the two expected shortfalls on any finite instance if and only if
\[
 C(x,y)=C(x,z)+C(z,y)\quad\text{for z between x and y}. \tag{4}
\]
This includes absolute loss and pinball loss. It excludes squared loss. At $p=1$ every loss works by linearity.

**Sufficiency.** In (1) replace absolute distances by C and form $J(s)$ as the sublevel interval of the reference loss at $\max(d,s)$, with d its minimum. For y outside J and z its projection, (4) gives $C(b,y)-C(b,z)=C(z,y)$. The usual directed triangle inequality follows from (4) and nonnegativity by considering the three orders. Hence $C(a,y)-C(a,z)\le C(z,y)$. This proves the same projection step. The path and finite-threshold argument also carry over, measuring movement in the directed cost of the side that moves. The provided numerical sweep uses absolute errors.

**Necessity.** Use one uncertain row of mass $q=\min(2p/3,1/2)$ with losses $A(v)=C(a,v)$ and $B(v)=C(b,v)$ on I. Add the same mass at a deterministic row with candidate loss $\max_I A$ and reference loss zero. This is possible using a maximizing label and the reference that reports it. Put any remaining mass at zero on both sides. We have $q<p<2q$. In the candidate tail the uncertain row supplies $h=p-q$ mass after taking the fixed row. Its entire q mass fits in the reference tail. Subtract the constant contribution of the fixed row and multiply by p. A randomized row achieves
\[
 h\max_I(A-B)-(q-h)\min_I B.
\]
For an upper bound, split the uncertain mass between its selected and unselected parts. For attainment assign h mass to a maximizer of $A-B$ and the rest to a minimizer of B. The selected candidate loss is at least the unselected one by the two optimalities.

Consequently, equality for deterministic labels requires the unique minimizer of B to maximize $A-B$. Take z between x and y and I the segment from z to y. With $a=x,b=z$ this gives $C(x,y)\le C(x,z)+C(z,y)$. With $a=z,b=x$ it gives the reverse. Thus (4) is necessary. This proof needs no derivatives.

For a strict example, take squared error, $p=.75$, two equal masses, an uncertain label $v\in[0,1]$ with forecasts $-1,0$, and a fixed row with losses $4,0$. A deterministic v gives at most $10/3$. Splitting the first row equally between 0 and 1 gives $11/3$.

On a real interval (4) is equivalent to two strictly increasing continuous primitives, one in each direction. Use $G_+(y)-G_+(x)$ for $y\ge x$ and $G_-(x)-G_-(y)$ for $y\le x$. To construct them, accumulate directed distances to or from a fixed origin, changing sign on its other side. Translation invariance further reduces them to linear primitives by continuity and additivity. The asymmetric slopes of pinball loss are a special case. See the [spectral extension](label-spectra.md) for why several tail levels scored together can differ from checking each level.

## Scope and closest work

[Rockafellar and Uryasev](https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf) give the threshold representation of conditional value at risk. [Fiechtner and Blanchet](https://arxiv.org/abs/2504.10796) study distributionally robust regret with transport budgets. [Pukdee, Ke and Gupta](https://arxiv.org/abs/2510.20925) address learning from interval targets. [Hoga and Dimitriadis](https://arxiv.org/abs/2106.11104) and [Holzmann and Klar](https://arxiv.org/abs/2109.02432) analyze forecast comparisons with proxy outcomes. We investigate deterministic interval sensitivity of two different upper-tail integrals under the same outcome choices.

[Quantile scoring functions](https://arxiv.org/abs/0912.0902), their [mixture representations](https://arxiv.org/abs/1503.08195) and [order sensitivity](https://arxiv.org/abs/1711.09628) have established theories. Ordered additivity here concerns the effect of splitting atoms in a paired risk difference. It does not assert consistency for a given statistical functional. The reduction, converse and computational claims are proposed results. A search of these literatures cannot establish priority.
