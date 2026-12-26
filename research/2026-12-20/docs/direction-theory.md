# When is it safe to choose a regression update after calibration?

26 December 2026 · Research note for independent challenge · [Empirical motivation](direction-geometry.md) · [Earlier decision](decision-report.md)

## Claim under investigation

Fit a one-parameter path of predictors before opening a calibration sample. Demand that one choice pass every predeclared risk comparison. Can we give the user a **set** of choices, any of which can be used after seeing the calibration results? We want the probability of including even one harmful choice to be at most $\alpha$. Abstention is allowed. This differs from optimizing the size of a benefit, estimating simultaneous confidence bands for every comparison, or protecting future performance against an arbitrary population change.

The following is a proposed proof, with finite-sample statements. It needs independent mathematical and priority review. It gives the research a failure criterion. A result already covering this combination of hypotheses and power would substantially reduce its value as a methods contribution.

## Setup

Condition on all prior fitting and design choices. Let $j=1,\ldots,K$ index **requirements**. A single scalar $s\in[0,1]$ indexes the entire decision, including any catalogue- and deadline-specific prediction rules fixed earlier. Write $f_j(s)$ for the true mean signed excess loss, smaller being better. Our conservative target set is

$$
I=\{s:f_j(s)<0\text{ for every }j\}.
$$

The scientific question allows an overall tie. We use a strict inequality for both losses to give a sufficient statistical certificate. Exact ties, including keeping the baseline, can be reported separately. Keeping one baseline does not imply beating another one.

A group $g$ may contain dependent observations. With nonnegative weights $w$, a prediction $q_i(s)=b_i+s(a_i-b_i)$, and a fixed reference $r_{ij}$, one possible group loss is

$$
X_{gj}(s)=\sum_{i\in g}w_{ij}H_{ij}
\left(|q_i(s)-Y_i|-|r_{ij}-Y_i|\right).
$$

$H=1$ for the overall endpoint or $H=1\{Y\ge T\}$ for high labels. The threshold, reference and weights may vary by requirement. Normalize by a **positive constant** if helpful. For independent identically sampled groups, the recording-weighted population comparison has sign given by $E X_{gj}$ when $0<E\sum_i w_{ij}H_{ij}<\infty$. We require an integrable weighted reference absolute loss and integrable total weighted displacement bound for finite population MAEs. If only the paired differences are integrable, the sign statement concerns expected paired excess alone. Each recording-weighted MAE is a ratio of expectations. Equal weighting of group means is a different estimand. A group can have zero high records. A population with no high records has no high-label MAE.

All of these curves are convex. Nonnegative mixtures, different affine start and end predictions by group, and fixed uncertainty margins preserve convexity. Direction, representations, deadlines, thresholds, acceptable drift, designs for obtaining labels and any tie breaking for the path must be specified independently of the data used to justify the guarantee. Dependence across requirements is allowed. Independence or another sampling model is needed **within a requirement** to build valid tests.

## 1. A reduction to two population boundaries

**Proposition.** Suppose $f_j$ are continuous convex functions, with finite one-sided derivatives on the relevant sides. At each fixed $j,c$ we have a level-$\alpha/2$ test of each of the following composite nulls.

$$
R_j(c):\quad f_j(c)\ge0,\quad f'_{j,+}(c)\ge0,\qquad
L_j(c):\quad f_j(c)\ge0,\quad f'_{j,-}(c)\le0 .
$$

At $c=1$ use only the value for $R$ and at $c=0$ use only the value for $L$. Define the reported set by deleting $[c,1]$ for every right null we fail to reject, and $[0,c]$ for every left null we fail to reject. Use measurable tests and a measurable reported set. Then

$$
\Pr\{\widehat I\subseteq I\}\ge 1-\alpha.
$$

The bound has no factor for $K$ or the resolution of a search. A fixed grid admits its own exact version. Use strictly ordered grid points, one-step outward secants in place of one-sided derivatives and the same endpoint conventions. The guarantee then covers the grid. Convexity extends it to the convex hull of certified grid points. Blindly skipping possible boundary locations in a continuous algorithm would need justification.

**Proof.** Each true right null rules out a final interval by convexity. Each true left null rules out an initial interval. For a particular requirement its strictly good set is an interval, possibly empty. For a nonempty good interval, each excluded endpoint on its right has nonnegative outward derivative at the nearest excluded point, and the analogous result holds on the left. If no point is good, take a minimizer. Both applicable outward conditions hold there. This includes a minimizer at the edge using the endpoint conventions. Thus all bad points for a given requirement can be covered by at most one true ray from each side. For the union of bad points over all requirements take the longest of the chosen left rays and the longest of the chosen right rays. They are defined by the population, independent of the calibration outcomes, and may overlap. Whenever both corresponding tests retain their true nulls every bad point is deleted. A union bound over at most two errors proves the assertion. On a grid the same argument uses the nearest bad index or an index minimizing the sequence. $\square$

A variant needs only individual confidence sets. If $I_j$ are intervals and a procedure supplies $\widehat I_j\subseteq I_j$ with probability at least $1-\alpha/2$ separately for each $j$, then $\bigcap_j\widehat I_j\subseteq\bigcap_j I_j$ with probability at least $1-\alpha$. At most two population intervals determine the intersection, also when it is empty. More generally, any **a priori bound** $h$ on the number of population sets needed to represent their intersection gives that result with $\alpha/h$. A nonempty convex polygon in the plane may need every facet. The small witness for *infeasibility* from Helly's theorem does not give a small description of every nonempty intersection.

Another view of the first proposition is confidence-set inversion. For each side the unknown extremal bad boundary is a single population parameter. Failure to exclude it is enough for coverage. The data do not have to identify which requirement defines the boundary. This observation alone is simple. A paper would need the implementable tests, a precise comparison with established testing procedures and a substantive separation in power.

## 2. Implementable tests

Test each value and outward slope at level $\alpha/4$. Reject the composite null if either one rejects its own nonnegative-mean null. More generally one may use **any** level-$\alpha/2$ test of that joint null. For example, on independent identically distributed observations, for fixed $c$ and side, combine the value and the outward slope in nonnegative proportions chosen from the past only. If the combined observation $Z_i$ is scaled to $[-1,1]$, $\prod_i(1-\lambda_i Z_i)$ with predictable $\lambda_i\in[0,1]$ is a nonnegative supermartingale under the joint null. A prespecified mixture or a predictable choice of bets is possible. Selecting a bet or a direction by maximizing that product on the evaluation sample requires a further argument. The product construction needs conditional moment validity at each step. Merely having independent groups with different means whose sum obeys a constraint is insufficient.

**Shortcut for a fixed design.** For each $j$ let the losses above be independent across groups with fixed inputs, fixed nonnegative weights and possibly different conditional label laws. Use $f_j=\sum_g E X_{gj}$, $\widehat f_j=\sum_g X_{gj}$. Define a deterministic bound

$$
D_{gj}=\sum_{i\in g}w_{ij}
\left(\max\{a_i,b_i,r_{ij}\}-\min\{a_i,b_i,r_{ij}\}\right),\quad
B_j=\sqrt{2\log(4/\alpha)\sum_g D_{gj}^2}.
$$

Report the entire intersection of $\widehat f_j(s)+B_j<0$. This is a possibly empty interval obtainable by solving a piecewise linear problem. There is no need to fit a distribution or to bound the label itself. All large weights and group sizes enter the bound.

**Proof.** At each of the two population witnesses above, let $e=1$ for a right ray, $e=0$ for a left ray. The group loss is at least its one-sided supporting line through $c$ along the ray. The expected sum of the lines at $c$ and $e$ is nonnegative under the corresponding null. One-sided differentiation commutes with expectation by the fixed summable bound on displacement. At the near endpoint a row contribution before weighting has range length at most twice the diameter in $D$. At the far endpoint, write $u=q_i(c),v=q_i(e),r=r_{ij}$. Its value before multiplication by $H$ is
$$
\xi_u(Y)(v-Y)-|r-Y|
$$
with $\xi_u$ the appropriate sign, including a supporting sign at equality. The two limits at $Y=u$ are $(v-u)-|u-r|$ and $(u-v)-|u-r|$. All values are bounded below by $-|u-r|-|v-u|$ and above by $|v-r|$ by the supporting-line inequality. The width is at most $|u-r|+|v-u|+|v-r|$, twice the diameter of three points on a line. The interval contains zero, so the indicator does not enlarge it. The group range length is at most $2D_{gj}$. Hoeffding's inequality applied to the two fixed endpoints on each of at most two rays bounds the probability that any of the four sums falls strictly below $-B_j$ by $\alpha$. When none does, interpolation of each supporting line excludes a false approval everywhere along the corresponding ray. $\square$

For random groups use a bound valid **before** observing them. For example, if the summed weighted diameters in any group are at most $D$ almost surely, the far tangent can range from $-2D$ to $D$ across designs. Using $3D$ as the range length in Hoeffding's inequality is sufficient. Substituting the observed diameters and claiming future-population coverage would change the argument.

## 3. Which guarantees can be powerful?

**Feasibility is not approval.** Let $V_j=(\sum_gD_{gj}^2)^{1/2}$ and $s_*$ be a fixed truly good point. For the fixed-design shortcut, if
$$
-f_j(s_*)\ \ge\ B_j+V_j\sqrt{2\log(1/\beta_j)}
$$
for positive $\beta_j$ with $\sum_j\beta_j\le\beta$, the procedure contains $s_*$ with probability at least $1-\beta$ for $V_j>0$. This follows by the upper tail at $s_*$ and a union bound. A zero-range constraint must be checked deterministically. With one close requirement use $\beta/2$ there and $\beta/[2(K-1)]$ on the rest for $K>1$ in the **analysis**. There is no need to know the close requirement. Its required margin is then independent of $K$ if the others are far enough away. When many requirements are near their limits, power can depend strongly on $K$.

**Special case that must be a control.** If $r=b$ for every constraint, the paired convex excess vanishes at zero. Dividing by positive $s$ gives a nondecreasing function for every unit. Then the bad set for $s>0$ is at most one final interval for the whole family. With monotone tests, fixed-sequence testing from small to large or one test at the limiting first bad point suffices at level $\alpha$. On a fixed grid this follows by the first true null alone. This is one reason [previous work in this project](rays.md) and ordinary fixed-sequence testing are crucial baselines. For simultaneous references with different intercepts there need be no known feasible anchor, even approximately.

**Effective high support.** Suppose for illustration that groups are iid and $p$ is the probability of a group carrying any high mass. Conditional on its count $m>0$, the sequence of active groups in original order is iid from the conditional law. For a high comparison its numerator is zero on the other groups, so its sign is unchanged by conditioning. Apply a test using only active groups and a prespecified bound on their contributions. If $m=0$, do not certify a high improvement. Conditional validity of each such pointwise null test implies unconditional validity. Different requirements can have different active samples. This uses iid groups, not fixed unequal designs. It does not permit replacing unequal recording counts by equal group weights.

For bounded single-record groups, with high-label absolute-error differences in $[-D,D]$, the typical one-comparison resolution is of order $D/\sqrt{np}$ at fixed error probabilities. To see necessity, let high cases have probability $p$ and within them let the paired difference be $\pm D$ with probabilities $1/2,1/2$ under the null and $(1-\eta)/2,(1+\eta)/2$ under improvement. This is realized by placing the two high labels on opposite sides of two fixed actions, with a threshold below them and ordinary labels below the threshold. All ordinary observations have the same distribution under both laws. For $n$ independent observations the chi-squared divergence of the alternative from the null is $(1+p\eta^2)^n-1$. Hence the difference in approval probabilities is at most $\frac12\sqrt{(1+p\eta^2)^n-1}$. It cannot be large when $np\eta^2$ is small. A fixed ordinary improvement can be supplied by putting the baseline above the proposal on ordinary observations or by using a separate stratum. This lower bound is for the difficulty of the high comparison, even when the ordinary constraint is easy.

**Many close requirements obstruct power even for a single choice.** Take independent channels with $n$ independent signs each. In the good world each sign has expectation $-\eta$. In null $k$ only channel $k$ has mean zero, so strict improvement fails. Under the good world the uniform mixture of these $K$ null laws has chi-squared divergence
$$
\big[(1-\eta^2)^{-n}-1\big]/K .
$$
Indeed each likelihood ratio has mean one, independent ratios have cross moment one, and the same-channel second moment is $(1-\eta^2)^{-n}$. A procedure approving with probability $1-\beta$ in the good world and at most $\alpha$ under each null therefore needs this expression at least $4(1-\beta-\alpha)^2$ when $\alpha+\beta<1$. For small $\eta$ it takes order $\log K$ in $n\eta^2$ to achieve uniform power. This is a limitation on **finding** a benefit when all requirements are tight, compatible with level control that has no multiplicity factor.

## 4. A two-parameter obstruction

The following lower bound investigates exactly what changes if a user can choose freely among **two** parameters after calibration. It concerns inner-set coverage and inclusion of a particular promising point. It does not rule out certifying a different point or a single point fixed before calibration.

Use the disk $\|\theta\|_2\le1$ and $K\ge3$ equally spaced unit vectors $u_k$ around the circle. For each channel collect $n$ independent signs $Z_{ik}=\pm1$, independent across channels. Let
$$
f_k(\theta)=u_k^\top\theta-1+E Z_{ik}.
$$
These are ordinary paired MAE comparisons up to a fixed positive factor. Within a group, make one deterministic record with label zero, action $2+u_k^\top\theta$ and reference three. Make a second with action one, reference zero and label zero or one, producing $+1$ or $-1$ respectively. Sum the differences. To add an easy high requirement one can give both initial rows labels below two and add a third record at three, action three and reference $3+\epsilon$, raising the deterministic action in the first record by $\epsilon$ to cancel the change overall. Shift all labels and predictions by a constant if needed.

In the null all signs have mean zero. Every distinguished point $\theta_k=u_k$ violates strict improvement by equality at requirement $k$. Under alternative $k$ only channel $k$ has mean $-\eta$. Then $\theta_k$ passes with margin $\eta$ at that channel and with margin at least $g_K=1-\cos(2\pi/K)$ at every other one. Choose $n$ large enough that $g_K$ greatly exceeds $\sqrt{\log(K/\beta)/n}$ to separate the other requirements. This is an asymptotic regime with $n$ larger than order $K^4\log K$ for the unit-circle construction. It does not describe typical earthquake sample sizes.

A valid reusable set contains **any** of the distinguished points with probability at most $\alpha$ under the null. If it includes $\theta_k$ with probability at least $1-\beta$ under each corresponding alternative for $\alpha+\beta<1$, this event has probability at least $1-\beta$ under their uniform mixture. Its chi-squared divergence from the null is
$$
\frac{(1+\eta^2)^n-1}{K}.
$$
The same second-moment argument now gives the necessary condition
$$
n\log(1+\eta^2)\ \ge\ \log(1+4K(1-\alpha-\beta)^2).
$$

Here and throughout the lower bounds we require $1-\beta>\alpha$. One near-binding comparison per distinguished point can therefore cost order $\sqrt{\log K/n}$ even if the other comparisons at that point are easy. In the scalar result one near-binding comparison can use order $1/\sqrt n$ at fixed $\alpha,\beta$ and bounded per-group diameters if the others have enough slack. To use the original weak overall criterion in this example, increase the deterministic action by $\eta/2$ in the null and all alternatives. Each distinguished point then incurs positive harm in the null and a margin of $\eta/2$ in its own alternative. Require $g_K>\eta/2$. The likelihood calculation is unchanged. No lower bound for *finding any safe action* follows from this geometry since the center is easy in every world.

The obstruction uses genuinely different shapes across channels. Additional references sharing the same population loss curve up to additive constants cannot by themselves realize the polygon. Only the reference with the smallest true loss matters for that endpoint. There is no claim that every two-parameter family is difficult.

## 5. Which population shifts are covered?

* If every named environment passes with the same change and positive high mass, so does every mixture of those environments. Multiply signed numerators by nonnegative mixture weights and sum. Conditional MAEs are weighted by their corresponding high masses.
* For an iid group law $P$ and a prespecified $\Gamma\ge1$ consider $dQ/dP=w/E_Pw$ for every measurable group weight $1\le w\le\Gamma$. The worst unnormalized numerator of a paired difference $X$ is $E_P[\Gamma X_+-X_-]$ with $X_-=\max(-X,0)$. The maximizer puts $\Gamma$ on harmful groups and one elsewhere. Since the denominators are positive this tests the sign simultaneously. The transformation is convex nondecreasing, so the ray tests still apply after recalculating ranges, one-sided derivatives and test scales. Weighting at group level and allowing weights to depend on group labels is a specific sensitivity model. This calculation builds on the earlier [reweighting audit](inference.md).
* With bounded losses a predeclared additive perturbation allowance on the numerator can be tested by adding the allowance to each curve. If that allowance is estimated, its uncertainty needs separate protection.
* None of these conclusions identifies risk under arbitrary new mechanisms or new support. A label distribution can change while leaving new input frequencies identical. Even a perfect calibration protocol on the old distribution then cannot prevent a reversal. A chronological holdout is a valuable stress test. It does not make its groups iid. A random split of a fixed catalogue targets that catalogue, not unknown future earthquakes.

## 6. Practical cautions

The theorem is about a single shared path index. Disjoint choices per cell require a different analysis, such as error allocation over independently selectable paths, or selection on independent data followed by a fixed joint test. A cell-dependent but predetermined monotone reparameterization preserves interval sublevels. Apply component confidence sets on their own axes and pull them back to the common axis. The direct derivative proof in the new coordinate would require convexity there.

Uniform calibration of a **sign** does not give simultaneous confidence limits for effect sizes and does not certify a data-chosen threshold for the benefit, a data-chosen shift radius, multiple independently selected paths or a post-hoc subset of successful requirements. Each changes the claim. A policy that abstains everywhere satisfies coverage. Report inclusion, useful gain, retained opportunities, fallback and false approvals together.

What would weaken the idea most is a prior result giving this very inversion and sharp local power separation, an invalid sampling argument, or a standard split or fixed-sequence control matching its practical utility on comparably difficult problems. Independent proof review and all three comparisons belong before a methods submission.
