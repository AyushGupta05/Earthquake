# The largest upward correction that protects each part of a scale

[Protocol](protocol-94.md) · [Implementation](../experiments/scale_rule.py) · [Tests](../tests/test_scale_rule.py)

Consider an existing estimate r and a candidate u above it, at distance at most D. We want to improve high-label decisions. We do not want a reduction in errors around magnitude 2 to hide an increase around 4, or to depend on choosing a particular convention for converting units in each range.

The proposed answer is a single, continuous prediction. It is the **largest permissible prediction on every possible input pair simultaneously** within a specified family, even on pairs outside the calibration sample. The constraints protect the supplied calibration law. Transferring a risk guarantee to new observations requires assumptions and is a separate problem.

## 1. Which thresholds can a prediction cross?

Write \(d=u-r\in[0,D]\), where \(D>0\). At each real threshold z choose a fraction \(c(z)\in[0,1]\). The prediction F is to satisfy
\[
                 F(r,u)\ge z\quad\Longleftrightarrow\quad
                 r+d\,c(z)\ge z .                                  \tag{1}
\]
Use closed upper decisions at a tie. Let \(1\le K<\infty\) and \(s=(1-1/K)/D\).

**Proposition.** On the full strip of real pairs with \(0\le u-r\le D\), a profile represents a K-Lipschitz prediction in the maximum norm precisely when it is left continuous and
\[
                   c(z')-c(z)\le s(z'-z),\qquad z'>z .                \tag{2}
\]
The forecast is then internal and nondecreasing in both inputs on this strip.

**Proof.** For fixed d let \(h_d(z)=z-dc(z)\). Under the conditions, \(h_d\) has increments at least \((z'-z)/K\). It is left continuous and differs from z by at most D. Thus its sublevel set at r is a closed left half-line ending in [r,u]. This defines F. The right side of (1) is monotone in both endpoints. If two input pairs differ by at most e, their convex combinations at the same z differ by at most e. A threshold strictly higher than the first output cannot be attained by the second pair at K e above this threshold, by the increment bound. Take a limit and reverse roles.

Conversely at d = D, (1) requires \(h_D\) to be nondecreasing, as the sublevel conditions are nested for every r. A jump from the left would give r satisfying (1) just below z but failing at z, which is impossible. For fixed z, continuity under simultaneous translation of both endpoints gives \(F(h_D(z),h_D(z)+D)=z\). Apply the Lipschitz condition at two such points. This gives the required increment bound and (2). The necessity uses the full strip. It need not hold in this form if only a few pairs are ever allowed. ∎

A second description uses \(\psi(x)=-\int_0^x c(t)\,dt\). By (2), \(\psi(x)+sx^2/2\) is convex. Minimize \((x-r)^2/2+d\psi(x)\). Its curvature lower bound is \(1-ds>0\), and its left derivative is \(x-r-dc(x)\). This gives exactly (1). Weak convexity and the proximal interpretation are standard. The constructions below use how the single prediction crosses **different** intervals.

## 2. What does protecting each interval buy?

Fix knots \(A=t_0<\cdots<t_J=B\). Forecasts and labels lie in [A,B]. If labels extend farther, one can equivalently clip them to this range for unweighted **differences** in absolute loss while retaining the original group indicator. Define \(P_j(x)=\min(t_j,\max(t_{j-1},x))\). Let the nonnegative weights w include any known design correction. For forecast \(f_i\in[r_i,u_i]\) write
\[
 m_{ij}=P_j(f_i)-P_j(r_i),\qquad
 z_{ij}=(P_j(y_i)-P_j(r_i))_+ .
\]
An adversary can replace the label at each input by an arbitrary label with probability at most \(\epsilon\in[0,1/2)\). Probabilities here describe conditional mixtures, including fractional mass in an empirical distribution. They do **not** give permission to select an arbitrary \(\epsilon\) fraction of the rows and corrupt them with certainty.

**Theorem.** The following requirements are equivalent.

1. Against every such contamination, the aggregate loss of f does not exceed that of r under **every** loss \(p(y)|g(f)-g(y)|\). Here g is any continuous nondecreasing scale affine on each knot interval. The nonnegative label price p is any constant plus a nonnegative combination of indicators \(1\{y\ge t_k\}\), with a nonnegative constant.
2. The J checks
\[
 C_j(f)=\sum_i w_i\{m_{ij}-2(1-\epsilon)\min(m_{ij},z_{ij})\}\le0      \tag{3}
\]
all hold.

**Proof.** For a single clipped interval the loss change is \(m-2\min(m,z)\). Its worst possible value at a replacement label is m, attained by A, so its worst expected change is precisely the bracket in (3). Necessity uses the clipping functions \(P_j\) as scales, with unit price. For sufficiency, fix any allowed perturbed law. At an upper-label cutoff \(t_k\le t_{j-1}\), discarding labels below the cutoff removes only nonnegative changes on interval j. At \(t_k\ge t_j\), the retained observations each have change \(-m\). These exhaust the knot cutoffs. Sum over the price indicators and the interval slopes of g, using the decomposition of an absolute difference under an increasing change of scale into nonnegative multiples of clipped absolute differences. ∎

Thus this family covers ordinary MAE and every high-label MAE at a knot with positive tail mass. The inequalities can tie. If u never passes the target T from below and equals r above T, all actual labels \(y\ge T\) are individually protected. Strict high-label improvement under the original scale then requires movement on at least one positive-weight high observation.

The alignment with knots is substantive. With just [0,1], one observation \((r,f,y)=(0,.4,.4)\) and a second \((.6,1,.6)\) have equal aggregate MAE for the two forecasts. Restricting to \(y\ge.5\) makes the update strictly worse. Protecting a coarse interval does not protect every decision **within** that interval.

## 3. Construction and maximality of the fitted prediction

On \(I_j=(l,h]=(t_{j-1},t_j]\), use
\[
       c(z)=[b_j+s(z-l)]_0^1,\qquad -s(h-l)\le b_j\le1 .               \tag{4}
\]
Square brackets denote clipping. Require the start of the following ramp to be no higher than the end of its predecessor. Extend the profile by one below and including A and by zero strictly above B. This satisfies (2). For \(s=0\) it is a nonincreasing staircase. A positive s permits recovery after a difficult region of the scale while preserving a quantitative sensitivity bound.

Write \(R=\max(l,r)\), \(H=\min(h,u)\). If \(H\le R\), this interval cannot move. Otherwise d is positive and
\[
 k=\frac{d}{1-sd},\qquad
 b_0=\frac{R-r}{d}-s(R-l),\qquad
 m(b)=\min(H-R,\max(0,k(b-b_0))).                                    \tag{5}
\]
Indeed for \(r<z\le u\) inequality (1) is equivalent to \(b\ge(z-r)/d-s(z-l)\). The right side has slope \(1/k\). This proves (5) including equality cases and explains why **no parameter from another interval** appears in (3).

**Algorithm.** Move from low to high. At the first interval set the upper limit to 1. At each subsequent interval use the terminal fraction of the last chosen ramp. Take the largest b up to this limit satisfying (3). The smallest allowed value makes zero change. The feasible set is closed, may be disconnected and always has a largest element. Retain one coefficient per interval.

**Theorem.** These choices give the greatest feasible profile, hence the greatest prediction for every input with the stated cap. The proof is induction. Any smaller preceding coefficient only tightens the upper limit on the next one, whose own cost function has not changed. Thus no other feasible vector can exceed the greedy one in any coordinate. Monotonicity in (1) finishes the proof. The same argument allows any finite collection of closed, interval-local checks sharing the zero action. Under the cap at T this maximizes the gain on high labels against any weighting and any nondecreasing scale, within the calibration-feasible family. It even orders these high-label gains on new pairs, without claiming their all-record MAE will be protected.

**Sweep.** For \(a=H-R,\ z=\min(a,(y-R)_+)\), define \(b_1=b_0+z/k,\ b_2=b_0+a/k\). The unweighted row contribution is
\[
 k\{-(1-2\epsilon)(b-b_0)_+ +2(1-\epsilon)(b-b_1)_+ -(b-b_2)_+\}.
\]
Sort all slope changes, merge coincidences, integrate once and find the last feasible point, interpolating at a crossing if necessary. In a cell with n moving rows this takes \(O(n\log(n+1))\) time and linear storage. Indexing each row only in the cells it touches allows a sparse implementation. At inference one can binary search the right endpoints of the cells by (1), then solve (5) in one cell. No label or target frequency is needed at prediction time.

The set of feasible offsets can have a hole. With \(s=\epsilon=0\), in the interval [1,2] use three equal-weight rows. One has \((r,u,y)=(1,1.2,1)\), and two have \((0,2,2)\). On \(0<b\le .5\) the total cost is positive. At 1 it is negative. A search that assumes every smaller positive move is feasible can stop too early.
## 4. Can a wider family retain a greatest feasible correction?

There is a structural limitation. Consider two left-continuous profiles c and e satisfying (2). A common feasible upper bound means a prediction no smaller than either on **all inputs** and satisfying (3) on the calibration rows. The upper bound need not belong to either parametric family.

**Pair criterion.** For every weighted finite calibration law on the strip, whenever these two proposals are feasible, their maximum is feasible if and only if, on **each** knot interval, at least one of these three conditions holds.

* \(c\le e\) throughout.
* \(e\le c\) throughout.
* \(c(z)e(z)=0\) throughout.

If the condition fails, equal weights and at most three rows in one interval suffice to make both choices feasible but **every** common upper bound infeasible. This holds at any fixed \(0\le\epsilon<1/2\).

**Proof.** Maximum of the two profiles represents the pointwise maximum by (1) and still satisfies (2). In either ordered case the cost on that interval is the cost of the larger choice. In the disjoint case at most one can move on any particular row in the interval. Otherwise both could cross a common threshold strictly above the old forecast in the interval, requiring both fractions to be positive. The costs of the maximum therefore add. This proves sufficiency.

If the condition fails on a cell, choose two inputs with strictly opposite output orderings and, if necessary, a third with both outputs strictly above the baseline. All endpoints can be placed inside that cell. For example at an interior z with \(c(z)>e(z)\), take d small and \(r=z-dc(z)\). The c forecast reaches z and the e forecast falls short. When both fractions are positive use their minimum in this construction. Strict comparisons at the right endpoint can be moved to the interior by left continuity.

On a row write \(m\le M\) for the smaller and larger movement and set \(a=2(1-\epsilon)>1\). With \(y=r+M/a\) the larger movement breaks even under (3), the smaller costs \(m-a\min(m,M/a)\), and every movement above M has positive cost. A strictly intermediate movement therefore makes a strict gain.

If either strict comparison has a strictly positive smaller movement, let that be the first row. The rule smaller there has slack. On the second row reduce y by a sufficiently small positive amount. The rule larger there spends part of its slack. The other rule remains feasible since its smaller movement on that row either has slack or is zero. The maximum now incurs positive total cost. On both rows any larger movement can only increase that cost.

Otherwise each strict comparison has a zero smaller movement. Take a third row with both positive. If its two movements differ, use the break-even label there. Spend a little slack of the smaller rule on the comparison row where it is larger. If its two movements agree, raise its break-even label slightly to give both a gain h. Choose h small enough that the label stays below their common forecast. Lower the labels on the comparison rows so each larger movement costs \(3h/4\). Both proposals individually gain \(h/4\), but the maximum costs \(h/2\). Every dominating proposal pays at least as much on this interval. This completes necessity. ∎

**Maximality.** Fix K, D and the knots. No family satisfying the universal common-upper-bound property can strictly enlarge the family of all (4) profiles satisfying the boundary rule, within (2) on \((A,B]\).

To prove this, take any new c which is not a ramp on some cell \((l,h]\). Set \(R(z)=c(z)-s(z-l)\), a nonincreasing function. A ramp represents c there exactly when there is b with
\[
 \sup_{c(z)>0} R(z) \le b \le \inf_{c(z)<1} R(z).
\]
This follows from the two clipping inequalities, including the cases of constant zero and constant one. If there is no such b, choose \(z_1<z_2\) with \(c(z_1)>0,\ c(z_2)<1,\ R(z_1)>R(z_2)\). Choose b just below \(R(z_1)\) but above both \(R(z_2)\) and \(-s(z_1-l)\). Its ramp is positive and strictly smaller at \(z_1\), strictly larger at \(z_2\). It can be completed by ones on earlier cells and zeros on later cells. The pair criterion rules out this extension. If c is a ramp on every cell, (2) already imposes the boundary rule. This is inclusion-maximality. It does not exclude different, incomparable families.

## 5. What can be inferred under independent calibration?

For a fixed design condition on all supplied forecasts, weights and block memberships. Suppose the **labels remain independent across blocks** under this conditioning. Within-block dependence may be arbitrary. For cell j let
\[
 L_{gj}=\sum_{i\in g} w_i\{P_j(u_i)-P_j(r_i)\},\qquad
 V_j=\left(\sum_g L_{gj}^2\right)^{1/2}.
\]
With conditional probability at least \(1-\delta\), simultaneously for every cell and every feasible or infeasible ramp offset,
\[
 E C_j(b)\le C_j(b)+
 \left(2+(1-\epsilon)\sqrt{2\log(J/\delta)}\right)V_j .                \tag{6}
\]
The expectation is the cost of that offset under another draw of the labels on **the same design**, with the conditional replacement bound in (3). The uniform statement permits choosing b after seeing the labels. A positive safety margin in this inequality is a charge one would have to cover. The practical fit (3) does not impose it.

**Proof.** Each block cost curve starts at zero. Its total variation in b is at most \(L_{gj}\), because every row's loss moves down then up, with absolute slope at most one per unit of prediction movement. By an independent copy and symmetrization, the expected supremum of the centered difference is at most twice the expected supremum of a signed sum of block cost curves, with independent fair signs.

Represent each curve as the expectation of one random signed jump of size \(L_{gj}\), choosing location and sign by its signed variation measure with remaining probability on the identically zero path. Move the expectation outside the supremum to bound it from above. Conditional on jump locations and intrinsic signs this leaves a maximum over prefixes of independent symmetric increments. Ordering tied jumps separately can only increase the maximum. Reflect increments after the first crossing of a positive level x. At least half the crossing paths end at or above x. Integrating this probability bound yields an expected maximum at most the expected absolute terminal sum, at most \(V_j\). The symmetrized bound is therefore \(2 V_j\).

Replacing one block changes the supremum by at most \(2(1-\epsilon)L_{gj}\), by (3). Bounded differences and a union bound over J finish the argument. ∎

One could require (6)'s right side to be nonpositive, also allowing the exact zero-movement setting at each cell. The greedy argument still works. With sparse extremes the bound can be vacuous. It does not cover distribution shift, selection across hypotheses, or use of the same labels to construct the input forecasts. The P69 policies in this study have already used the upstream calibration labels. We do not apply (6) as a certificate for these experiments.

## Relationship to earlier work

* [Ehm, Gneiting, Jordan and Krüger](https://arxiv.org/abs/1503.08195) give the representation of consistent quantile scores by elementary threshold scores. Their theory underlies Murphy diagrams. Protecting every affine part of a scale coarsens this order and yields a finite test. [De Carvalho and Rua](https://www.maths.ed.ac.uk/~mdecarv/papers/decarvalho2016d.pdf) explicitly propose optimizing the area or maximum of a Murphy diagram over a scalar forecast blend.
* [Jordan, Mühlemann and Ziegel](https://arxiv.org/abs/1904.04761) establish simultaneous optimality for isotonic regression under broad classes of consistent losses. They optimize a different feasible class. Here a specified incumbent must be protected separately in several intervals, and joint optimality is among one-sided moves within a cap. We do not minimize all consistent scores.
* [Quantile forecast combination under stochastic dominance](https://pmc.ncbi.nlm.nih.gov/articles/PMC6405180/) is related through dominance-based selection. [Robust baseline regret](https://arxiv.org/abs/1607.03842) is an important precedent for comparing with an incumbent under uncertainty. [Learn then Test](https://arxiv.org/abs/2110.01052) is relevant to formal risk control. [Bartlett and Mendelson](https://www.jmlr.org/papers/v3/bartlett02a.html) cover the complexity techniques in the final section.

The strongest priority candidates here are the exact pair criterion, the maximality result and the resulting continuous calibration rule with a simultaneous scale and label-price interpretation. The study has no independent proof review or claim of priority.
## Computational checks

[Exact enumeration](../experiments/scale_pairs.py) · [Results](../results/scale_pairs.csv) · [Direct rational checks](../tests/test_scale_pairs.py)

As a finite analogue of the pair criterion, set one cell and zero baselines on n inputs. Enumerate all pairs of distinct maps into the movements 0 through m. At each of four replacement fractions \(0,1/8,3/8,7/16\), enumerate every choice of up to three distinct inputs with unit weight. Write \(a/b=2(1-\epsilon)\) in lowest terms. The possible labels are \((32bj+e)/(32a)\) for \(1\le j\le m\) and \(e\in\{-2,0,3\}\). Testing is by integer arithmetic in units \(1/(32ab)\), with one bit per labelled design.

For each pair test whether both rules are feasible while their maximum fails. Also minimize the cost separately at each input over **all real-valued increases** of the maximum and ask if this lower bound is still positive. Search the labelled designs before comparing with the ordered/disjoint classification. The check concerns general finite tables of movements. Some tables need not arise from any Lipschitz profile. The theorem explains the reduction from crossing profiles to these small instances.

Each replacement fraction gave the following counts over the five grids \((n,m)=(2,9),(3,6),(4,4),(5,3),(6,2)\). Of 1,047,735 pairs, 219,437 were ordered and a further 17,957 disjoint. Neither test rejected any of these. Every remaining pair, 810,341, had a design where even the lower bound was positive. In the supplied menu 741,512 conflicts first occurred on two inputs and 68,829 first occurred on three. These counts are repeated across fractions and must not be treated as independent observations.

For floating-point calibration the [unit tests](../tests/test_scale_rule.py) reconstruct every candidate kink independently, use direct losses and interpolation, test arbitrary unequal cell widths, compare against threshold bisection and verify the maximum on small discrete grids. The sweep accepts a nearly zero vertex within \(10^{-12}\) of total available weighted movement. It fails if the rechecked worst excess exceeds \(2\cdot10^{-11}\) times this movement. These numerical tolerances are distinct from the exact check on the signs of held-out MAE differences.
