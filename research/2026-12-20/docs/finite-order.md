# Preserving every supported cost with finitely many comparisons

[Protocol 36](protocol-36.md) · [Source](../experiments/uncross.py) · [Compiled fitting](../experiments/uncross.cpp) · [Tests](../tests/test_uncross.py) · [Earlier sum and frontier results](price-projection.md)

## The practical question

An earthquake model might give 4.6 under the ordinary absolute error and 4.2 when the customer pays more for a mistake above M5. We would like forecasts to increase as that price increases. Sorting makes the display coherent, but could move an accurate forecast away from its target. Improving a weighted sum over users can sacrifice an individual. We want to preserve **each** user's expected error, for every price that user might pay. We give the construction for a specified probability law. The conditioning matters. A calibration sample can be used as the law and that is exactly what we test.

Take \(d\) arbitrary integrable predictors \(f_i(X)\). A customer \(i\) accepts any price in a closed interval \(I_i=[a_i,b_i]\), with \(b_i\le a_{i+1}\). Singletons and touches are allowed. Define
\[
 R_s(f)=(1-s)E|f-Y|+s E[\mathbf 1_{Y\ge T}|f-Y|]/\pi,\quad 0\le s\le1,
\]
with any **fixed** \(\pi>0\). Choosing the population prevalence makes the second term conditional MAE. On a new test set we also keep the calibration value of \(\pi\) to maintain the price.

**Theorem 1.** There is a deterministic map \(G:\mathbb R^d\to\mathbb R^d\) taking only the predictions at test time, such that for every input \(x\), \(G_1(x)\le\cdots\le G_d(x)\), and
\[
 R_s(G_i(f))\le R_s(f_i)\qquad\text{for every }i\text{ and every }s\in I_i.
\]
It suffices to fit **at most \(d(d-1)\) bits**. No continuity of the label, positive mass on a crossing, or globally optimal input is needed.

### The algorithm

Separate forecasts and labels into the portions \(\ell(x)=\min(x,T)\), \(u(x)=\max(x,T)\). For either portion process every pair \(i<j\), in **decreasing order of \(j-i\)**. At each pair choose a price \(v\) between \(b_i\) and \(a_j\) inclusive. We use their midpoint. Let \(a,b\) be the current predictions in positions \(i,j\) of this portion. On the set \(C=\{a>b\}\), replace *both* by
\[
                          c=b+\theta(a-b).
\]
Select the **same** \(\theta\) for all these rows to minimize the expected loss on C at price \(v\) for this portion of the truth. It suffices to choose the better of 0 and 1. Equivalently, choose which forecast to leave unchanged and copy it to the other side on each crossing. Continuous interpolation on \([0,1]\) can improve on both. Empty sets need an arbitrary fixed rule for novel inputs. Leave noncrossing rows unchanged. The algorithm uses the original labels for the price weight throughout. Rejoin the portions by addition minus T once, after all comparisons.

There is no training-time need to condition on C or divide by the mass of C. A zero-mass set contributes zero to both costs. The gates must still be applied at inference. Omitting them would lose the ordering guarantee outside the training data.

### Proof

1. For the lower portion, lowering \(a\) to \(c\) has high-label error change \(D_H\ge0\), since all such portion labels are \(T\). Its price-weighted change \(D_s\) is affine and \(D_v\le0\) by the choice of \(c\). Therefore \(D_s\le0\) for \(s\le v\). Increasing \(b\) to \(c\) has \(D_H\le0\), so \(D_s\le0\) for \(s\ge v\). Here \(v<1\) is sufficient, since \(D_1=D_H/\pi\). For \(v=1\) resolve ties as explained below.
2. For the upper portion, lowering \(a\) can only help low labels, so its unnormalized low-label change \(D_L\) is nonpositive. If the unnormalized high-label change \(D_H\le0\), the result is immediate. If \(D_H>0\), the affine argument in step 1 gives the same conclusion. In the reverse direction \(D_L\ge0\) for raising \(b\). When \(v<1\), the inequality \(D_v=(1-v)D_L+[(1-v)+v/\pi]D_H\le0\) implies \(D_H\le0\), so raising b is also safe at higher prices.
3. At \(v=1\), the right user's interval is the singleton \(\{1\}\). For the lower portion choose \(c=a\) among minima, so the left user has no cost change. For the upper portion lowering \(a\) benefits the lows and cannot harm the highs in expectation. Either choice achieving the minimum works there. More generally choose the minimum-cost option at the shared price, breaking ties in favor of the best ordinary error when the left interval extends below 1. When the upper endpoint is unique or \(b_i<1\), one can also choose an intervening \(v<1\) if available. Positive-length supported intervals ensure all comparison prices are strictly below 1.
4. Each comparison enforces its order on every input, including unseen ones. The only threats to a previously processed pair are a predecessor k of i, or a successor k of j. In the first case k has already been compared with j since \(j-k>i-k\). Thus k is below both old values, and remains below the new one. The second case follows by the same reasoning. This proves order by induction. For an arbitrary finite partial order, choose a linear extension and visit only comparable pairs, again by decreasing gap. Transitivity gives the same argument whenever the assigned intervals are ordered along comparable pairs.
5. For any two numbers \(x,y\), \(|x-y|=|\ell(x)-\ell(y)|+|u(x)-u(y)|\). For two separately modified portions the triangle inequality gives \(|\ell'+u'-T-y|\le|\ell'-\ell(y)|+|u'-u(y)|\). The result follows by summing the changes for each individual price. The sum of two ordered vectors is ordered.

The proof also establishes simultaneous protection when **both** the old and the new risks are computed on an empirical distribution, even if there are ties or reweighting. A different law generally gives different bits.

### Why the order of operations matters

On the row \((3,2,1)\), copying the smaller value along adjacent pairs from left to right leaves \((2,1,1)\). Comparing the outside pair first prevents that. In contrast, the complete construction has an a priori finite size and always uses the same sequence at inference. The unobserved gates can affect the output.

### An edge case at a pure high price

Consider two rows of equal mass with \(T=5\), first prediction \((4,5)\), second \((2,5)\), truth \((4,5)\), and intervals \([0,1]\) and \(\{1\}\). At price 1 the crossing is invisible. Choosing the lower value there hurts the ordinary error of the first user. The upper endpoint tie rule in step 3 is necessary for such inputs. This degeneracy is absent on the strictly supported intervals of a finite lower envelope.

## Consequence for the whole frontier

For a finite bank of d predictors, retain those with positive-length intervals on the lower envelope of the lines \(s\mapsto R_s\), breaking identical ties once. Apply Theorem 1 with their actual intervals. For **every** price the resulting interval-specific forecast does at least as well as the best input to this procedure. By convex separation the convex hull of the repaired risk vectors plus the nonnegative orthant contains that of the original risk vectors plus the same orthant. The latter statement concerns a randomized mixture. A deterministic average of predictions with those same weights can only improve each MAE by Jensen. Thus any previously achievable randomized all-error budget can still be met with at most the previous high-label error.

The minimum risk of a deterministic convex combination of predictions can be better than the best randomized mixture of the same predictions. To compete with that stronger class we first insert optimized convex combinations and record the [certified convex approximation error](frontier-certificate.md). The finite ordering step does not add positive design excess. This is a direct construction for the two-cost case of the previous convex-separation result. It does not require its iterative game, a mixture of full order projections or a fixed point argument.
## A characterization for several thresholds, asymmetry and partial orders

**Theorem 2.** Consider any finite partial order. Each position i can have a family of users. A user \(p\in U_i\) charges
\[
 L_p(x,y)=A_p(y)\phi_{+,y}((x-y)_+)+B_p(y)\phi_{-,y}((y-x)_+),
\]
with positive finite prices and finite convex nondecreasing shapes vanishing at zero, the shapes shared by all users. For **every** finitely supported population, input forecasts and such shapes there exists an ordered repair simultaneously protecting each user's own expected loss if and only if
\[
    A_q(u)B_p(v)\ \le\ A_p(u)B_q(v)
    \quad (i\prec j,\ p\in U_i,\ q\in U_j,\ u<v).
\]
The repair may depend on the law, forecasts and shapes. It has at most \(m-1\) bits per comparable pair for m distinct actual labels. This differs in quantifiers from the [pointwise sum characterization](price-projection.md). 

**Proof.** Clip to the extreme labels \(y_1<\cdots<y_m\), which can only help. The single-label case returns that label. Split each forecast into its lengths inside the \(m-1\) consecutive label intervals. For example the length in \([l,h]\) is \(\operatorname{clip}(x,l,h)-l\). Fit separate binary gates on these lengths using the same decreasing-gap schedule. For a compared pair, define \(D_p\) as the expected change in user p's loss on replacing the larger crossed portion by the smaller there, evaluating both as predictions within \([l,h]\). If \(D_p\le0\) for all left users, copy down. Otherwise some left user has \(D_p>0\). For any right user q take a positive k between
\[
  \max_{y\le l} A_q(y)/A_p(y) \quad\text{and}\quad \min_{y\ge h} B_q(y)/B_p(y),
\]
where extrema are only over the label support. These inequalities hold by hypothesis. For low labels the change in overestimation cost has a nonpositive sign, for high labels the change in underestimation cost has a nonnegative sign. Thus \(D_q\ge kD_p>0\). Copying up has change \(-D_q\le0\) for every right user. Other positions are unchanged.

For any given label and user the full loss is convex in the forecast. Write the loss relative to the lowest forecast as the integral of a nondecreasing one-sided derivative. The original lengths fill from the left without gaps. After the corrections, adding the new lengths to \(y_1\) amounts to packing the indicated intervals to the left. Among measurable subsets of equal total length an initial interval has the smallest integral of a nondecreasing function. This proves that packing cannot raise any user's loss compared with the sum of the new interval increments plus the original constant. The previous paragraph controls the expectation of that sum. Order is preserved by summation.

Conversely if the condition fails, choose a two-label population supported on u and v with odds on v strictly between \(A_p(u)/B_p(v)\) and \(A_q(u)/B_q(v)\). Use linear shapes and constant inputs. Position i's unique optimum for p is v, position j's unique optimum for q is u. Put those two forecasts into the bank. Any noninferior repair would have to retain these strictly reversed optima. This is impossible even with randomized policies.

**Resolution can be smaller than label count.** The proof uses only a separation of ratios, not a bound on the number of within-interval labels. For each action interval \([l,h]\) it suffices to have \(\sup_{y<h} A_q(y)/A_p(y)\le\inf_{y>l} B_q(y)/B_p(y)\) on the support for every compared pair. If a label lies inside the interval, decreasing a forecast can reduce the positive-side cost and increase the negative-side cost on the *same* record. Apply the two signs separately. This gives one gate per cost band for symmetric step schedules with ordered likelihood ratios. Integrable unbounded outer portions use the same argument by truncation or direct subtraction of the increments relative to a fixed point in each band. The two-band MAE example can use just two gates despite continuous magnitudes. A price assigning zero weight to low outcomes needs the earlier endpoint treatment.

## What transfers to new data

A fixed repair is ordered on every input. Simultaneous risk protection is distribution dependent. Even with two positive price schedules, two reversed scalar forecasts \(a>b\), and no side features, the population concentrated at a forces the first output to be a. The population concentrated at b forces the second output to be b. A single label-blind rule cannot meet both guarantees over all populations. 

Here is a simple *independent calibration* bound indicating what a transfer claim would cost. Suppose the bank, cutoff and prevalence scale are fixed before observing n independent calibration examples. There are at most \(2^K\) bit networks for K pair-and-portion gates under the fixed schedule. Suppose all pointwise loss differences at prices 0 and 1 lie in \([-L,L]\), for example \(L=D\max(1,1/\pi)\) for forecasts inside an interval of length D. With probability at least \(1-\delta\), for every fitted bit network, position and price,
\[
   D^{\rm population}_s\le D^{\rm calibration}_s+
       L\sqrt{2\{K\log 2+\log(2d/\delta)\}/n}.
\]
Use a one-sided Hoeffding inequality at the two extreme prices and a union bound. Affinity covers arbitrary intermediate endpoints. This also works for equally weighted independent clusters with bounded within-cluster averages. The radius can be much larger than the gain. In particular this does not apply verbatim to specialists adapted on the same labels as the gate fit or to correlated recordings. 

For interpolation, each individual comparison on one band is nonexpansive in the sup norm with fixed coefficients. This follows from its coordinatewise monotonicity and translation equivariance as a function of the two band inputs. Changing one gate parameter by \(\eta\) changes either output there by at most \(D\eta\). A grid of mesh at most \(\eta\) for K coefficients therefore adds at most \(2LK\eta\) to the bound for the grid, taking \(K\log(\lceil1/\eta\rceil+1)\) in place of \(K\log 2\). The range bound requires the threshold inside the enclosing forecast interval or one empty portion. A much better cluster analysis is needed for rare earthquakes. Our empirical test measures transfer directly and includes failures.

## Closest comparisons to discuss with reviewers

* [Fakoor et al., Flexible Model Aggregation for Quantile Regression](https://arxiv.org/abs/2103.00083) establish useful noncrossing operations for quantile aggregation. Their sum inequalities and rearrangement results are essential baselines. Here the population criterion protects each interval separately, and the example weights outcomes according to whether they exceed a fixed target.
* [Order-restricted component estimation](https://arxiv.org/abs/2207.00771) studies changes to estimators for ordered location and scale families. The ability to improve a component by pooling is an established idea. Our proposed distinction is the schedule and finite representation for arbitrary supplied regressions, user intervals and a specified law.
* [Single-crossing differences](https://economics.yale.edu/sites/default/files/klr-sced.pd_.pdf) connect preference restrictions to monotone optimizers. Our binary gate proof uses a single-crossing sign on a restricted set of disagreements. It needs no joint optimality of the supplied forecasts.
* [Online quantile omniprediction](https://arxiv.org/abs/2610.21342) is especially close in motivation. The proposed result here concerns offline, simultaneous **coordinate** dominance with arbitrary assigned intervals. It does not imply their online guarantees. Compare also [ROC concavity repair](https://ijcai.org/proceedings/2005/59) for the different task of changing classification operating points.

These distinctions are a working novelty assessment. A literature search cannot establish priority or acceptance.
