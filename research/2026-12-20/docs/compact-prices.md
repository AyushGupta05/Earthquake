# When the rule class does not contain all constants

The initial [partition result](posterior.md) assumes that every constant forecast is feasible. An interval method may restrict each prediction to a different range. This note removes that assumption entirely. There is one exceptional case on a three-point grid. This extension was developed after the first price experiments. The earthquake model does not use these theorems to predict labels.

## Characterization

Fix any compact subset D of the line with endpoints \(A<B\). Use a nonempty compact set of rules \(C\subset D^n\), any upper price bound \(L>1\), and the [same representation requirement](posterior.md#exact-characterization). At every input an arbitrary distribution Q is chosen for a given joint data law. For every cutoff \(A<s\le B\) and every price \(1\le\lambda\le L\), some in-class risk minimizer must be given by coordinatewise medians after multiplying Q above or at s by \(\lambda\). Allow different selections at ties. Require this for every finitely supported joint law of inputs and labels in D.

**Claim for real intervals.** For \(D=[A,B]\), a class admits this universal representation precisely when each input either gives a fixed value independent of the data, or belongs to a block in a partition of the remaining inputs. All coordinates in a block agree, and each block can choose any value in D independently. In particular, even a single proper subinterval with positive width fails if observations can take values throughout the common range D.

**General claim.** This same statement holds for every D with at least three elements except when D contains exactly three equally spaced points. For the exception, in addition to the fixed coordinates and the full blocks, there may be a separate set of binary coordinates choosing only A or B. On these coordinates any sublattice of the binary cube is allowed, independently of the other coordinates. A sublattice is closed under coordinatewise minimum and maximum. When \(D=\{A,B\}\) the answer is simply any nonempty sublattice. A singleton D would be trivial.

The Qs need not have the true label distribution or be supported on D. They may be clipped to [A,B] without affecting attainability of a representation. This strong assumption in favor of the distributional procedure matters to the necessity argument.

## Necessity

**Lattice closure.** Step 1 of the [original proof](posterior.md#step-1-the-class-must-be-closed-under-minima-and-maxima) already establishes closure of C under minimum and maximum. It uses no constant in C. Hence all coordinate minima can be realized simultaneously and all maxima simultaneously.

**Two facts about one coordinate.** Any reported median v at price \(\lambda\) requires
\[
 Q(Y\ge v)\ge 1/(1+\lambda).
\]
Indeed the upper set's mass can be multiplied by at most \(\lambda\), and everything else by at least one. If a reported median is strictly below its cutoff s, the entire upper set at s is strictly to its right. Therefore \(Q(Y\ge s)\le 1/(1+\lambda)\). In particular, a report at price L below s forbids any report at or above s at any strictly smaller price, regardless of the latter's cutoff.

We will also use a switch argument. Suppose at every cutoff \(s\in(u,v]\) the optimal coordinate in a neighborhood of a price \(\mu\in(1,L)\) is uniquely u just below \(\mu\) and v just above it. Then
\[
 Q(Y\ge s)=1/(1+\mu)\quad\text{for every }s\in(u,v].
\]
Apply the two bounds to the two sides and take limits. In particular Q has no mass in the open gap \((u,v)\).

**Every varying coordinate reaches A and B.** Put all mass on one such input with labels A and B in ratio \(\mu:1\). Let u and v be the smallest and largest attainable predictions. At every cutoff the unique coordinate switches from u to v at \(\mu\). By the switch argument the representing law puts mass \(p=1/(1+\mu)\) on \([v,B]\) and the rest on \([A,u]\).

At cutoff B an answer v for prices decreasing to \(\mu\) requires all the upper mass to be at B. The upper mass is at most \(\lambda p\) after pricing, while the lower mass is \(1-p=\mu p\). A fixed positive upper mass below B would prevent the inequality for prices near \(\mu\). At every cutoff at or below u, a positive mass of the lower part on or above that cutoff likewise prevents v just above \(\mu\), since some lower mass would also be priced. Letting those cutoffs decrease to A shows that the whole lower part is at A. The resulting endpoint distribution has unique medians A and B on the two sides of the switch. Hence \(u=A,v=B\).

**Interior gaps.** Let the attainable set of this coordinate have an open gap \((a,b)\), with \(a,b\) attainable and a label M of D strictly inside. If M is closer to a than to b, give labels M and b masses \(m,1\) with
\[
 1<\mu=m\,\frac{a+b-2M}{b-a}<L .
\]
At cutoff M, both labels are priced together so the best action remains a at L. At cutoff b and a price strictly between \(\mu\) and L, the best action is b. There is no better action outside the gap because the labels are in \([a,b]\). These answers contradict the two facts above. If M is closer to b, use masses \(m,1\) at a and M, with \(1<\mu=m(b-a)/(2M-a-b)<L\). At cutoff b neither label is priced and the best action at L is a. At cutoff M and a price between \(\mu\) and L it is b. This again contradicts the bounds. Every omitted label in a gap must be its midpoint.

**A missing midpoint precludes any third action.** Now let \(M=(a+b)/2\). Suppose another action \(c>b\) is attainable. Take masses \(\mu,\eta,1\) at a, M and c with \(1<\mu<L\) and \(\eta>0\) sufficiently small that \(\mu/(1-\eta)<L\). At every cutoff in \((a,b]\) the best coordinate changes from a to b at \(\mu\), because M gives identical cost at a and b. Thus Q has no mass inside the gap. The change from b to c occurs at \(\mu+\eta\) for cutoff b and at \(\mu/(1-\eta)\) for cutoff M. The first number is smaller. These comparisons follow from the slope between b and c. At all prices strictly between the two numbers Q must have both b and c as medians under the **same** reweighting, since Q has no mass between the two cutoffs. That is impossible on an open interval. At a nonatom strictly between b and c the weighted mass on either side would have to agree as linear functions of price, yet the lower side has a strictly positive unpriced term and the upper side has none.

If instead there is an action \(c<a\), use masses \(\mu,\eta,1\) at c, M and b, with \(1+\eta<\mu<L\). The a to b switch is again at \(\mu\). Now the c to a switch occurs at \(\mu/(1+\eta)\) when M is priced and \(\mu-\eta\) when it is unpriced. The first number is smaller. At a nonatom between c and a, ties throughout this open price interval are impossible because the upper side has a strictly positive priced term and the lower side has none. Thus the only varying projection that can omit any label is \(\{A,B\}\), and then D can have just one other label, the midpoint.

**Pair restrictions.** For any two varying inputs i,j, if \(x_i<x_j\) is possible then so is \((x_i,x_j)=(A,B)\). This is exactly [step 2 of the earlier proof](posterior.md#step-2-an-attainable-strict-separation-forces-the-extreme-separation). It uses only attainability of the all-low and all-high pairs, now supplied by lattice closure and the projection argument.

Suppose \(x_i\le x_j\) always with strict inequality possible. If the lower coordinate i can attain an interior value M, take a maximum with the extreme separation to obtain \((M,B)\). The [earlier three-query proof](posterior.md#step-3-a-strict-order-without-its-reverse-is-impossible) rules out precisely this situation. If i is binary and j can attain an interior value, we are in the three-point case. The attainable pairs include \((A,M)\) and \((B,B)\). Give input i label B with mass one, input j label M with mass R, where \(2<R<2L\). At cutoff M the best pair is uniquely \((A,M)\) at price L. At cutoff B and price between \(R/2\) and L, it is \((B,B)\). At input i the two median bounds contradict each other. Only binary-binary one-way orders remain.

**Reconstructing the product.** Identify coordinates that agree in every rule. For a varying representative i consider all varying j not forced to be at least i. For each such j there is an attainable assignment B on i, A on j. Meet these rules to get B exactly on the varying successors of i, including its own block, and A elsewhere on varying coordinates. Use the all-high member if the meet would be empty. Fixed coordinates keep their values. For a full block without other successors, meet this result with a rule taking any desired block value. Finally join the resulting full-block rules and the successor indicators for any permitted binary upper set, starting at the all-low member. This is exactly the stated product. Necessity follows.

## Sufficiency

Use point masses for fixed inputs and each block's pooled true label law for its full coordinates, choosing any point mass in a null block. Binary coordinates are independent of these in the definition of the feasible class. On the binary part, losses at a middle label are equal for either action under any price. Ignoring those constants, the objective is linear on binary indicators with coefficients proportional to \(P(I=i,Y=A)-\lambda P(I=i,Y=B)\), independent of the cutoff. Its least minimizers on the sublattice are nondecreasing in price. To see this, exchange any inversions between two minimizers with increasing prices by taking their minimum and maximum. The sum of their two costs cannot increase since the coefficients decrease, and optimality forces equality. Existence of the least minimizers follows from finite lattice closure and additivity.

Each binary coordinate of that least selection has at most one switch. A two-point distribution at A and B with mass ratio equal to its switch price implements it, allowing either answer there. Use a point mass if it never switches. This proves sufficiency.

## Scope

This is an exact universal claim for fixed feasible vectors with both input and label laws free to vary. A restriction to one catalogue, a single high threshold, a tolerance in the costs, or a second constrained optimizer applied after reweighting changes the question. The result says nothing about the accuracy of a specific fitted conditional distribution. It also makes no claim to rule out more general approaches to [constrained omniprediction](https://proceedings.mlr.press/v202/hu23b.html).
## Exhaustive small-class check

[P91](protocol-91.md) considered **every nonempty class of pairs** on four grids. It sought an offending law for each case the characterization rules out. At each query, compute every minimizer with integer arithmetic. Relax all ties by allowing a whole interval from the smallest optimal value of the chosen coordinate to its largest, independently of all other coordinates. The search then has to disprove even this relaxation.

At a grid threshold any candidate mass between two adjacent labels may be rounded down to the left label without changing its price. The lower and upper bounds of each allowed median interval are on the grid, so this rounding cannot make either median inequality harder. Clip outside the range first. Therefore it suffices to rule out probability vectors on the grid. Let the rows of H contain the appropriate prices times \(2\mathbf1_{\{Y<l\}}-1\) and \(2\mathbf1_{\{Y>u\}}-1\), multiplying by ten to keep every entry integral. A representing law q would have \(Hq\le0\). A linear program proposes nonnegative multipliers z, which are rescaled, rounded and checked using integer arithmetic. If every coordinate of \(z^\top H\) is strictly positive then \(z^\top Hq>0\) for any probability vector. That is the rejection certificate.

| Labels | Classes | Predicted feasible | Integer rejections | Unresolved negatives | Law menus tried |
|---|---:|---:|---:|---:|---:|
| 0, 1 | 15 | 12 | 3 | 0 | 16 |
| 0, 1, 2 | 511 | 29 | 482 | 0 | 42 |
| 0, 1, 3 | 511 | 17 | 494 | 0 | 44 |
| 0, 1, 2, 3 | 65,535 | 26 | 65,509 | 0 | 80 |

The two three-point grids show the exceptional midpoint effect. All 66,488 predicted negative cases had a certificate. None of the 84 predicted positive cases was rejected. A finite search is corroboration of the proof. It cannot establish universal sufficiency or substitute for independent review.

Run `python -m experiments.class_enumeration` for the [full calculation](../experiments/class_enumeration.py). [Integer checks](../experiments/class_certificate.py) · [Tests including direct atom checks](../tests/test_class_certificate.py) · [Counts by step](../results/class_certificates.csv) · [Examples](../results/class_examples.csv).
