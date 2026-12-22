# When a single distribution cannot work

[Main theorem](universal-rank.md) · [Counterexamples](../results/universal_checks/crossed.csv) · [Original question](protocol-216.md)

Here a representation means **additive lower bounds on each class gain**, tight in optimal value for every positive vector of class prices. The bounds can have any dependence on their own signal's action. The negative results therefore also apply to distributions giving the absolute-error bounds in the theorem. The results concern this definition. A program allowed to encode an arbitrary answer for each price could do more.

A common obstruction is simple. At a price with a unique robust optimum, simultaneous tightness of the priced optimum forces equality in every class at that point. Suppose two prices give actions $(s,t)$ and $(u,v)$, with all other actions held fixed. An additive function must have the same sum at these two actions as at $(s,v)$ and $(u,t)$. Thus if in any class the sum at the two off-diagonal actions is strictly smaller, no such representation exists.

## Several classes

Let the positive mass vectors be defined on the same ordered list of classes. Consider **all** positive prices and require the representation for **every choice of reference, rank maps and bands** with this mass matrix.

**Criterion.** It is necessary and sufficient that one permutation of signals orders the class probabilities by monotone likelihood ratio. In high-first order this means $p_{ic}/p_{jc}$ is nondecreasing in c whenever i is earlier than j. Positive sampling weights do not affect the criterion. With the reverse signal order the matrix has nonnegative two-by-two minors, often called total positivity of order two. See [Dümbgen and Mösching](https://arxiv.org/abs/2209.07868) for background on that relation.

Sufficiency follows from the conditional quantile coordinates in [Step 4](universal-rank.md#step-4-why-one-order-works-for-all-prices). For a fixed class c, a higher row has every ratio for $d>c$ relative to c at least as large, and every corresponding ratio for $d<c$ at most as large. Thus the coordinates remain ordered for all prices. At ties of identical normalized class vectors use the common group construction.

For necessity, likelihood-ratio comparisons are transitive by multiplication of positive ratios. Failure of a total ordering implies an incomparable pair i,j. The sequence $p_{ic}/p_{jc}$ is neither increasing nor decreasing in the weak sense. Pick a peak or valley, allowing a flat portion, at a class c with both an earlier and a later strict difference in the same direction. Set $\lambda_c=1$ and make every other price positive and small. The tilt

$$
u_h=\frac{\sum_{d>c}\lambda_d p_{hd}-\sum_{d<c}\lambda_d p_{hd}}{p_{hc}}
$$

has magnitude less than one for every row. By giving precedence first to the selected earlier class, then to the later one, the sign of $u_i-u_j$ reverses.

Rescale the chosen interval to $[0,1]$, put all references at .5, and allow the adverse rank in c to select label 0 or 1 jointly at i and j. All other rows have label .5 in that window. This can use two interior allowed ranks and zero mass at additional extreme ranks. In other classes any fixed labels inside the respective intervals suffice. Class c dominates the total weight of the other classes at every row, so projecting into this interval strictly improves any exterior action. Write $D_h=b_{hc}(x_h-.5)$. Inside the interval the c gain is

$$
-|D_i+D_j|-\sum_{h\ne i,j}|D_h|
$$

and the other priced gains together are $\sum_h u_hD_h$. Every optimum keeps the other rows at .5 and balances $D_i=-D_j$. An imbalance can always be reduced by shrinking a move of its sign, at a tilt cost strictly less than the gain. For distinct tilts the unique solution transfers the maximum $.5\min(b_{ic},b_{jc})$ toward the higher tilt. Reversing the order gives the opposite transfer. Both have class-c gain zero, whereas each crossed action has negative gain. The additive obstruction proves necessity.

The criterion is universal over physical maps. Individual problems may admit a representation under weaker conditions. A known label law, for example, is already a representation regardless of the ordering.

## Two classes with private uncertainty

Suppose that a common fraction e of the conditional probability in **each class at every signal** may instead take an arbitrary private value in its physical interval. The adversary can act independently on this fraction. Its worst gain is $|A_i-a_i|-|x_i-a_i|$ for the projected reference $a_i$. To verify this, evaluate at $a_i$ and use the triangle inequality to bound the gain at any other possible label. The shared part of the class is the original uncertain rank game.

**Criterion for a uniform fraction.** The representation works for every two-class problem at $e=0$ and at $1/2\le e\le1$. For every $0<e<1/2$ there is a two-class counterexample, even restricting high prices to $k\ge1$.

At zero use the main theorem. At or beyond one half, replace the low-class label map by $\max(a_i,Q_i)$ and the high-class map by $\min(a_i,Q_i)$ using the respective projected references. This can only reduce the gain. In the low class it leaves the gain unchanged for $x_i\ge a_i$ and assigns the smallest possible projected gain for $x_i<a_i$. Reverse these sides for the high class. Use the main construction on the transformed common component and place the private mass at the projected reference. The low-class surrogate labels lie above or at their private atom, the high-class labels below or at theirs.

Here is an explicit optimality argument. For the original priced problem, raising any low-side action up to the low projection or lowering a high-side action to the high projection cannot hurt. Per unit distance the common part can lose at most $1-e$ of the associated mass, the private part gains e, and the opposite class gains throughout that change. Thus we can restrict actions to the interval between the two projected references at each row. On that interval the transformation changes no original gains.

The surrogate medians also lie in this interval for positive masses. At e equal to one half with a missing opposite mass, choose a median in the interval. At $e=1$ only the two projected atoms remain. Otherwise the common conditional coordinate in the low class becomes $(t_{i0}-e)/(1-e)$ and in the high class $t_{i1}/(1-e)$. These are still ordered. Use the upper and lower prefix bounds of the main proof on the transformed common part. The private terms contribute linear slopes $-e b_{i0}$ in the low class and $+e b_{i1}$ in the high class on the restricted interval. After including these terms the total priced coefficient is zero whenever the median falls in the interior of a nondegenerate side. At a projected endpoint the coefficient points outward or is zero, which gives the same upper bound for every permitted action. Equivalently, split the probability coordinate at the private mass, apply the prefix argument in the common windows and choose supporting slopes in the private absolute-value terms by the median condition. This proves simultaneous optimality. With a missing opposite class an optimal projected median suffices for equality of supported values.

For the impossibility result take two rows, unit low-class masses, high masses $\rho_1>\rho_2>0$ and references .5. The low-class common rank can select either 0 or 1 for both rows. If $k\rho_1<1$, projecting into $[0,1]$ improves every exterior action. Write $D_i=x_i-.5$. The priced gain inside is

$$
-(1-e)|D_1+D_2|-e(|D_1|+|D_2|)+k(\rho_1D_1+\rho_2D_2).
$$

Any net imbalance can be reduced strictly profitably, so $D_1=-D_2$. Choose $\rho_2/\rho_1<1-2e$ and choose $\rho_1$ sufficiently small that at $k=1$ the unique solution is the reference. There exists a larger k with $k(\rho_1-\rho_2)>2e$ and $k\rho_1<1$. Its unique solution is $(1,0)$. The two low gains sum to $-e$. At the crossed actions $(.5,0)$ and $(1,.5)$ the sum is $-1$. This proves the obstruction. The second action also drops at that row when the high weight rises. A path of unique ordinary weighted medians based on a single distribution cannot behave this way.

## Which part of the proof actually uses ordered states?

For one window the set identity in [Step 2](universal-rank.md#step-2-allocate-a-change-in-the-minimum) holds for any compact set of possible label vectors. Submodularity of h is equivalent to the greedy lower bound holding for **every order**. To see necessity, take any set S and two distinct elements i and j outside it. Start the order with S, then i, then j. Apply the greedy inequality to $S\cup\{j\}$ to recover diminishing returns for these two elements. These local inequalities imply submodularity.

For example, with unit masses, references .5, and states $(1,0),(0,1)$, the two singleton values are zero but the empty and full values both equal .5. A greedy bound fails. Ordered state vectors suffice to rule this out. For a fixed problem a given order may still work without submodularity.

These results do not identify a unique least favourable distribution. The constructed surrogate can lie outside the original ambiguity set. The comparisons to robust tests and to multi-loss prediction are described in the [numerical and related-work note](universal-checks.md).
