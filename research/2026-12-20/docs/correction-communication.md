# How much can an analyst learn from limited replies?

26 December 2026 · Technical appendix to the [source-sample analysis](correction-theory.md) · [Earlier claims](direction-measurements.md) · [Prior work and access restrictions](correction-priority.md)

The resource matters. A site that can inspect every pair and select what to send has more freedom than an outside analyst asking about one group at a time. Exact real-valued expectations are a third model. A small message can encode an expensive computation. It need not be cheap to estimate or safe to disclose.

## 1. Fixed population problem

Use the continuous family from [Section 3](correction-theory.md), with $K\ge2$, $0<p\le1/3$, $0\le a_i\le5/2$, $\sum_i a_i=K$, $0\le q_i\le1$ and $q_0=0$. The ordinary change in MAE **divided by** $p$ is $D$. The conditional saving on high outcomes in the original units is $G$. With $u=K^{-1}\sum_i q_i$,

$$
G=K^{-1}\sum_i a_iq_i,\qquad
D=\tfrac52u-2G+\tfrac1{12K}\sum_i q_i^2 .
$$

The **full class** includes all these vectors. The **promised class** consists of those for which some action attains $G=1$ and $D\le-1/16$. This is equivalent to at most $\lfloor3K/4\rfloor$ positive entries of $a$. To get unit saving one must switch fully on every positive entry. Any additional action on a zero entry costs more. The best cost at unit saving is therefore $(31/12)|\{i:a_i>0\}|/K-2$, which proves equivalence.

| Resource | Goal | Worst-case requirement or lower bound |
|---|---|---|
| Deterministic adaptive exact expectations, full class | Always safe, any gain if possible | Exactly $K-1$ scalar expectations |
| Same, last group promised to maximize $a_i$ | Same goal on that restricted full class | Exactly one. Verifying the promise on unrestricted inputs costs $K-1$. |
| Same, promised class with unit saving | Guarantee gain $0<g\le1$ | Up through $K-1-2\lceil K/4\rceil$ queries, the sharp ordinary price is still $g/2+g^2/12$ if the range is nonempty. |
| Fixed-length advice, promised class | Safe gain at least $g$ with failure at most $\delta$ | $\Theta(1+Kg+\log_2(1+\min\{K,\log(1/\delta)\}))$ bits |
| Requested single-group replies, promised class | Same | $\Theta(\min\{K,Kg+\log(1/\delta)\})$ replies |

For the last two rows $0<g\le1$, $0\le\delta\le1/4$ and $\log(1/0)=+\infty$. The probability is for each fixed world over independent protocol randomness. At fixed positive $g$ both costs are linear in $K$. For $g=1/K$ and zero failure, advice costs order $\log K$ and the single-group interface costs order $K$. With fixed positive failure probability both can be bounded independently of $K$ in that small-gain example.

## 2. What exact expectations can hide

Each answer is the population expectation of a fixed integrable function of the score and outcome. Once the function is selected the answer is affine in $a$, since only the component masses change. Selection may depend on earlier answers. No free paired summaries are assumed. Marginals, the component shapes and $p$ are known.

**Any gain.** Measure $K-1$ high masses and recover the last by subtraction. If the maximum $M$ is at most $5/4$, the formula for $D$ rules out every nonzero action. If $M>5/4$, move on a maximizing entry by $\min\{1,12(M-5/4)\}$. Its contribution to $D$ is strictly negative and its high gain is positive.

Conversely, follow the strategy on the all-ones vector. With at most $K-2$ replies there is a nonzero vector $v$ orthogonal to the answer rows and to the all-ones vector. Scale to maximum absolute value one and orient to have a $+1$ entry. Then $\mathbf1+v$ gives the same transcript, including adaptive choices by induction. The center forces no movement, whereas the alternative permits a safe positive move on its entry 2. No deterministic strategy using fewer queries works everywhere.

**Known order.** If the last entry is known to maximize high mass, only its value is needed for that rule. Without a measurement one cannot distinguish the center from the vector ending in 2 with other entries $(K-2)/(K-1)$. Testing the order without the promise requires $K-1$ measurements. Orient the same null vector with $v_K\le0$. Some entry is positive, so the center satisfies the order by a tie and the alternative violates it. At $K=2$ the full-class requirement was already one. There is no saving. The additional unit-saving promise changes the problem. For instance at $K=2$ it leaves only $(2,0)$ and $(0,2)$, and knowing the maximizing index then identifies the law without a query.

### A stronger obstruction for populations with an excellent solution

**Geometric fact.** Let $U$ be a $d$-dimensional linear subspace of $\mathbb R^K$. The section $U\cap[-1,1]^K$ has a vertex with at least $\lfloor d/2\rfloor$ entries equal to $+1$ and at least that many equal to $-1$.

For $d\le1$ this is immediate. Every vertex has at least $d$ saturated coordinates, and every edge at least $d-1$ coordinates fixed at a bound along the entire edge. Indeed, the independent active coordinate constraints at a relative interior point of a face have rank $d$ minus the face dimension, within $U$. Otherwise a direction outside that face's span would keep all active constraints fixed and allow a small motion both ways.

Set $h_0=\lfloor d/2\rfloor$. If no such vertex exists, every vertex lacks one sign, meaning fewer than $h_0$ entries have that sign. It cannot lack both. A vertex and its negative lack opposite signs. The graph of a polytope is connected, for example by [Balinski's theorem, Theorem 9.19](https://ti.inf.ethz.ch/ew/courses/Geo22/lecture/gca22-9.pdf). An edge on a connecting path must change the missing sign. Its commonly fixed coordinates number at most $2(h_0-1)<d-1$, a contradiction.

**Consequence.** Give the first $k$ answers at the center. Intersect the null space of their linear parts with the zero-sum subspace. Its dimension $d$ is at least $K-1-k$. When $d\ge2\lceil K/4\rceil$, the geometric fact supplies $v$ such that both $a^\pm=\mathbf1\pm v$ have at least $\lceil K/4\rceil$ zeros. These worlds satisfy the unit-saving promise. The center itself need not. Every prefix of this transcript extends to such a promised pair, which makes an adaptive strategy defined only on feasible histories legitimate.

Fix $0<g\le1$. No larger gain is attainable because the weights $a_i/K$ sum to one and all movements lie in $[0,1]$. A common action achieving $G\ge g$ in both must have $u\ge g$. The average of the two costs is $u/2+\sum q_i^2/(12K)\ge g/2+g^2/12$. Constant $q_i=g$ attains the bound on every world. This proves the sharp worst-case ordinary price for the stated query range, improving the earlier sufficient obstruction $K\ge4(k+1)$. For $K=8$ it covers three queries instead of one. It does not identify the exact transition at larger budgets. At $K=2$ the displayed dimension condition is empty. The explicit opposite pair still proves the zero-query price.

These lower bounds concern deterministic exact measurements. An exact expectation can encode arbitrarily many bits on a known **finite** set of laws. For example, a weighted sum with distinct binary place values can reveal every binary choice on the paired family below. Counting these expectations as fixed-precision messages would invalidate the comparison.

## 3. Finite advice and replies from one group at a time

**Advice.** An encoder knowing $a$ may send a fixed-length message of $b$ bits. The decoder then outputs $q$. Both can have private randomness and a public seed, independent of $a$. Count only bits sent. There is no channel through message length, timing or auxiliary metadata.

**Single-group access.** An analyst chooses one index at a time, adaptively from earlier replies and independent coins. A reply may give the exact $a_i$ or a prescribed bit of that entry. The site cannot choose an index or encode other entries in its answer. Count worst-case replies, excluding the request and its index. The lower bound allows exact local values. A single threshold bit per reply suffices for the upper bound.

Both constructions below are safe even when they miss the gain target. The lower bounds allow any policy with probability at least $1-\delta$ of the **joint** event $D\le0,\ G\ge g$. This concerns a realized action, with no guarantee on its errors when it fails.

### Shared cost of a large gain

Use the independent pair signs in the [sample lower bound](correction-theory.md) without smoothing. If $K$ is odd include one entry with value 1. All these laws meet the promise. For any fixed action, the sign bound gives probability at most $e^{-Kg/40}$ of success.

Fix every independent coin. A $b$-bit message yields at most $2^b$ actions. A $k$-query procedure has at most $2^k$ leaves on this family, even with exact answers, because each nonconstant coordinate has only two possibilities. For either budget $l$,

$$
1-\delta\le2^l e^{-Kg/40}.
$$

At least one bit or one reply is necessary even for arbitrarily small $g$. Otherwise complementing every sign leaves the decision unchanged and forces failure on at least one member of each pair. This and the exponential bound give $\Omega(1+Kg)$.

### Why high confidence costs something even with arbitrary advice

Let $m=2^b$ and $B=4(m+1)$. Suppose $K\ge4B$. Split $B\lfloor K/B\rfloor$ coordinates into $B$ equal buckets. Set the leftover entries to one. For a fixed public and private random tape, list the at most $m$ decoder actions. On the bucket variables impose the zero-sum constraint and one homogeneous constraint per action, whose coefficients are the **sums** of its movements in each bucket. The kernel has dimension at least $B-m-1=3B/4$.

Take a vertex $v$ of its cube section. At least $3B/4$ entries are saturated. Orient it so at least $3B/8$ entries equal $-1$. Assign $1+v_j$ to every coordinate in bucket $j$. The bucket mass sums to $B$ in bucket units. Each listed action now has $G=u$. There are at least $9K/32$ zeros since at least $3K/4$ of the coordinates were bucketed.

This bad input might depend on the coins. To remove the dependence, round the $B$ values to eighths while preserving their sum and zeros. Multiply by eight, take floors and give the missing units to the largest fractional parts. The error is at most $1/8$ per coordinate. Exact integers need no added unit because the deficit is smaller than the number of nonzero fractions if any exist. Each listed action now satisfies $G\le9u/8$, since all movements are nonnegative. For $u>0$ the cost is at least $u/4$. For $u=0$ there is no gain.

The rounded promised inputs lie in a **fixed** set of at most $17^B$ possibilities, independent of the coins. Each random tape fails on at least one. Summing failure probabilities over that finite set gives $\delta\ge17^{-B}$. If instead $K<4B$ then $m+1>K/16$ already. Thus, using the one-bit bound for small parameters,

$$
b=\Omega\big(\log_2(1+\min\{K,\log(1/\delta)\})\big).
$$

In particular zero failure requires order at least $\log_2 K$ bits even for a tiny positive gain.

### Why high confidence costs more for local requests

Choose a uniformly random support of size $r=\lceil K/2\rceil$ and put $K/r$ on that support. This is promised. Fix coins and follow the history of all-zero answers for at most $k\le K/10$ queries. Repeats give no additional exclusion. At any new index after $j<k$ exclusions the conditional probability of zero is $(K-r-j)/(K-j)\ge1/4$ for $k\ge1$. Thus this history has probability at least $4^{-k}$. The same argument applies to any procedure given only local functions by simulating it with the exact replies.

Given that history the remaining entries have common conditional mean at most $K/(K-k)\le10/9$. Hence $E[G]\le10u/9$ for the chosen action. Markov's inequality gives probability at most $8/9$ of $G\ge5u/4$ for $u>0$. Zero movement fails outright. It follows that $\delta\ge4^{-k}/9$. Together with the case $k>K/10$ and the one-reply bound, this gives $\Omega(\min\{K,\log(1/\delta)\})$. Taking the larger of the two lower bounds for each interface proves the claimed lower orders.

## 4. Matching ways to send useful information

For $g>1/128$ one can use the entire $K$-bit positive-support mask or ask for every coordinate. The full switch on that support is feasible, and $K\le128Kg$. If $g\le1/2$ in this regime, estimates within $1/240$ per coordinate also work. Keep every estimate at least $1/4$. No zero is retained. Every omitted positive mass is at most $61/240$, so the gain is at least $1-61/240>1/2$. Removing such groups only improves ordinary cost. For larger gains the stated construction uses exact support.

For $0<g\le1/128$ mark entries whose value, or fixed estimate with simultaneous absolute error at most $1/240$, is at least $13/10$.

* Every marked entry has true value at least $311/240$. A full switch there contributes at most $-1/(120K)$ to $D$ and at least $1/K$ to $G$.
* Every entry at least $313/240$ is marked. If the fraction at or above that level is $x$, then $1\le(3/4-x)(313/240)+(5/2)x$ by the promise. Thus $x\ge21/1148>1/64$.

**Local upper bound.** Sample distinct indices uniformly without replacement, asking only for the mark. Use

$$
n=\min\{K,\lceil\max\{128Kg,512\log(1/\delta)\}\rceil\}
$$

queries and act on the marked entries sampled. For $\delta=0$ take all $K$. If all are sampled the gain is sufficient. Otherwise let $X$ count the sampled entries certainly marked. By [Hoeffding's comparison for sampling without replacement, Lemma 1.1 in Bardenet and Maillard](https://arxiv.org/pdf/1309.4029), applied to the convex function $2^{-x}$,

$$
E[2^{-X}]\le(1-1/128)^n,\qquad
P(X<n/128)\le e^{-(1-\log2)n/128}\le e^{-n/512}.
$$

When $X\ge n/128$ the gain is at least $n/(128K)\ge g$. This gives the stated query order.

**Advice upper bound.** Make a public partition into $B=\lfloor K/w\rfloor$ consecutive blocks of width $w=\lceil128Kg\rceil$, appending the remainder to the last. Widths are between $w$ and $2w-1$. Call a block good if at least $1/128$ of its coordinates are marked. The fraction of all coordinates in good blocks is at least $1/127$. Indeed, if it is $\rho$ the marked fraction is at most $\rho+(1-\rho)/128$ and at least $1/64$. Acting on the marks in any good block suffices.

Draw $r=\lceil127\log(1/\delta)\rceil$ public independent uniform **coordinates** and use their blocks as the candidate list. Sampling coordinates gives each block the correct weight. If $r\ge B$ or $\delta=0$, enumerate the $B$ blocks instead. The encoder sends the index in this list of the first good block and its padded mark mask, or a sentinel and zeros for no good block. Failure is at most $(1-1/127)^r\le\delta$ when sampling, and zero when enumerating. The cost is at most

$$
2w-1+\lceil \log_2(1+\min\{B,r\})\rceil
$$

bits, with $r=\infty$ for $\delta=0$. This proves the claimed advice order.

## 5. What these comparisons leave out

The upper bounds assume a population oracle or estimates whose errors are already controlled **simultaneously**. An error $1/240$ on $a_i$ means an accuracy of $1/(240K)$ in conditional high probability and $p/(240K)$ in joint probability if $p$ is known. A one-bit reply can require considerable data and computation. The analysis does not price statistical estimation, private release, public randomness, or the index in a local request. The [sample theorem](correction-theory.md) concerns a different experiment. An exact global randomized measurement scheme with a nonzero probability of failure is also outside these results.

The deterministic lower bound uses standard geometry from [information-based complexity](https://arxiv.org/abs/2406.07108) and [elicitation](https://arxiv.org/pdf/2102.08218). [Assadi et al.](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ESA.2021.7) study recovering an element with linear or OR queries. Here simply identifying an entry of positive mass does not establish safety. For instance at $a_i=1$ every positive move on that group alone increases ordinary error. The advice model is a covering problem with success sets defined by two losses. Compare [Kostina and Verdú on fixed-length lossy compression](https://arxiv.org/pdf/1102.3944) and [Arumugam and Van Roy on decision complexity](https://proceedings.mlr.press/v139/arumugam21a.html). The coding ideas themselves are familiar. The concrete rate comparison is a candidate result specific to these loss-defined sets, with priority unresolved.

The earthquake study has paired forecasts and labels. These access restrictions cannot explain why the fitted B forecast failed against CatBoost. The practical relevance of the comparison depends on a development site having a real restriction on what may be released. The natural alternative is to let that site run an approved calculation locally. The [arithmetic checks](../tests/test_correction_bounds.py) test small examples and rounding boundaries. They do not certify the general arguments.
