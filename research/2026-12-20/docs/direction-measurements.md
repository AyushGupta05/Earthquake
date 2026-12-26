# Two populations with identical errors can need opposite corrections

26 December 2026 · Proposed result for independent review · [Research decision](direction-plan.md) · [General model](direction-floor.md)

**Knowing how well a score works on average can leave us unable to use it.** The example below gives a stronger objection to the first proposed experiment. Even the full residual distribution in each of two score bands can be insufficient. The example uses continuous outcomes, a known baseline and population quantities free of sampling error. Every number in it is constructed. These are not measurements of earthquakes.

The useful research question is which *assumption* lets a small number of measurements overcome this ambiguity. In one family, finding any useful safe correction can require all but one of the score groups to be measured. Knowing that the highest score really identifies the most promising group reduces the requirement to one measurement. Estimating and checking that order on new data is a separate problem.

## The four-score example

Predict zero initially. The high threshold is one and predictions can move up by at most one. Translation and positive rescaling give the same example in other units. Let $p$ be the high-label frequency with $0<p\le1/3$. For example, take $p=0.001$. The score $V$ has four positive values and a zero group. Entries below are joint probabilities **divided by** $p$.

| Score | Total mass / $p$ | High mass in population A / $p$ | High mass in population B / $p$ |
|---:|---:|---:|---:|
| 0.2 | 2/3 | 1/2 | 0 |
| 0.4 | 2/3 | 0 | 1/2 |
| 0.6 | 2/3 | 0 | 1/2 |
| 0.8 | 2/3 | 1/2 | 0 |

The remaining probability $1-8p/3$ is at score zero. It has outcomes uniform on $[-1,0]$. Each positive score has three components.

* The table's high mass has outcomes uniform on $[1,2]$.
* A fixed mass $p/24$ has outcomes uniform on $[-1,1]$.
* The rest has outcomes uniform on $[-1,0]$.

Hence each population has the same marginal law of the score, the same marginal law of the outcome, and even the same outcome distribution within each half of the score range. Both have exactly $p/2$ high mass in each half. The two populations are unrelated to the project methods also called A and B.

For an action $u$ between zero and one, the change in absolute error versus predicting zero is $-u$ on high labels and $u$ on negative labels. Averaging it over the uniform background on $[-1,1]$ gives $u^2/2$. Write $t_i$ for the entry in one high-mass column of the table. If $q_i$ is the action at positive score $i$ and $q_0$ the action at zero, the change in total MAE and the saving in high MAE are

$$
D=(1-8p/3)q_0+p\sum_{i=1}^4\big[(5/8-2t_i)q_i+q_i^2/48\big],
\qquad
G=\sum_{i=1}^4 t_i q_i .
$$

For **every** fixed blend $q(v)=s v$, $0\le s\le1$, both populations give $D=p(s/4+s^2/40)$ and $G=s/2$. The original high MAE is 1.5. Even the full population curves of these two metrics cannot identify the population. The same holds for every rule constant on each half of the score range.

* **With the correct pairing**, move by one at exactly the two scores containing high labels. Each population then has $G=1$ and $D=-17p/24$. This removes two thirds of high MAE and improves overall MAE.
* **With a common rule**, average $D$ over the two populations. The result is $(1-8p/3)q_0+p\sum_i(q_i/8+q_i^2/48)$. It is positive for any nonzero action on the support. The unchanged baseline is the only rule that protects overall MAE in both. Independent randomization cannot help by convexity.
* **With one well-chosen comparison**, the high gain of moving at the two outer scores tells us exactly which population we face, if these are the only two possibilities. Equally, the high mass at 0.2 alone suffices. Four fixed score quarters distinguish the populations too. This is a direct reason to compare a compressed representation against equally sized lists of paired losses.

There is an exact price for allowing deterioration. To achieve $G\ge g$ in both populations for $0\le g\le1$, their average gain requires $\sum_i q_i/4\ge g$. Convexity applied to the average cost gives

$$
\max(D_A,D_B)\ \ge\ p(g/2+g^2/12).
$$

Equality holds with $q_0=0$ and all four positive actions equal to $g$. For a 5% relative high reduction, $g=0.075$, the unavoidable increase in total MAE is $243p/6400$. The number can be small enough to disappear in rounded tables. It violates the original zero-increase condition for every $p>0$.

## How many exact measurements are necessary?

Fix $K\ge2$ distinct positive scores in $(0,1]$ and the zero score. Keep the zero group as before. At each positive score let the total mass be $8p/(3K)$, the uniform $[-1,1]$ background mass $p/(6K)$, and the high mass $p a_i/K$. Fill the remaining mass with the negative component. The unknown vector satisfies $0\le a_i\le5/2$ and $\sum_i a_i=K$. The score and outcome marginals, component shapes, $K$ and $p$ are given. This is a family of absolutely continuous label laws. The decisions are functions of the score alone.

For actions $q_i\in[0,1]$ we now have

$$
D=(1-8p/3)q_0+\frac p K\sum_i[(5/2-2a_i)q_i+q_i^2/12],
\qquad G=K^{-1}\sum_i a_i q_i .
$$

A measurement is one exact expectation of a known function of $(V,Y)$ with finite integrals. The function may depend on previous answers. Examples include a bin count, the population MAE of a specified rule and its conditional high MAE because $p$ is known. Each answer is affine in $a$ once its query is fixed. Duplicate or algebraically dependent answers supply no new directions. If scores come with free performance measurements, count the independent directions they already give. The whole blend curve in this family adds at most one, since its only unknown is $\sum_i a_i v_i$.

**Claim 1.** For a deterministic measurement strategy that must always satisfy $D\le0$ and achieve $G>0$ whenever a feasible positive gain exists, the worst-case number of scalar expectations on this family is exactly $K-1$.

**Proof.** With $K-1$ high masses the final one follows by subtraction. If the maximum $a_i$ is at most $5/4$, every nonzero move has positive cost. Otherwise one sufficiently small positive move on a maximizing group works. This proves the upper bound.

For the lower bound answer all the chosen queries at the central vector $a_i=1$. With at most $K-2$ measurements, their linear parts and the sum constraint share a nonzero null vector $u$. Rescale it to $\|u\|_\infty=1$ and orient it to have some entry $+1$. The alternative $a=\mathbf1+u$ is admissible and gives the same transcript, inductively including every adaptive query. The central vector forces zero action. The alternative has an entry 2, where moving by one gives $G=2/K$ and $D=-17p/(12K)$. A strategy seeing the same answers cannot meet the requirement on both. This argument also applies to randomizing the output with the transcript fixed if protection is required in expectation. It does not give a lower bound for randomized measurement designs with a failure probability.

**Claim 2.** Even if we restrict attention to populations where the maximum possible high movement is attainable with *strictly better* ordinary error, a strong obstruction remains. For any $k$ adaptive deterministic measurements and $K\ge4(k+1)$, two populations with identical answers can each attain $G=1$ and $D\le-p/16$. Every common rule with $G\ge g$ in both incurs worst-case cost at least $p(g/2+g^2/12)$, attained by constant movement on positive scores.

**Proof.** Again follow the transcript at the central vector. Intersect the null space just described with the cube $[-1,1]^K$ and take a vertex $u$. Its subspace has dimension at least $K-k-1$, so at least that many coordinates equal $+1$ or $-1$. Otherwise a nonzero subspace direction vanishing on all saturated coordinates would allow motion in both directions inside the cube. Since the coordinates sum to zero, at most $K/2$ equal either particular sign. At least $K/4$ therefore equal each sign.

Use $a^\pm=\mathbf1\pm u$. These agree on every query, and each has at least $K/4$ zero entries. In each population move by one on every group of positive high mass. The gain is one and the cost divided by $p$ is at most $(3/4)(5/2+1/12)-2=-1/16$. For a common rule the averages of cost and gain are exactly those at the central vector, so the same convexity argument as for four scores gives the sharp price. The central transcript is well-defined even on the restricted class. Each prefix can be extended to such a pair, so the strategy cannot identify an impossible prefix.

The query model matters. Unrestricted assistance from an analyst who sees the full joint law and sends back a chosen decision is a different problem. Real-valued expectations with unrestricted population probabilities are also different from finite precision, arbitrary messages, or empirical counts from a known finite dataset. These lower bounds do not prove a particular bit budget, a bound on neural network capacity, or a need for $K-1$ training samples.

## What changes when the highest score is informative?

If the last score is known to maximize $a_i$, **one** query of its high mass suffices for the any-improvement problem in Claim 1. When $a_K>5/4$ set $q_K=\min\{1,12(a_K-5/4)\}$ with all other actions zero. This yields strict ordinary improvement and positive high saving. Otherwise abstain. Zero queries are insufficient since the central vector and the vector with last entry 2 and all earlier entries $(K-2)/(K-1)$ are both allowed. This does not solve the problem of obtaining a *large* gain. This saves measurements only for $K\ge3$. For $K=2$ the top mass and the known sum also determine the other mass.

Verifying the weak order condition $a_K=\max_i a_i$ over the entire family takes $K-1$ measurements in the worst case. For the lower bound use the same central transcript and null vector as in Claim 1, now oriented so $u_K\le0$. Some entry must be positive because the vector is nonzero with zero sum. At the central vector the condition holds by a tie. At $\mathbf1+u$ it fails. Measuring $K-1$ masses suffices as before. Thus the order must come from a credible restriction or separate evidence if it is to save effort.

There is a useful check on an approximate claim about ranking. Write $M=\max_i a_i$. At zero ordinary increase every action satisfies

$$
G\le\min\{1,\ 24(M-5/4)_+\}.
$$

Indeed, $K^{-1}\sum_i q_i\ge G/M$, and $K^{-1}\sum_i q_i^2\ge K^{-1}\sum_i a_i q_i^2/M\ge G^2/M$ by Jensen's inequality under the high distribution. Substitute into $D\le0$ and divide by $G>0$. For a law with all $a_i$ equal to either zero or $M$ and mean one, the bound is attained by moving on the positive set at the displayed rate. If a separate argument supports $M\le a_K+\epsilon$, substitute this upper bound for $M$. For the 5% target the necessary threshold in this family is $M\ge1.253125$. A top group with a high enough rate but very little total high mass may still be insufficient by itself.

### How to check the underlying idea with real residuals

Return to the [general absolute-error setting](direction-floor.md). Use the probability law weighted by the allowed movement $d$. In each fixed score group define $C_i(t)=E[|t-Z|-Z\mid i]$ and the share of genuinely high labels $r_i=P(J=1\mid i)$. Suppose the top group has positive mass, $r_K>0$, and $C_K(t)\le C_i(t)$ for all groups and $0\le t\le1$. First-order stochastic dominance of $Z$ in the top group is sufficient since $t-2\min(t,Z)$ is decreasing in $Z$. Dominance of the integrated curves is enough by itself.

Under the ordinary cap relative to the starting predictor alone, any feasible positive high gain implies at least one group with a positive action $t$ and $C_i(t)\le0$. Otherwise the total cost is positive. Moving by $t$ only in the top group must then work. This implication does not require that every higher score be preferable at every action. It requires the stated dominance for the top group. It can fail under a stricter reference cap, when the top group contains no high labels, or when we require a specified gain. Outside the constructed family one exact high count does not reveal the whole cost curve.

Measure the largest violation $\max_{i,t}(C_K(t)-C_i(t))_+$ on development groups, along with top-group high mass and the best feasible improvement. For finite data, $C_i$ is piecewise linear, so the union of residual knots and endpoints suffices. Normalize *within* the group, keep zero-support cases unknown and account for the precision of a supremum over groups and movements. A violation below $\epsilon$ bounds the top-only excess by its movement mass times $\epsilon$ when a suitable group action exists. That is a sensitivity calculation. Any positive excess remains disallowed in the original study.

## The independent evidence needed even for two known populations

Suppose we observe $n$ independent pairs in the four-score example and know the two possible laws. For any target $0<g\le1$ with ordinary allowance below $p(g/2+g^2/12)$, no common action succeeds under both. The overlap of the two single-pair laws is $1-2p$. At each positive score the changed high mass is $p/2$, offset by the opposite change on negative labels. Those components have disjoint supports up to null sets. Total variation is therefore $2p$.

The overlap of product laws is at least $(1-2p)^n$, by taking the product of their common submeasure. On this common part the sum of the two failure probabilities is at least its mass, including for a randomized decision based on the sample. Consequently a failure probability at most $\delta<1/2$ in *each* population requires

$$
n\ \ge\ \frac{\log(1/(2\delta))}{-\log(1-2p)} .
$$

For a matching order, use the first high observation, whose score identifies the population exactly. Apply the corresponding rule or retain the baseline if no high label is seen. Its failure probability is $(1-p)^n$ for any target above zero at zero allowance. With $p=0.001$ and $\delta=0.05$, the lower bound is 1,151 independent observations after rounding up. This simple upper construction needs 2,995. The comparison holds in this two-law experiment. Substituting a catalogue's recording frequency for an independent event probability is unjustified.

## Scientific interpretation and checks

The calculation illustrates three separate costs. A common rule can fail despite excellent population-specific actions. A fixed set of summaries can miss the distinction even without estimation error. Paired labels can resolve it, but the required number of independent observations grows as the tail thins. An assumption on score order can help only if there is independent reason to trust it.

The lower bound uses a standard null-space argument. Compare [information-based complexity and adaptive measurements](https://www.cambridge.org/core/journals/acta-numerica/article/approximation-of-functions-optimal-sampling-and-complexity/9DE3C9486CD40D814B0F920A919F7B86), [elicitation complexity](https://proceedings.neurips.cc/paper_files/paper/2015/file/f0bbac6fa079f1e00b2c14c1d3c6ccf0-Paper.pdf), [statistical query access](https://research.ibm.com/publications/statistical-query-algorithms-for-mean-vector-estimation-and-stochastic-convex-optimization), [safe decisions with partial identification](https://arxiv.org/abs/2109.11679), [conditional score order and ROC curves](https://link.springer.com/article/10.1007/s10994-021-06115-2), and [rate-constrained optimization](https://proceedings.mlr.press/v139/kumar21b.html). The techniques, ordering principle and two-point testing idea are established. A potential contribution is the combination of an explicit two-risk price, the separation under identical errors, an information requirement under a safety constraint and a predictive explanation of when order matters. A priority search and independent verification could still reduce this to a useful example.

For a hand check, substitute $(1,0,0,1)$ and $(0,1,1,0)$ into the four-score formulas. On the correct population both give the stated $-17p/24$ ordinary change. On the other they give $31p/24$. We also checked the expressions in rational arithmetic for 101 blend fractions from 0 to 1 by 0.01 and all $11^4=14,641$ action vectors on the tenths grid at $q_0=0$. No nonzero vector satisfied both caps. A finite grid checks arithmetic and does not establish the continuum or the general dimension claim.

**Next falsification.** On held-out development groups, check whether the top score actually predicts cheap upward movement at any useful scale. Compare a top-only rule, conditional curves in two and four score bands, a simple affine rule, equally many predeclared paired-loss queries, and full paired calibration. Publish order violations, achievable and certified gains, and lost power separately. If the result depends on choosing the right partition after seeing the outcomes, or equal-budget direct tests do as well, drop the practical claim.
