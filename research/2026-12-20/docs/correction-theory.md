# When can examples from the tail be enough?

26 December 2026 · Theory draft for scrutiny · [Decision protocol](14-hour-research-plan.md) · [What the earthquake data showed](correction-results.md) · [Proof checks specified after the gate](correction-claims.md)

**A possible result for a restricted learning problem.** Imagine a frozen predictor and an alternative that sometimes helps. We must decide where to move towards the alternative. Seeing only the groups in which rare outcomes occurred can suffice for both lower rare-outcome MAE and no increase in overall MAE. The key assumption is that groups ranked highly by their share of rare outcomes have favorable **aggregate** correction costs in each future environment. A reversal defeats the guarantee.

The result below is an order bound with a matching lower bound, even against learners that see all the original observations. The cost of protecting many environments can be necessary even when their score and outcome marginals agree and the joint distributions are close. It remains necessary in a family where every eligible group has positive probability of high outcomes.

**Status.** The assumptions have not been established for earthquakes. The 15 cases in the experiment have different predictors, deadlines and scales. They are not 15 instances of the shared decision in this theorem. This note is a mathematical follow-up to a failed experimental gate. Priority and external proof review remain open.

## 1. What the learner gets to see

* Freeze two predictors $b,f$, a high-label event $H$ and a partition $I(X)\in\{0,1,\ldots,K\}$ before sampling. The partition and both forecasts must be available at prediction time. Group 0 always keeps $b$. In group $i>0$ issue $(1-q_i)b+q_i f$ with $0\le q_i\le1$. One vector $q$ must work everywhere. Labels decide success only during evaluation.
* The learner receives $n$ independent observations from **one** source. Write $p=P_{\rm src}(H)$ and $a_i=K P_{\rm src}(I=i\mid H)$. Assume $0<p\le1/3$, $K\ge2$, $0\le a_i\le5/2$ and $\sum_{i=1}^K a_i=K$. This last equality excludes high events in group 0 at the source. The learner does not know $a$. The bound can give $p$ to the learner.
* Fix $J\ge1$ evaluation distributions before drawing data. No labeled target observations are available. Their high-event probabilities $\pi_j$ are positive. Let $h>0$ be a fixed unit of MAE, and $\ell_v=|Y-v(X)|$. Assume finite losses. Write the full-switch contributions for each group and target as

$$
C_i^j=\frac{K}{\pi_j h}E_j[{\bf1}_{I=i}(\ell_f-\ell_b)],
\qquad
R_i^j=\frac{K}{h}E_j[{\bf1}_{I=i}(\ell_b-\ell_f)\mid H].
$$

Here $C$ includes the high observations. $R$ counts only those observations. Both are signed. Assume $|C_i^j|,|R_i^j|\le3$. The normalization by $\pi_j$ is a substantive restriction on ordinary harms, especially when $\pi_j$ is small.

Let $D_j$ be the change in total MAE divided by $\pi_j h$ and $G_j$ the saving in conditional high MAE divided by $h$, both versus $b$. Convexity of absolute loss implies

$$
D_j(q)\le K^{-1}\sum_i q_i C_i^j,\qquad
G_j(q)\ge K^{-1}\sum_i q_i R_i^j.
$$

These are one-sided comparisons for the interpolated **prediction**. The criterion is a realized policy with $D_j\le0$ and $G_j\ge g$ for every $j$ simultaneously, with probability at least $1-\delta$ over the training sample and learner coins. There is no allowance for even a small population increase on that event. Outside it, harm is possible.

### The condition linking source to targets

Use either line of this table for the whole problem.

| Class | Ignore source levels up to $\eta$ | Required ordinary margin $\gamma$ |
|---|---:|---:|
| I | 0 | $1/12$ |
| II | $1/128$ | $1/4$ |

For each nonempty $S_t=\{i:a_i\ge t\}$ with $t>\eta$, require, for every target,

$$
\sum_{i\in S_t} C_i^j \le -\gamma |S_t|,
\qquad
\sum_{i\in S_t} R_i^j \ge \sum_{i\in S_t} a_i .
$$

Keep ties together. The ordering uses the **share of all source high outcomes**, not the probability of a high outcome given the group. For instance, if $a=(2,2,0,0)$, contributions $C=(1,-2,1,1)$ and $R=(1,3,0,0)$ meet the inequalities even though switching in the first group raises ordinary loss. This is an example of the inequalities as numerical constraints.

The assumption supplies real information. In Class I, knowing the exact positive support would already solve the problem by switching on that set. If every group is known to have positive source mass among high outcomes, that is trivial. Class II allows low-mass groups to be harmful even when every group has some high outcomes. Even then, knowing which groups exceed the cutoff would suffice. The learning problem is to act without that knowledge.

## 2. Sample requirement

**Proposition.** Let $0<g\le1/4$ and $0<\delta\le1/4$. For either class, the worst-case number of independent source pairs necessary and sufficient for the simultaneous criterion is

$$
n_*=\Theta\left(\frac{Kg+\log(1/\delta)+\min\{K,\log J\}}{p}\right).
$$

The constants are universal. Logs are natural. This is a worst-case rate over the stated problems. Individual problems can require no data. For Class II the same order holds if every eligible group has normalized high mass at least $1/128$ at source and targets. In both classes we can also restrict the problems to identical group and outcome marginals across environments and target joint laws within total variation $p/5$ of the source.

**Interpretation.** A larger requested gain requires reaching more groups. Requiring high confidence calls for more evidence even for two groups. More target environments can demand broader coverage, up to a cost proportional to the group count. At fixed gain the first term is already linear in $K$. The effect of $J$ is easiest to see when $g$ is small. The theorem concerns an absolute gain $gh$ against one fixed baseline. It does not promise a 5% relative improvement against three competitors.

### An explicit sufficient procedure

1. Put $m=\lceil4Kg\rceil$, $L=\min\{2J,2^K\}$, $B=\lceil31752\log((1+L)/\delta)/m\rceil$ and $M=mB$. Use $n\ge 2M/p$ source observations.
2. Take the group IDs of the first $M$ high outcomes in observation order. If too few arrive, return $b$. Otherwise split them into $B$ disjoint batches of size $m$.
3. For each group $i$, let $q_i$ be the fraction of batches in which it appeared **at least once**. Use these fractions unchanged at every target.

Repeat visits within a batch count once. For example, batches $(1,1)$ and $(2,3)$ give fractions $(1/2,1/2,1/2)$. No target ranking is estimated. This is a construction to prove sufficiency. Its constants are conservative. For $K=100$, $g=0.075$, $J=1$ and $\delta=0.05$, the recipe uses $m=30$ and $B=4{,}334$. That is 130,020 **high** observations, or 260,040,000 independent source observations at $p=0.001$. This is neither a lower bound nor a proposed data collection target.

### Proof of sufficiency

Conditionally on enough highs, the retained group IDs are independent with probabilities $a_i/K$. This follows by conditioning on the entire pattern of high indicators, for which the conditional law of the retained IDs is always the same. Since $np\ge2M$, the binomial lower-tail bound gives probability at most $\exp(-M/4)$ of seeing too few highs.

The probability of visiting group $i$ in one batch satisfies

$$
w_i=1-(1-a_i/K)^m,\qquad
\frac{ma_i}{K+ma_i}\le w_i\le\frac{ma_i}{K}.
$$

The lower bound follows from $1-x\le e^{-x}$ and $e^x\ge1+x$. The upper bound is a union bound. On $a_i>\eta$ the vector of weights, set to zero elsewhere, is a nonnegative sum of indicators of upper level sets. Sort the distinct active levels and use the increments in $w$ between them, starting at zero. Thus the aggregate conditions apply to this weighted sum. They need not hold for each group separately.

The active levels have expected hit count at least $2(1-\eta)m/7$ by $m\le K$, $a_i\le5/2$ and their total mass. The ignored levels have expected hit count at most $\eta m$. Dropping the target index,

$$
\sum_i w_i C_i \le -2\gamma(1-\eta)m/7+3\eta m\le -m/42 .
$$

For the high saving, concavity of $1-e^{-x}$ gives $w_i\ge(m/K)(1-e^{-a_i})$. Since $x e^{-x}\le1/e$ for $x\ge0$, we have $\sum_i a_i w_i\ge m(1-1/e)$. On ignored levels the difference $a_i-R_i$ is at most $3+\eta$. Hence

$$
\sum_i w_i R_i\ge m(1-1/e)-(3+\eta)\eta m\ge m/2 .
$$

Write $\Delta_i=B(q_i-w_i)$. For a fixed vector $v\in[-3,3]^K$, $v\cdot\Delta$ is centered. Changing one high ID can delete one hit and add one hit in one batch, changing the sum by at most 6. The [bounded differences inequality](https://web.stanford.edu/class/stats300b/Slides/06-concentration.pdf#page=25) gives

$$
P(v\cdot\Delta\ge M/42)\le
\exp\left(-\frac{2(M/42)^2}{36M}\right)=e^{-M/31752}.
$$

Use either the $2J$ vectors $C^j,-R^j$ or all $2^K$ corners of the box, whichever is fewer. The maximum over the corners is $3\sum_i|\Delta_i|$, so the second option controls all target vectors simultaneously. Outside the union of these events, the aggregate ordinary change is nonpositive and the high saving is at least $(1/2-1/42)m/K\ge g$. Adding the insufficient-count probability gives at most $(1+L)e^{-M/31752}\le\delta$. Ceilings give $M\le m+31752\log((1+L)/\delta)$, proving the upper order.

## 3. Why the three terms are necessary

The lower bound allows all source observations, including real-valued outcomes on ordinary examples. The learner can know the construction, $p$, all common marginals and the target masks described below. It cannot see the hidden signs or outcomes from the targets. Giving unlimited unlabeled group IDs in this example would add no information. We use a distribution over instances only to establish a worst-case bound. A rule valid on every instance would have to succeed on average under that distribution.

### Continuous family and exact losses

The sole covariate is the group. Take $b=0$, $f=1$, $h=1$, $H=\{Y\ge1\}$. For a vector $z$ with mean one in $[0,5/2]^K$, assign each eligible group probability $8p/(3K)$. Within each group, the following entries are **joint** probabilities.

| Component | Outcome law | Joint probability in group $i$ |
|---|---|---:|
| High | Uniform $[1,2]$ | $pz_i/K$ |
| Background | Uniform $[-1,1]$ | $p/(6K)$ |
| Negative | Uniform $[-1,0]$ | $p(5/2-z_i)/K$ |

The remaining mass $1-8p/3$ belongs to group 0 with uniform $[-1,0]$ labels. The group and label marginals do not depend on $z$. The changes in integrated loss when moving to $q_i$ are $-q_i,q_i^2/2,q_i$ on the three respective components. Thus $R_i=z_i$, $C_i=31/12-2z_i$. In normalized units, writing $u=K^{-1}\sum q_i$,

$$
G_z(q)=K^{-1}\sum_i z_iq_i,\qquad
D_z(q)=\tfrac52 u-2G_z(q)+\frac{1}{12K}\sum_i q_i^2 .
$$

Every success requires $u>0$ and $G_z\ge\max\{g,5u/4\}$. The formulas also underpin the [separate results on aggregate access](correction-communication.md).

### A hidden choice in each pair

Set $r=\lfloor K/2\rfloor$. In each of $r$ pairs put $(2,0)$ or $(0,2)$ with independent fair signs. An odd unpaired coordinate has value 1. Call the positions assigned 2 active. For Class I keep the values. For Class II transform every value $v$ to $\eta+(1-\eta)v$ with $\eta=1/128$. The resulting source vector is $a$. This description works for both classes by taking $\eta=0$ for I.

A target may be identical to the source. More generally, let $F$ be a fixed subset of at most $r/10$ pair indices. Before applying the same transformation, set both entries of each pair in $F$ to zero and increase the active entry of each remaining pair to $2r/(r-|F|)$. Leave a singleton at one. This defines its vector $z$.

* The target values are in $[\eta,20/9]$. Every nonempty source level set above $\eta$ consists of all $r$ active positions with or without the possible singleton. On each such set the target sum equals the source sum and the average is at least $(3-\eta)/2>17/12$. This gives the required saving and even $C$ averaging at most $-1/4$. The component formula gives the absolute bounds on $C,R$.
* Only the high and negative mixture masses change at a given eligible group, on disjoint outcome supports. Consequently the joint total variation distance is $(p/K)\sum_i|z_i-a_i|=4p(1-\eta)|F|/K\le p/5$. Each target has the same label and group marginals as the source.
* Let $N$ count eligible source rows, so $N\sim{\rm Bin}(n,8p/3)$. The full sequence of group IDs is independent of the signs. Given those IDs, one can simulate all labels using independent uniforms and only the signs of the sampled pairs. Fixing the IDs, uniforms and algorithm coins leaves at most $2^N$ different possible outputs. A repeated appearance needs no new sign.

### Gain costs order $Kg/p$

Use targets identical to the source. For any fixed $q$ with $u>0$ the random variable $G_a-u$ is a sum of independent fair signs times $(1-\eta)(q_{2i-1}-q_{2i})/K$. The sum of squared coefficients is at most $u/K$ because $(x-y)^2\le x+y$ on $[0,1]^2$. The exponential moment bound $\cosh x\le e^{x^2/2}$ and Markov's inequality give

$$
P_q(\mathrm{success})\le
\exp\left(-\frac{K\max\{g-u,u/4\}^2}{2u}\right)\le e^{-Kg/40}.
$$

The exponent is smallest at $u=4g/5$. A zero action cannot succeed. Conditional on the independent randomness just fixed, take the union over all possible outputs, even though the chosen output depends on the signs. Averaging yields

$$
1-\delta\le E[2^N]e^{-Kg/40}=(1+8p/3)^n e^{-Kg/40}.
$$

This gives the claimed term when $Kg$ exceeds a universal constant. When it is smaller, the next lower bound absorbs the constant.

### Confidence costs order $\log(1/\delta)/p$

On the event $N=0$, complementary sign vectors produce the same information. Their average high saving is $u$, so they cannot both succeed. Hence

$$
\delta\ge\tfrac12(1-8p/3)^n.
$$

For $p\le1/3$, convexity on $[0,1/3]$ bounds $-\log(1-8p/3)$ above by $3p\log9$. Also $\log(1/(2\delta))\ge\tfrac12\log(1/\delta)$ in the stated range.

### Simultaneous protection costs order $\min\{K,\log J\}/p$

A collection of targets can collectively hide what was learned from a few observed pairs. The collection is fixed **before** drawing any sample.

Put $s=\min\{\lfloor r/20\rfloor,\lfloor\log J/\log(20e)\rfloor\}$. For $s=0$ use just the empty mask. Otherwise partition the $r$ pair indices into $20s$ buckets as equally as possible. Use a mask for each union of $s$ buckets. There are at most $\binom{20s}{s}\le(20e)^s\le J$ such masks. Each has size at most $s\lceil r/(20s)\rceil\le r/20+s\le r/10$. Repeat environments if needed. Every set of at most $s$ observed pairs is covered by at least one of these masks.

When $N\le s$, choose such a target for the failure argument using only the observed IDs. Condition on those IDs, the observed signs, the label randomness and learner coins. The output is fixed. The remaining signs are still fair. Complement all unobserved signs. Inside masked pairs the target weights stay at $\eta$. In each unmasked pair, the average at each coordinate over the two sign choices is $\eta+(1-\eta)r/(r-|F|)\le10/9$. A singleton stays at one. Thus the average gain is at most $10u/9$, below the necessary $5u/4$ for $u>0$. For $u=0$ the gain requirement fails. At least half the conditional instances fail on this one target.

If $n\le3(s+1)/(32p)$, then $E[N]\le(s+1)/4$, so $P(N\le s)\ge3/4$ by Markov's inequality. The average failure probability is at least $3/8>\delta$. This proves the third lower bound. The maximum of three nonnegative terms is within a factor of three of their sum, completing the order comparison.

## 4. A case where no amount of source data suffices

In the four-group construction choose the two target vectors $A=(2,0,0,2)$ and $B=(0,2,2,0)$. Even if the source is known exactly and equals $A$, target $B$ reverses the ranking that matters. Both targets have the same group distribution and the same label distribution. Each admits an individually safe action gaining one unit. A common nonzero action has positive average ordinary cost because their mean vector is all ones. With no action there is no gain. The target reversal violates the aggregate assumption.

For this pair we can say exactly how much ordinary deterioration a common gain would cost. If both high savings are at least $g$ then $u\ge g$. Averaging the costs and using the mean square bound gives

$$
\min_{q:\min(G_A,G_B)\ge g}\max(D_A,D_B)=g/2+g^2/12,\qquad 0\le g\le1 .
$$

The constant action $q_i=g$ achieves equality. In actual MAE units multiply by $p$. The baseline high MAE is $1.5$, hence a relative 5% reduction costs at least $243p/6400$ overall. This price can be tiny. It is strictly positive.

### The separate problem of learning which one law generated the data

Now only **one** of $A,B$ governs both training and evaluation. Both laws are known, their identity is unknown. Take $0<g\le1$ and an ordinary MAE allowance in $[0,p(g/2+g^2/12))$. The successful action sets are disjoint, so any successful policy choice identifies the law. Conversely, knowing the law, switch on its two high positions to obtain $G=1$ and $D=-17/24$. The wrong choice gives $G=0$ and $D=31/24$. The minimax failure probability equals the minimax testing error. This equivalence breaks at the price itself, where a common rule exists.

One high outcome identifies the law. If none arrives, only negative labels in eligible groups distinguish the two laws. Include the negative half of the uniform background. Under $A$ the total probability of an outer negative is $7p/24$ and that of an inner negative is $31p/24$. Under $B$ they swap. Conditional on no highs, the number $L'$ of these negatives is binomial with parameters $n,19p/[12(1-p)]$. Under $A$, given $L'$, the outer count $U$ is binomial with parameters $L',7/38$. Smaller outer count favors $A$. Break ties by a fair coin. The equal-prior likelihood rule has equal error under both laws by symmetry, so it is minimax. Its failure probability is

$$
(1-p)^n E\left[P_A(U>L'/2\mid L')+\tfrac12 P_A(U=L'/2\mid L')\right].
$$

For $p=0.001$, the [integer recurrence](../experiments/correction_bounds.py) and a [separate binomial calculation](../tests/test_correction_bounds.py) give the following.

| Independent pairs | Failure probability |
|---:|---:|
| 1,151 | 0.065509307094 |
| 1,320 | 0.050008248034 |
| 1,321 | 0.049929030018 |
| 1,400 | 0.044069867979 |

More observations can be ignored, so the optimal risk cannot increase. The minimum at 5% failure is **1,321**. This tightens the [earlier interval of 1,151 to 2,995](direction-measurements.md). The upper endpoint there used a particular first-high rule. The count here does not apply to general rare regression or to correlated stations from a single earthquake.

## 5. What could be distinctive, and what is already known?

| Close comparison | What carries over | Remaining distinction to scrutinize |
|---|---|---|
| [Scott and Nowak, minimum-volume sets](https://www.jmlr.org/papers/v7/scott06a.html) and [McAllester and Ortiz, missing mass](https://www.jmlr.org/papers/v4/mcallester03a.html) | Finding sets that cover enough probability and measuring the mass of observed bins are classical. For a binary switch on a set $S$ in the continuous construction, safety itself reduces to $G\ge31|S|/(24K)$. | The general target costs can have either sign and are unobserved. The lower bound allows fractional actions and the full source labels. |
| [Yadlowsky et al., treatment prioritization](https://arxiv.org/abs/2111.07966) | Assessing benefits along a ranking and forming weighted averages of cumulative effects are familiar ideas. | The ranking here is the distribution of source high events across a fixed partition. Its transfer value is an assumption. The theorem concerns learning a policy without target effect estimates. |
| [Hammoudeh and Lowd, positive shift](https://arxiv.org/abs/2002.10261) | One can sometimes learn despite changes in the distribution of positive examples. | Their formulation uses unlabeled source and target data and a fixed negative distribution. Our negative mixture may change. We require explicit inequalities on two target losses. |
| [Ben-David et al., domain adaptation](https://proceedings.mlr.press/v9/david10a.html) and [Hanneke and Kpotufe, transfer rates](https://arxiv.org/abs/2002.04747) | Unlabeled agreement alone can hide incompatible labels. How rates depend on source and target information is well studied. | The quantity here is the sample size to attain a prescribed gain with a zero ordinary allowance, simultaneously across targets satisfying the aggregate conditions. |
| [Haghtalab, Jordan and Zhao, on-demand sampling](https://arxiv.org/abs/2210.12529) and [Rothblum and Yona, multi-group learning](https://proceedings.mlr.press/v139/rothblum21a.html) | Simultaneous performance guarantees across distributions or groups already have sample-complexity theories. | Here the groups index actions. Performance is measured in different target environments. All samples come from one source, so the learner cannot request data from a failing target. |
| [Safe baseline decisions, partial calibration and risk testing](correction-priority.md) | Requiring baseline protection and controlling several losses are established objectives. | This construction has no calibration sample from the targets. Its guarantee comes from structural restrictions whose validity needs separate evidence. |

The useful question for external review is whether the matching rate, particularly the simultaneous lower bound with identical marginals and positive group masses, already follows from a known result after reducing to weighted set coverage. The construction uses familiar concentration, testing and covering arguments. Finding no identical statement in a targeted search does not settle priority.

### Where access restrictions matter

Consider a site developing a regression system from a historical archive before new sites supply outcomes. Local staff can freeze the two forecasts and the grouping and run an approved summary calculation on development data. In this upper bound they need only the batch visit totals and confirmation of enough high observations. No individual high labels need leave the site. The rule offers **no privacy guarantee**. A rare group count can itself be sensitive.

There are real constraints on what outside analysts see. [OpenSAFELY](https://docs.opensafely.org/outputs/requesting-file-release/) describes checks on releases. [NIST's age evaluation](https://pages.nist.gov/frvt/html/frvt_age_estimation.html) illustrates restricted submission frequency and aggregate MAE reports. Neither program is evidence for our alignment assumptions or an offer of this specific interface. The [communication analysis](correction-communication.md) asks what changes if only limited approved summaries can be transmitted. If the site can run an arbitrary local optimizer, a restriction to a few pre-specified queries needs its own justification.

### What would falsify the practical premise?

A single target and upper level set that violates a required inequality invalidates that version of the guarantee. Failure of a sufficient condition does not imply that improvement is impossible. The order of rare groups, station dependence, the choice of $h$, and the small ordinary cost scale all need evidence. The [real study](correction-results.md) has no such evidence. Even exact agreement with these assumptions on an old sample would not certify a future deployment.

For reproducibility, run the following from the study directory in the existing Python environment. The first command uses the standard library. The tests also use SciPy. No data or training run is required.

~~~sh
python -W error -m experiments.correction_bounds
python -W error -m unittest discover -s tests -p 'test_correction_bounds.py' -v
~~~

The tests exercise exact integration, the two-law threshold, small cube sections, rounded replies, distinct visits, tied and truncated levels, and covering masks with and without positive smoothing. They catch arithmetic errors. They cannot establish a general theorem or priority by enumeration.
