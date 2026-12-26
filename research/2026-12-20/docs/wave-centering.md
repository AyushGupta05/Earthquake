# When the station differences discard useful information

[Training model](wave-blocks.md) · [Expected losses](wave-mean.md) · [Gaussian comparison](wave-gaussian.md) · [Certificate](../results/wave/centering.csv)

**A finite counterexample.** With 32 rare training events, complete records with hidden links cannot meet both expected error requirements. Disclosing the links but retaining only the within-event amplitude differences also fails. Keeping these differences **and one mean per group of four events** suffices. That mean is already available to the learner without links. The result illustrates how two incomplete sources of information can complement each other.

This is a mathematical follow-up to the pairing study, written after its results. It is separate from the empirical protocol. No new predictions, parameter choices for the earthquake models or changes to the advancement tests enter here.

## 1. Same observations at deployment

Use the [two-sign deployment law](wave-gaussian.md) unchanged. A new event is high with probability 0.01. Its label is uniform on $[-0.1,0]$ otherwise and is 1 or 1.1 with equal probabilities when high. The learner gets one fair context sign $Z$ and one amplitude $A=2.5H+\theta Z/4+\epsilon$, with independent standard normal noise and high indicator $H$. The label within each class is independent of these inputs. The reference is the conditional median given amplitude alone. For each of the two unknown signs $\theta$, require

$$
 R_\theta \le R_0,\qquad T_\theta\le 0.95T_0,
$$

where $R,T$ denote overall and high MAE, with subscript 0 for the reference. Both include training randomness. There are no other deployment records or calibration data. All parameters except the sign are known.

At training take $n=4B$ independent high events, two stations each, and $\beta=1/(4\sqrt B)$. Thus $n\beta^2=1/4$. The two contexts $Z_i,Z'_i$ are independent fair signs. The amplitude residuals are

$$
 u_i=\theta\beta Z'_i+\xi_i,\qquad
 u'_i=\theta\beta Z_i+\xi'_i
$$

with fresh independent standard normal errors. The correspondence between this training interaction and the deployment sign is **assumed**. Fix $B$ known nonempty groups independently of the population sign, contexts and measurement errors. All visible training labels and metadata are fixed across the two populations. Both stations carry the shared key. A key may include a label and an additional index. All visible labels are constant within each key and no other fields give matching information. Extra low training observations are independent and uninformative.

| Training observation | Can a single rule satisfy both inequalities in both worlds? |
|---|---|
| Complete station records with independent uniform hidden links inside keys | No, for any positive $B$ and any such partition |
| Linked contexts and all paired differences $u_i-u'_i$ | No, for any positive $B$ and any such partition |
| Linked contexts, all differences and the mean of both stations' residuals within each key | Yes for eight equal keys of size four, and eventually for any partitions as $B$ grows |
| All linked values | Yes for any positive $B$ |

The four comparisons use different training information. In the third row, each mean is a **single number over all eight recordings** when a key contains four events. For any key of size $k>1$ the learner cannot recover the individual residuals. Even given the sign and contexts their individual conditional variance is $(k-1)/(2k)$ after projection. A singleton key discloses both residuals. The differences-only row drops both original residuals once their difference has been formed.

## 2. Why the two smaller experiments fail

Under a fair prior on the sign let $W=E[\theta\mid D]$ be its posterior mean given the training observation. Write $g(w)=3w^2/(4-w^2)$. From the [posterior loss bound](wave-mean.md), the average over the two signs of the excess

$$
 R_\theta-R_0+0.01(e^{0.20}-1)(T_\theta-0.95T_0)
$$

is at least $10^{-6}(59.8-305E g(W))$ for any rule. A positive lower bound excludes joint success. This argument concerns both expected losses. A lower bound on the probability of guessing the sign incorrectly would not by itself suffice.

### Anonymous lists

Use independent lists with the correct single-record marginals as reference $Q$. Let $x,y$ be the likelihoods at the two signs. The [cycle formula](wave-match.md) gives, with $d=\beta^2=1/(16B)$,

$$
 \max(E_Qx^2,E_Qy^2)\le [(1-d)^{-2}(1-d^2)^{-1}]^B
 \le (16/15)^2(256/255).
$$

The formula bounds each key's second moment by the infinite positive series at $d$, since the squared response of the binary Gaussian channel is at most $d$. The last inequality follows by applying $(1-z)^B\ge1-Bz$ to each factor.

For nonnegative likelihoods,

$$
 \frac{(x-y)^2}{2(x+y)}
 \le \frac{1+\sqrt2}{4}\{(x-1)^2+(y-1)^2\}.
$$

Take the left side to be zero at $x=y=0$. At fixed $t=x+y>0$ the ratio of the left side to the sum of squares increases weakly in $|x-y|$ wherever defined. Its maximum is bounded by $t/[(t-2)^2+t^2]$, largest at $\sqrt2$. Integrating gives

$$
 E g(W)\le E W^2
 \le 1.21\{(16/15)^2(256/255)-1\}<0.17211.
$$

The average weighted excess is thus at least $7.30\cdot10^{-6}$.

### Actual links, differences alone

Use the normalized differences $(u_i-u'_i)/\sqrt2$ with both context signs. Conditional on the contexts they are independent unit-variance normals with squared mean vector length $2K\beta^2$, where $K$ counts unequal context pairs. The average relative entropy to the zero-mean Gaussian with the same context law is $\beta^2 E K=1/8$. This upper-bounds the sign information $I(\theta;D)$ by the chain rule. The [scalar entropy inequality](wave-uniform.md) gives

$$
 E g(W)\le1.56 I(\theta;D)\le0.195 .
$$

Consequently the average weighted excess is at least $3.25\cdot10^{-7}$. This excludes **every** learner given the differences and contexts, including procedures that retain the whole sample until deployment. In the [earlier 32-event example](wave-mean.md), the training coefficient remained $1/4$. Here it is $1/\sqrt{128}$ at the same event count. The two conclusions use different signal strengths.

## 3. What an extra mean contributes

Stack the $2n$ residuals into $U$, with corresponding opposite-station context signs $V$. Conditional on the observable contexts,

$$
 U=\theta\beta V+\xi,\qquad \xi\sim N(0,I_{2n}).
$$

Let $P$ be an orthogonal projection on residuals chosen independently of the population sign, the contexts and all measurement errors. It may depend on the fixed partition. The training observation consists of $V$ and $PU$. Put $L=V^\top PV$. Given $V$ the observation is equivalent for every decision to

$$
 G=V^\top PU/\sqrt L\sim N(\theta\beta\sqrt L,1).
$$

If $L=0$, supply an independent standard normal instead. The normal coordinates orthogonal to $PV$ are pure noise and can be simulated afresh. In the reverse simulation, retain $V$ as part of the experiment. With all links and the full data $L=2n$ deterministically, giving strength $1/\sqrt2$. This exceeds [0.556](wave-gaussian.md), so adding independent noise after rescaling suffices to implement the successful Gaussian rule.

Retaining all pair differences keeps a subspace of dimension $n$. A mean over a key lies in its orthogonal complement. Different keys have disjoint support. In general keep $r$ extra linearly independent summaries of the event sums, fixed in advance. Then $P$ has rank $m=n+r$.

Because $V$ has independent fair coordinates,

$$
 E L=m,\qquad \operatorname{Var}(L)=2\left(m-\sum_jP_{jj}^2\right)\le2m.
$$

Indeed $L$ is the trace plus $2\sum_{i<j} P_{ij} V_i V_j$. The products are pairwise orthogonal and $\sum_{ij}P_{ij}^2=m$. This is the familiar [Hutchinson variance identity, Avron and Toledo, Lemma 1](https://www.cs.tau.ac.il/~stoledo/Bib/Pubs/trace3.pdf#page=2).

The two directions of simulation between this experiment and a scalar normal of strength $\beta\sqrt m$ have total variation error at most

$$
 \frac{\beta}{\sqrt{2\pi}}E|\sqrt L-\sqrt m|
 \le \frac{\beta}{\sqrt{2\pi}}\sqrt{\operatorname{Var}(L)/m}.
$$

For one direction keep $G$ and discard $V$. For the other sample $V$ independently and reconstruct the projected vector from the scalar as above. Conditional normal means differ by $\beta|\sqrt L-\sqrt m|$ in either calculation. For vanishing $\beta$ the bound tends to zero uniformly over all such fixed subspaces. Clipping predictions to the label range bounds both losses, so strict gaps survive.

If $r/n\to\rho$, the limiting strength is $\sqrt{1+\rho}/2$. The [certified critical strength](wave-gaussian.md) puts the critical extra dimension per rare event strictly between **0.232100 and 0.236544**. Above the critical ratio both goals are eventually attainable. Below it they are eventually impossible. At equality this limit alone does not decide the finite comparison. One mean per key gives $\rho=1/4$, hence limiting strength $\sqrt5/4\approx0.5590$. By comparison, hidden whole records at the same partition have [limiting strength](wave-blocks.md) $1/\sqrt8$, and linked differences alone give $1/2$.

**Restriction.** This is a statement about linear summaries of the residuals with the subspace fixed independently of the contexts. If the direction may depend on $V$, the single dot product $V^\top U$ already retains all the information about the sign. There is no general dimension or bit lower bound here.

## 4. Finite success with the group means

Use eight keys with four events apiece. Let $P$ retain each of the 32 differences and the eight means. The [certificate](../results/wave/centering.csv) verifies a single explicit action, using the same 0.24575 tilt as at the upper end of the Gaussian comparison. No asymptotic approximation enters this check.

1. Within a key with eight context signs $v_1,\ldots,v_8$, let $k$ count disagreements within pairs. Its contribution to $2L$ is $4k+(\sum_j v_j)^2/4$. Among the 256 equally likely assignments, the values $0,4,5,8,12,13,16$ have multiplicities $6,8,48,48,48,80,18$. Convolving the counts eight times enumerates all $2^{64}$ contexts with 120 distinct squared lengths. The mean and variance of $L$ are 40 and 30.
2. Given $i=2L$, the squared strength is $i/256$. Round the strength down to the nearest multiple of $10^{-9}$. To realize the smaller strength, multiply the scalar observation by the new-to-old ratio and add fresh Gaussian noise to restore unit variance. At zero energy use an independent random sign in group zero.
3. For each positive rounded strength, keep the observation sign and group its magnitude in the [Gaussian cells](wave-gaussian.md) of width $1/16$ up to 4 plus a last unbounded bin. For each bin let $M$ be its probability and $D$ the probability difference of the two signs under the positive population. Under the negative population the sign probabilities exchange. Assign the bin to the nearest hundredth of its computed posterior magnitude $D/M$, using the code's rational approximation and ties to even. This is a deterministic grouping, identical in the two populations.
4. Sum $M$ and $D$ within these groups with the exact context probabilities. Let $w$ approximate the resulting ratio within $10^{-12}$. Use the [tilted median](wave-gaussian.md) for prior mean equal to the stored sign times $w$, with the one available station context and amplitude. The choice of the action uses no unknown parameter.
5. Overall and high risks are equal at the two signs by reflection. The conditional expected loss for a fixed clipped action changes by at most 0.6 times the error in the posterior mean since the label range is 1.2. Add $10^{-12}$ to each bound. The [integer arithmetic check](../experiments/wave_centering.py) uses the existing outward integration code for the normal probabilities, cutoffs and conditional losses.

| Expected MAE | Conservative lower limit for the permitted error | Upper bound for the combined rule | Minimum slack |
|---|---:|---:|---:|
| Overall | 0.0340502115 | 0.0340498234 | 0.0000003881 |
| High, after requiring 5% less | 0.7894021179 | 0.7893469688 | 0.0000551491 |

The tiny margins suffice to establish a strict separation for this law. They do not establish practical importance. A floating calculation preceded the interval check. The [tests](../tests/test_wave_centering.py) independently compute the projection, the energy histogram and direct integrated losses for both signs.

## 5. Scope

Within-group contrasts and between-group means are classical. See [Bell and Jones on the within and between effects](https://www.cambridge.org/core/journals/political-science-research-and-methods/article/explaining-fixed-effects-random-effects-modeling-of-timeseries-crosssectional-and-panel-data/0334A27557D15848549120FE8ECD8D63). This example ties their separation to two fixed expected MAE requirements and an observation with unknown correspondence. The result makes no priority claim.

The paired earthquake model actually retains original amplitudes and shape features at the final readout. It does **not** face the information restriction in the differences-only calculation. Catalogue keys, nuisance structure and shuffling also differ. Nothing here attributes the empirical failure to centering or changes the stopping decision.

Run from the study directory with Python 3.10 or newer. The first four commands use only the standard library. The numerical tests also use the [study dependencies](../requirements-decision.txt).

~~~sh
python3 -B -S -m experiments.wave_mean --verify
python3 -B -S -m experiments.wave_uniform
python3 -B -S -m experiments.wave_gaussian --verify
python3 -B -S -m experiments.wave_centering --verify
python3 -B -W error -m unittest discover -s tests -p test_wave_centering.py
~~~
