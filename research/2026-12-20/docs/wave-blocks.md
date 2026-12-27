# When the labels give away the links

Two training questions should be separated. How many independent events were observed? How much can a learner infer about their grouping without receiving event identifiers? A label with many recorded digits can separate nearly every event, while another catalogue can report thousands of different events at just a few magnitudes.

[Scope](wave-blocks-plan.md) · [General proofs](wave-permutation.md) · [Gaussian risk calculation](wave-gaussian.md) · [Critical regime](wave-boundary.md) · [Checks](../experiments/wave_blocks.py)

## 1. What is visible in these catalogues?

Use the [existing training inventory](../results/wave/label_links.csv). In each eligible group the selected stations share the stored magnitude. In each encoder fitting partition, count high events, distinct high magnitudes and the number of magnitudes belonging to only one high event. Sum these three counts over the original five refits, with three separate partitions per refit for the tree and one for the temporal model. Each refit uses the same assignments at all three deadlines.

| Full support | High event appearances | Tree levels | Tree unshared | Temporal levels | Temporal unshared |
|---|---:|---:|---:|---:|---:|
| Northern Chile | 9 | 9 | 9 | 9 | 9 |
| GEOFON | 150 | 150 | 150 | 150 | 150 |
| INSTANCE | 67 | 48 | 37 | 39 | 26 |
| STEAD | 26 | 24 | 22 | 23 | 20 |
| Taiwan CWA | 945 | 716 | 539 | 472 | 234 |

The tree columns concern the amplitude stage, which needs two stations. These are sums of within-partition counts. The same event may recur in several refits. In Taiwan CWA, 539 high event appearances have a unique label in their tree fitting partition, compared with 234 in the larger temporal partitions. In two other catalogues, equality of the labels is already enough to reconstruct **every** high group in either eligible pool. This depends on knowing the pool, which was formed using the event IDs. The [pairwise precision audit](wave-labels.md) also covers the low records and the effects of rounding. STEAD has disagreement in the broader data even though selected groups here agree.

The counts describe eligibility. Estimating an effective sample size here would require extra assumptions. There are varying numbers of stations, weight changes, previously observed station metadata and dependence between events. In the two-list model below, a training label can serve as a common key. No test-time pairing or knowledge of a test target is involved.

## 2. A decision boundary for an idealized matching law

Keep the [one-station deployment model](wave-mean.md) exactly. A test record is high with probability 1%. A single station observes a sign-valued context $Z$ and amplitude $A=2.5H+\theta Z/4+\epsilon$, with independent standard Gaussian noise. The target is uniform on $[-0.1,0]$ below the threshold and equally likely to be 1 or 1.1 above it. The reference is the unique conditional median given amplitude alone. The learner must lower high MAE by 5% without worsening overall MAE, in expectation over training and at both possible signs $\theta$.

At a high training event let the left and right station contexts $Z,Z'$ be independent fair signs. Write $u=2.5-A$ for the training residual. Let

$$
u=\theta\beta Z'+\xi,\qquad u'=\theta\beta Z+\xi',
$$

with independent standard normal noises. Compared with the earlier finite example, the known training coefficient $\beta>0$ can now decrease, while deployment stays fixed. The sign transfers by assumption. Low training data supply no sign information. There are $n$ independent high events. A shared key, such as a label with an additional common index, partitions these events into $B$ blocks of arbitrary sizes $m_i$. Fix the partition in advance, or assign it independently of the paired measurements and sign conditional on the high labels. Condition on the block sizes. Within a block, the right list is uniformly permuted, independently across blocks. All side information other than this block membership is uninformative about the matching and the sign.

**Result.** As $\beta\to0$, the hidden-link experiment has the decision value of one normal observation with unit variance and signed mean $\theta s$ at

$$
s=\beta\sqrt{2B}.
$$

Disclosing correspondence changes $B$ to $n$. For the [specified decision](wave-gaussian.md) the unique critical strength obeys $0.555<s_*<0.556$. If the limiting strength is smaller than $s_*$, every learner eventually fails in at least one population. If strictly larger, a learner eventually meets both targets strictly at both signs. At a limiting equality the sign of a vanishing finite-sample margin is undecided by the limit. The two target errors are bounded after clipping the action, so a vanishing TV simulation error gives vanishing risk error, including conditional high error since the new case is independent given the population sign.

Suppose $n=4B$ and $\beta=1/(4\sqrt B)$. Both lists and all their values are available in either design. Knowledge of the links takes the limiting strength from $1/\sqrt8$ to $1/\sqrt2$, across the decision boundary. Adding more events under the same few observable keys is different from adding new keys. If every key is unique, disclosing the links changes nothing.

**Which part of the link matters?** Full linked values are available in the positive result. The [centering calculation](wave-centering.md) shows that at this scaling the differences alone have limiting strength $1/2$, below the critical value. With four events per key, keeping the differences and one residual mean per key crosses the boundary. The distinction also holds at eight such keys by a finite calculation.

**Why the normal reduction holds.** Relative to the product of the station marginals a correct link has likelihood

$$
(1+\theta Z\tanh(\beta u'))(1+\theta Z'\tanh(\beta u)).
$$

The marginal residual mixes two standard normals centered at $\pm\beta$, independently of its own context. In [Theorem 1](wave-permutation.md) take $\delta=\sqrt2\beta$ and $h=(Zu'+Z'u)/\sqrt{2(1+\beta^2)}$. Both conditional means vanish, the variance is one, and the fourth moments stay bounded. The norm of the remainder is $O(\beta^2)$ by the bounded sixth moments and $|\tanh x-x|\le |x|^3/3$. This proves the claimed equivalence. The next calculation exhibits the relevant data summaries directly.

## 3. A finite bound from observable totals

Divide each block's context sum and the **opposite** list's residual sum by $\sqrt{m_i}$. Stack both directions to get $2B$ coordinates of $v$ and $w$. Conditional on $v$, $w$ is standard multivariate Gaussian with mean $\theta\beta v$. The data reduce within this summary to $v$ and a unit-variance normal variable along $v$ with signed mean $\theta\beta\sqrt S$, $S=\|v\|^2$. At $S=0$ use any fixed direction. The remaining Gaussian can be simulated independently on the orthogonal complement. The distribution of $v$ is sign-independent. Therefore the minimax sign error **using the summary** is $E\Phi(-\beta\sqrt S)$.

Write $d=\beta^2<1$, $A_2=(1-d)^{-2}(1-d^2)^{-1}$ and $D_2=1+2d/(1+d)$. A finite upper bound on Le Cam distance from the full hidden-link experiment to the Gaussian experiment in Section 2 is

$$
\tfrac12\sqrt{A_2^B-D_2^B}
+\frac{\beta}{\sqrt{2\pi}}\sqrt{\frac{2}{B}\sum_i(1-1/m_i)}.
\tag{1}
$$

1. Use independent lists with the correct marginals as reference. The [cycle calculation](wave-match.md) bounds the likelihood second moment of a block by $A_2$ since $E\tanh^2(\beta u)\le d$. In each block the two products $v_j w_j/\sqrt{1+d}$ are mean-zero, orthonormal under the reference, and measurable from the summary. Each has expectation $\theta\beta/\sqrt{1+d}$ under the alternative. Projecting the likelihood onto the summary therefore keeps second moment at least $D_2$, including the constant. Independence across blocks gives the product bounds. From a summary, simulate the full data using the reference conditional law. Its density is the projected likelihood. Pythagoras and Cauchy-Schwarz give the first term. In the other direction simply compute the summary.
2. Since $ES=2B$ and $\operatorname{Var}S=4\sum_i(1-1/m_i)$ by fair sign moments, $E|\sqrt S-\sqrt{2B}|\le\sqrt{\operatorname{Var}(S)/(2B)}$. TV between unit-variance normals is bounded by the difference of their means divided by $\sqrt{2\pi}$. Independently add or remove $v$ and use this bound to obtain the second term. With every $m_i=1$ there is no loss at all. Full correspondence gives the normal model exactly at any size.

For bounded $B\beta^2$ both terms tend to zero as $\beta\to0$. The bound can be loose at moderate sizes. The [outward calculation](../results/wave/blocks.csv) uses $4B$ events with $\beta=1/(2\sqrt B)$, so each hidden design has local strength $1/\sqrt2$ at every size. The unequal design puts $3B+1$ events in one block, with each remaining block a singleton.

| Events | Equal blocks, sign error bounds | Unequal blocks, sign error bounds | Disclosed links |
|---:|---:|---:|---:|
| 16 | 0 to 0.50 | 0 to 0.496 | 0.07865 |
| 256 | 0.160 to 0.320 | 0.186 to 0.294 | 0.07865 |
| 16,384 | 0.229 to 0.250 | 0.233 to 0.246 | 0.07865 |

These are enclosures of a minimax sign error using (1) around $\Phi(-\beta\sqrt{2B})$, clipped to $[0,1/2]$. The known error is rounded. A sign error by itself cannot rule out meeting two requirements in expectation. The decision argument in Section 2 compares the **whole experiment**, using the [two expected risks](wave-gaussian.md) directly.

## 4. Even checking every triple can miss the difference

The [second theorem](wave-permutation.md) shows why the whole law of a permutation matters. Here is a finite case with **exactly identical assignment probabilities for any one, two or three specified matches**, down to their full joint law. There are two high labels, $m=65{,}538$ independent events per label, and $\beta=1/16$. All records are drawn in exactly the same way under two training designs. Only the prior on the hidden matching changes. Its law is known to the learner.

* In the first design each list is uniformly shuffled within its label.
* In the second, index each list by the projective line over $65{,}537$ elements. Independently within each label take a uniform fractional linear map. There is exactly one map for each choice of images of a fixed triple of distinct indices. The support has $N=m(m-1)(m-2)$ elements, compared with $m!$ in the first design.

**First design.** For the equal prior on $\theta$, mutual information in nats satisfies $I(\theta;\mathrm{data})\le A_2^2-1<0.01581$. Average the divergence to independent lists, drop the nonnegative mixture divergence and use the Pearson upper bound. The [certified posterior inequality](wave-mean.md) and [scalar bound](wave-uniform.md) use only the unchanged deployment law and the sign posterior. They give the following lower bound on the fair-average excess $R-R_0+\lambda(T-0.95T_0)$ for any learner, with $\lambda=0.01(e^{0.20}-1)$,

$$
10^{-6}\left(59.8-305\cdot1.56\,I(\theta;\mathrm{data})\right)>0.00005227.
$$

Hence no learner meets both expected MAE requirements at both signs.

**Second design.** Use just one of the two training blocks and score every allowed permutation $\tau$ by

$$
S_\tau=\sum_i \left(Z_i u'_{\tau(i)}+Z'_{\tau(i)}u_i\right) ,
$$

and choose the sign of the score of largest absolute value. At true matching $\pi$, the signed score $\theta S_\pi$ is normal with mean $2m\beta$ and variance $2m$. The chance of falling short of $3m\beta/2$ is at most $e^{-m\beta^2/16}$.

Conditional on the contexts, each $\theta S_\tau$ is normal with variance $2m$ and mean $\beta D_\tau$, where $D_\tau$ sums the products $Z_i Z_{\pi^{-1}\tau(i)}$ and $Z'_{\tau(i)}Z'_{\pi(i)}$. This variable has nonnegative expectation. Changing one of the $2m$ independent context bits changes the sum by at most four. The [bounded differences inequality](https://web.stanford.edu/class/stats300b/Slides/06-concentration.pdf#page=25) gives $P(D_\tau<-m/4)\le e^{-m/256}$. Otherwise the chance that this trial score in the wrong direction reaches $3m\beta/2$ is at most $e^{-25m\beta^2/64}$. A union bound gives

$$
P(\text{wrong sign})\le e^{-m\beta^2/16}
+N\left(e^{-m/256}+e^{-25m\beta^2/64}\right)
<1.13\cdot10^{-7}.
$$

Using that sign with the same [specified tilted median](wave-match.md) bounds expected overall MAE by **0.03384526** and high MAE by **0.77159495** in each population. The allowed limits exceed 0.03405021 and 0.78940211. Thus the second design meets both. This is an existence proof with a very expensive search. The calculation uses the finite group size and risk bounds, without enumerating its roughly $2.8\cdot10^{14}$ maps.

The two designs even have the same complete graph of possible links. A graph or a histogram of local assignment probabilities can miss the information in the set of jointly possible arrangements. The [actual earthquake exchange](wave-overlap.md) uses physical groups, magnitude bands, sampled records and constrained swaps. It implements neither of these laws. These conclusions concern the statistical interpretation of a control, with no claim that either signal size or search is realistic in seismology.

## Reproduce

Run the following in the study directory. The first command verifies the posterior inequality used above. The second verifies the scalar bound. The third prints the finite example and counts, recalculates the table and checks the cycle factorial moments through size seven. The tests also enumerate small likelihood expansions and actual binary channel products, check exact projective assignments over small fields, and verify that keeping every one-edge probability fixed can change sign error.

~~~sh
python -B -W error -m experiments.wave_mean --verify
python -B -W error -m experiments.wave_uniform
python -B -S -W error -m experiments.wave_blocks --verify
python -B -S -W error -m unittest discover -s tests -p test_wave_blocks.py
~~~
