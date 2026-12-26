# What can the signed peer features identify?

[Study findings](wave-theory.md) · [Controls](wave-controls.md) · [Prior work](wave-priority.md) · [Actual encoder](../experiments/wave_pairs.py)

This analysis checks the representation in route A. It gives conditions under which one could interpret the learned features. It assigns no performance guarantee to the fitted readout.

## 1. An event contribution disappears even if source and station are correlated

Suppose the measured log amplitude has the form $a_{ei}=s_e+h_*(z_{ei})+\xi_{ei}$, with an arbitrary common event term $s_e$. Let $P_e=I-{\bf1}{\bf1}^\top/n_e$ subtract the mean in an event of $n_e$ stations. Since $P_e{\bf1}=0$, the squared loss on $P_e(a-h)$ removes every $s_e$ exactly. If $E[\xi_e\mid z_e,e]=0$, replacing $h_*$ by $h$ adds expected loss

$$
\sum_e\frac{\|P_e(h_*(z_e)-h(z_e))\|^2}{n_e}
=\sum_e\frac{1}{n_e^2}\sum_{i<j}
\big[(h_*-h)(z_{ei})-(h_*-h)(z_{ej})\big]^2
$$

up to a common normalizer. The factor $1/n_e$ gives equal total weight per event. Singletons convey no contrast. In ordinary regression the conditional mean also contains $E[s_e\mid z]$, which can absorb source variation. If source and station interact multiplicatively in log units, the common-term argument may fail.

For a finite context dictionary let $D_e$ assign station rows to context columns, one entry of one per row. Define $G=\sum_e D_e^\top P_eD_e/n_e$. The displayed identity makes $G$ a graph Laplacian linking contexts observed together. Its null space consists of constants on each connected component. Subtracting one global mean leaves every other component offset unidentified. Weak overlap also matters. With independent centered record noise of variance $v_e$ in event $e$, the variance of a least-squares contrast $c^\top\hat h$, $c\perp\ker G$, is

$$
\sum_e\frac{v_e}{n_e^2}\|P_eD_eG^\dagger c\|^2
\le \max_e(v_e/n_e)\,c^\top G^\dagger c .
$$

This follows from the normal equations $\hat h=G^\dagger\sum_e D_e^\top P_ea_e/n_e$ in the minimum-norm convention. It is a finite-dictionary calculation. The boosted representation shares structure across continuous inputs, so its output may also be determined by extrapolation and regularization. Compare [Jochmans and Weidner](https://arxiv.org/abs/1608.01532) on fixed effects and [Shah et al.](https://proceedings.mlr.press/v38/shah15.html) on comparison graphs.

## 2. Signed distance can carry a remaining bias

For an anchor residual $x$ and two other residuals $v,w$ in the same event, define distances $L=[\min(v,w)-x]_+$ and $U=[x-\max(v,w)]_+$. Checking the three possible positions of $x$ gives

$$
L+U=\tfrac12(|x-v|+|x-w|-|v-w|),\qquad
L-U=\psi(x,v,w)=\operatorname{median}(x,v,w)-x.
$$

Both are translation invariant. The first averaged over distinct peer pairs is the [fair ensemble CRPS formula](https://scoringrules.readthedocs.io/en/latest/crps_estimators.html) at the anchor. [Ferro's sampling conditions](https://empslocal.ex.ac.uk/people/staff/ferro/Publications/ferro2013.pdf) do not follow from shared earthquake membership. The second is the displacement that projects the anchor onto the peers' interval. These identities and their event averages have precedents described in the [priority note](wave-priority.md).

Write $b(z)=h_*(z)-\hat h(z)$ after fixing the first-stage fit. Subtract the common event term from all three residuals. For a training anchor the first argument of $\psi$ is $b(z)+\xi$. Suppose for now that $(\xi,V,W)$ has a common integrable joint law across anchor contexts, and conditionally on $\xi$ the two peers are independent with the same distribution function $F_\xi$. This is a strong hypothesis about how peers are sampled. Put $g(t)=E[\psi(t+\xi,V,W)]$.

For fixed peers the displacement is 1-Lipschitz, with derivative $-1$ outside their interval and zero inside. Integrate this derivative over any finite interval and interchange integrals. Endpoints contribute zero Lebesgue measure even when the peer law has atoms. Thus almost everywhere

$$
g'(t)=-E\{F_\xi(t+\xi)^2+[1-F_\xi(t+\xi)]^2\}\in[-1,-1/2].
$$

Therefore for $t'>t$, $(t'-t)/2\le g(t)-g(t')\le t'-t$. The conditional mean of the signed output orders the remaining biases in reverse, with a two-sided sensitivity bound. Both constants are attained over intervals, for example outside the support or between two equally likely atoms with zero anchor noise. This derivative is related to [Liu's one-dimensional simplicial depth](https://projecteuclid.org/journals/annals-of-statistics/volume-18/issue-1/On-a-Notion-of-Data-Depth-Based-on-Random-Simplices/10.1214/aos/1176347507.pdf#page=2).

### A bound that exposes the assumptions

Let $m(z)$ be the actual training conditional mean of $L-U$, $\hat m(z)$ its fitted approximation, and $\eta(z)=|m(z)-g(b(z))|$. A coupling of the true context-specific and ideal common laws bounds $\eta$ by the mean of

$$
|\xi-\xi'|+\max\{|V-V'|,|W-W'|\}.
$$

The reason is the anchor Lipschitz bound and the fact that changing the interval endpoints moves any clipped point by at most their largest displacement. On the ideal law the map $t\mapsto t+\frac43[g(t)-g(0)]$ fixes zero and has slope in $[-1/3,1/3]$. The constant is the ordinary optimal step for slope magnitudes between $1/2$ and one, consistent with [gradient contraction bounds](https://arxiv.org/abs/1705.04398).

For a **diagnostic construction** with access to the centering constant, let $R=a-\hat h(z)$ and $\widetilde R=R+\frac43(\hat m(z)-g(0))$. Then

$$
|\widetilde R-(s_e+\xi)|
\le \tfrac13 |b(z)| + \tfrac43(\eta(z)+|\hat m(z)-m(z)|).
$$

For any readout with Lipschitz constant $K$ in the corrected coordinate, multiply the right side by $K$ and average to bound the absolute MAE difference from that same readout with ideal input. The triangle inequality works separately for all records and the high subset. To guarantee improvement against an existing predictor, the ideal predictor would still need to beat it by enough on both distributions. A shift toward contexts with large $\eta$ can erase a gain. The actual predictor appends both fitted distances to a tree. It never uses this diagnostic step. The unknown $g(0)$ need not vanish and a tree need not satisfy the Lipschitz assumption.

## 3. Checks that can disprove an interpretation

* **Conditional support.** For a uniformly drawn pair without replacement from a fixed pool of $M\ge2$ peers, the outside probability at a point separating $k$ peers from the rest is $[k(k-1)+(M-k)(M-k-1)]/[M(M-1)]$. Its minimum is at least $(M-2)/(2(M-1))$. With just two opposing peers the slope can be zero throughout their interval.
* **Reversal.** Set the anchor noise to zero and give an anchor of bias $b$ two peers both at $2b$. The signed displacement is $b$, increasing with its bias. A feature-dependent station pool can reverse the interpretation exactly. The [enumerated cases](../results/wave/theory_peers.csv) include both failure modes.
* **Simpler explanation.** Under a common finite-mean law the mean of the two peers minus the anchor has conditional mean equal to a constant minus $b(z)$, with unit slope magnitude. The slope bound by itself gives no reason to prefer the distance targets. Their robustness to a single extreme peer also does not protect against a corrupted anchor.
* **Training versus inference.** After fixing all training artifacts, these columns are deterministic functions of the new shape and station descriptors and the amplitude, all present in F. The unrestricted Bayes risk conditional on F cannot decrease by appending them. An advantage over an actual fitted F model would demonstrate a gain under limited data, model restrictions or shift. The [single-view experiment](wave-theory-proof.md) instead gives its new predictor an additional measurement relative to a base-score-only rule. Its oracle cannot substitute for the matched F control.

A reduction in within-event variance validates an intermediate task. It can also remove a predictive feature if that feature varies with the source across receivers. The decisive check remains a comparison on the two held-out MAEs with the same inputs, fitting rows and model budget.
