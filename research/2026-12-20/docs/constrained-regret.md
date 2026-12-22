# How much rare-target accuracy can a forecast recover at unchanged overall error?

[Problem](decision-window.md) · [Two empirical candidates](shortlist.md) · [Single-median theory](distance-score.md) · [Prior work](competitor-audit.md)

Suppose we know an upper bound on a distribution forecast's error. How close can a decision based on that forecast come to the best rare-target MAE attainable **without any increase in overall MAE**? The answer depends on what the forecast score measures, how rare the targets are, and how much room the reference leaves for ordinary improvement. Even an accurate forecast can be inadequate when the reference is almost optimal.

Here is a proposed sharp comparison. It is a population result. The input is a bound on *excess proper score*, which is generally unknown in an experiment. The proof uses an ideal decision to show what is possible given that information. Neither empirical candidate receives such a bound. No additional predictor is entered in the benchmark.

## Model and target

Work on a finite covariate space of arbitrary size. Each deployment input has probability law $\nu$ and conditional outcome law $P_x$ on $[-1,1]$. The high event is $J=\{Y\ge0\}$ with deployment probability $\pi>0$. A supplied conditional forecast is $Q_x$. A baseline $b$ and any admissible report $a$ are functions of the input alone with range $[-1,1]$. Put

$$
 A_P(a)=E_{\nu P}|Y-a(X)|,\qquad
 H_P(a)=\pi^{-1} E_{\nu P}[1_J|Y-a(X)|].
$$

Write $g_P=A_P(b)-\min_a A_P(a)$ for the improvement available on average, and

$$
 V_P(b)=\min_{A_P(a)\le A_P(b)} H_P(a).
$$

The minimum exists by compactness. $V_P$ is an oracle value, not the error of a specific estimator. A report can improve strictly on high MAE at unchanged or lower overall MAE exactly when $H_P(b)-V_P(b)>0$.

There is a source law $\mu$ on inputs. Assume $\nu(x)\le M\mu(x)$ at every input, $1\le M<\infty$. The conditional excess score is bounded in source average by

$$
 \sum_x \mu(x) D(P_x,Q_x)\le\delta.
$$

Here $P_x$ denotes the same conditional law in both populations. More generally it suffices to assume the displayed bound for deployment conditionals weighted by $\mu$. No conclusion about unseen changes in the response mechanism follows from a source-only score in that case.

A procedure is told $\mu,\nu,Q,b,M,\delta$ and can also be told $\pi$ and a lower bound $g$ on $g_P$. It is **safe** for this decision problem if its report satisfies $A_P(a)\le A_P(b)$ for every feasible truth. A baseline fallback qualifies. The minimax regret $\mathcal R_D$ is the infimum over such procedures of the worst value of $H_P(a)-V_P(b)$ over all inputs to the problem and all compatible truths with prevalence $\pi$ and $g_P\ge g$. The word safe concerns this one expectation, with no implication for alerts or for individual outcomes.

## Sharp comparison

For a conditional distribution $R$ write $s_R=R(J)$, $m_R=E_R|Y|$, $w=1+3\,1_J$, $d_R=1+3s_R$ and $r_R=E_R[w|Y|]/d_R$. Define the CRPS divergence $D_0(P,Q)=\int_{-1}^1(F_P-F_Q)^2\,dt$. The three other divergences are

$$
 D_d=D_0+d_P(r_P-r_Q)^2,\qquad
 D_b=D_0+(s_P-s_Q)^2,\qquad
 D_\ell=\mathrm{KL}(P\,\|\,Q).
$$

They correspond respectively to CRPS with a weighted distance regression, CRPS with a cutoff Brier term, and the full logarithmic score. The first two use coefficient one for clarity. Fixed positive coefficients rescale constants. The logarithmic statement uses conditional relative entropy in nats. For a discrete model it concerns a common outcome alphabet. For densities the laws need a suitable common reference for the log score.

**Theorem.** For $0<\pi\le1/8$, $0<g\le1/16$, $\delta>0$ and $z=M\delta$, up to positive universal constants, the minimax regret is as follows.

| Forecast discrepancy | Sharp worst constrained regret |
|---|---|
| CRPS alone | $1$ |
| CRPS and the weighted distance regression | $\min\{1,\ z^{1/4}/\pi+\sqrt z/g\}$ |
| CRPS and cutoff Brier | $\min\{1,\ \sqrt z/\pi+\sqrt z/g\}$ |
| Full relative entropy | $\min\{1,\ \sqrt{z/\pi}+\sqrt z/g\}$ |

The order-one row holds for every positive tolerance. At zero tolerance the forecast agrees with the truth almost surely on deployment inputs, so the exact optimum is available. The lower bounds already hold when the forecast has exactly the right *global* high probability. If $g=0$, uniform regret can stay bounded away from zero for all these discrepancies, even with $g_P=0$ exactly.

Thus the [square-root result for one finite premium](distance-score.md) cannot be used as a square-root result for the constrained high-target objective. In particular, the distance regression has **worse worst-case dependence** than explicitly scoring cutoff membership. These statements concern different divergences. They do not order their values for a fitted model or compare sample efficiency.

## Proof of the upper bounds

Write $W_x=\int|F_{P_x}-F_{Q_x}|$. For any 1-Lipschitz function of $Y$, the difference of expectations is at most $W_x$ by integration by parts. For the first three discrepancies $W_x\le\sqrt{2D_x}$. For relative entropy use $W_x\le2\,\mathrm{TV}(P_x,Q_x)$ and Pinsker's inequality. In every case,

$$
 \sup_a |A_P(a)-A_Q(a)|\le E_\nu W_x\le e=\sqrt{2z}.
$$

Only the regime $4e\le g$ and $z\le1$ needs a proof beyond the trivial regret bound of two. Minimize the forecast's high loss over a compact product of allowed action intervals specified below, subject to $A_Q(a)\le A_Q(b)-2e$. If infeasible, return $b$. This rule is safe by the previous inequality. Minimizing the unnormalized forecast high contribution is equivalent to minimizing it divided by any fixed positive number. It also makes sense when the forecast assigns the high event probability zero.

For the proof, mix the true constrained optimum with an ordinary optimum using fraction $4e/g$ on the ordinary optimum. Take the pointwise convex combination. Its true ordinary improvement is at least $4e$, and its true high loss is at most $V_P+8e/g$, by convexity. The combination therefore passes the tightened forecast constraint. It supplies a witness for the proof, although the procedure has no access to these two optima.

**Logarithmic score.** Use all actions. By the chain rule for relative entropy of the joint laws $\nu P,\nu Q$ after splitting on $J$, the relative entropy of their conditional joint laws given $J$ is at most $z/\pi$. In particular the forecast high probability is positive for finite divergence. By Pinsker and the loss range, high risks with each law's own normalization differ uniformly by at most $\sqrt{2z/\pi}$. Compare the forecast minimizer and the witness, paying this difference twice.

**Brier supplement.** Use all actions. For fixed $a$, the function $y\mapsto1_{y\ge0}(|y-a|-|a|)$ is continuous and 1-Lipschitz. Hence the absolute difference of the two high contributions at $x$ is bounded by

$$
                         W_x+|a(x)|\,|s_{P_x}-s_{Q_x}|.
$$

With both contributions divided by the true $\pi$, the difference of their averages is at most $(e+\sqrt z)/\pi$. Compare twice as before. This calls for no knowledge of $\pi$ in the minimization.

**Distance supplement.** The key difference is that the score can miss a large probability discrepancy near zero. For $B_R=E_R[w|Y|]$ we have
$$
 3r_Q(s_P-s_Q)=B_P-B_Q+d_P(r_Q-r_P).
$$
Since $w|Y|$ is 4-Lipschitz, $r_Q\ge m_Q/4$ and $d_P\le4$, it follows that $m_Q|s_P-s_Q|\le11\sqrt{D_d}$ pointwise. Put $\tau=z^{1/4}$. Where $m_Q\le\tau$, restrict the report to $[-2\tau,2\tau]\cap[-1,1]$. Use all actions elsewhere. On the restricted class the preceding high-loss comparison is at most
$$
                   (e+2\tau+11\sqrt z/\tau)/\pi.
$$

To make the witness admissible, replace it by zero wherever it violates the interval. This never increases $A_Q$ because $E_Q|Y-a|\ge|a|-m_Q>m_Q$. Its extra true high loss is bounded by $(\tau+e)/\pi$ since $m_P\le m_Q+W_x$. Comparing the forecast minimizer with this modified witness proves the upper rate.

The restriction is essential to this argument. Unrestricted high-only decisions can move a long distance when the forecast puts almost no probability above the cutoff. This is a proof of an information bound, with no assumption that P274 carries out the ideal optimization.

## Matching lower bounds

In each example the procedure sees the same forecast under two possible deployment laws. Specify only the deployment design. Give this design source mass $1/M$ and place the remaining source mass on an unused input with identical true and forecast laws. The source discrepancy is exactly the deployment average divided by $M$. It therefore suffices to keep the deployment average below $z$. All probabilities below are conditional on the row.

### The cost of a rare target

Take four equally likely inputs, baseline zero, $0<t\le\pi$, $0<u\le t/2$, and $0<\eta<1$. Use the upper signs for one world and the lower signs for the other. The forecast sets $u=0$.

| Input | At $+1$ | At $0$ | Remaining probability at |
|---|---:|---:|---|
| A | $t$ | $t\pm u$ | $-\eta$ |
| B | $0$ | $t\mp u$ | $-\eta$ |
| C | $0$ | $4\pi-3t$ | $-\eta$ |
| D | $0$ | $0$ | $-1$ |

The prevalence is $\pi$ in both worlds and the forecast. At D moving to $-1$ gains $1/4$ in ordinary MAE. It pays for any change from zero to an action in $[0,1]$ at A. Thus $g_P\ge1/4$ and the high optimum at A can be attained under the exact overall constraint. This optimum is zero in the first world and one in the second. The other high outcomes are all zero. For a common action at A the larger of the two regrets is at least $u/(8\pi)$, by projecting to $[0,1]$ and comparing the linear losses of slopes $\pm u$. Randomization cannot remove this bound.

At A and B the CRPS discrepancy is exactly $\eta u^2$. With CRPS alone set $t=\pi$ and $u=t/2$, then choose $\eta$ arbitrarily small. For the remaining rows of the theorem take $\eta=t^2$.

* The distance discrepancy is at most $170 t^2u^2$ at either affected input. Indeed $|B_P-B_Q|=\eta u$, $r_Q\le4t+\eta$, and $d_P(r_P-r_Q)^2\le(\eta+3r_Q)^2u^2$. Take $t=\min\{\pi,(z/170)^{1/4}\}$ and $u=t/2$.
* The Brier discrepancy including CRPS is at most $2u^2$. Use $t=\pi$ and $u=\min\{\pi/2,\sqrt{z/2}\}$.
* Relative entropy is at most the chi-squared divergence, at most $2u^2/t$ here. Use $t=\pi$ and $u=\min\{\pi/2,\sqrt{z\pi/2}\}$.

These give the respective prevalence terms. They also explain the different powers. The uncertain probability can sit almost exactly at the cutoff while a small but decisive mass is one unit away.

### The cost of an almost optimal reference

Use two equally likely inputs with baseline $-1$. At the first, assign probabilities $1/2+2g$, $1/2-2g-2\pi$ and $2\pi$ to $-1,-1/4,0$. At the second, assign $1/2+2v$ to $-1/2$ and the rest to $-1$. The forecast and first world use $v=g$. The second world uses $v=g+h$ with $0<h\le g/2$.

At the second input the best ordinary action frees exactly $v$ in population MAE. There are no high observations there. At the first input moving a distance $l\in[0,3/4]$ from $-1$ costs $2gl$ in population MAE and gains $l$ in conditional high MAE. Longer moves cost at least this linear rate. Consequently $g_P=v$ and the optimal high improvement is $v/(2g)$. Every procedure safe for the first world improves by at most $1/2$ in the second, so the regret in the second is at least $h/(2g)$.

All divergences are bounded by a universal constant times $h^2$. Only two masses at negative outcomes change, by $2h$ each, with forecast probabilities bounded below by $3/8$. For instance $D_0=2h^2$ at the second input, the distance supplement adds $h^2$, the Brier term is zero, and relative entropy is below $22h^2$ by the chi-squared bound. Set $h=\min\{g/2,\sqrt{z/22}\}$. Taking the maximum of the two lower bounds proves the sum rate up to constants.

### Exactly zero room

Let input A have probability $\pi$ and B have the remaining probability. Use $-1$ and zero as the only labels, with baseline $-1$. The first world's high probabilities are $1/2$ at A and $\pi/[2(1-\pi)]$ at B. The second lowers the first probability by $u$ and raises the second by $\pi u/(1-\pi)$. Use the second world as the forecast. Both have prevalence $\pi$ and $g_P=0$. For small positive $u$ the baseline is uniquely optimal for ordinary MAE in the second world. In the first world moving A to zero costs nothing and improves high MAE by $1/2$. The score differences tend to zero as $u\downarrow0$. Exact nonincrease is a consequential constraint at an ordinary-risk tie.

## Estimating the gain is a different question

Even at fixed positive $\pi$ and $g$, accurate approximation to $V_P$ need not give an accurate estimate of **how much the high error improves over a particular baseline**. Let A and B be equally likely. Labels are $-\eta$ and zero, with respective high probabilities $(2\pi,0)$ in the first world and $(0,2\pi)$ in the second. The common forecast uses $(\pi,\pi)$. Set $b(A)=-1$ and $b(B)=0$.

Reporting zero everywhere is feasible in both worlds for small $\eta$, has high MAE zero and leaves substantial room in ordinary risk. The best high MAE reduction is one in the first world and zero in the second. CRPS and the distance supplement tend to zero. In fact this holds for **any fixed finite bank of continuous transformed responses with fixed bounded positive weights** predicting their weighted means. Each continuous response becomes indistinguishable on the two labels. An explicit cutoff probability detects the difference. This example prevents reading a weighted-median bound, or even a small constrained regret, as a certificate of a positive gain.

## Relationship to prior work and limits

[Constrained omniprediction](https://proceedings.mlr.press/v202/hu23b.html), [robust baseline regret](https://arxiv.org/abs/1607.03842), [Neyman–Pearson classification](https://www.jmlr.org/papers/v12/rigollet11a.html), [surrogate regret transfer](https://proceedings.mlr.press/v195/bao23a.html) and [transformed kernel scores](https://arxiv.org/abs/2202.12732) are important precedents. Tightening a constraint and comparing with a convex combination are established ideas. Our proposed contribution is the **matched upper and lower orders in prevalence, attainable ordinary gain and a conditional score error under bounded covariate shift**, including the separation between constrained high regret and estimating improvement. The shift factor follows by change of measure and the unused-input construction. We do not claim a new general shift theorem. The [literature audit](competitor-audit.md) is preliminary.

This is a population information comparison with bounded labels, all input-dependent actions available, and a known error budget. It does not infer this budget from a test loss. The target risk in the experiments uses recorded labels, arbitrary units and finite model classes. Raw neural training losses include irreducible noise. Continuous outcomes are not absolutely continuous with respect to a grid forecast, so an empirical log score on split labels cannot be substituted into the theorem for continuous outcomes. Dependence, conditional shifts and estimating a reference do not disappear by applying these formulas.
