# How much uniform protection can an ordinary improvement buy?

26 December 2026 · Proposed theorem for independent review · [Design](direction-floor-plan.md) · [Earlier upward paths](rays.md)

## The question

An existing forecast can sometimes improve ordinary mean absolute error. A user also wants a guaranteed improvement on genuinely high labels. Suppose we know how the baseline misses its cutoff, and just **one number** about an auxiliary forecast, its average improvement after clipping it into the allowed range. We do not know how the auxiliary forecast and the baseline's residual depend on each other. What is the largest high-label correction we can promise without spending more than that improvement?

The following solution is for a restricted action class. It yields a closed-form transformation of a supplied prediction at inference, a matching worst-case distribution for every requested floor, and two extremal information structures. The two negative empirical screens motivated a design calculation. The result needs independent review and a priority check. The earlier anchor and the underlying ideas from conditional medians, moment duality and information design are established.

## Regression problem and unit change

Fix a cutoff $T$ and baseline $b$. Put $d=(T-b)_+$, $D=E d$, with $0<D<\infty$. Assume finite baseline MAE. Make a prediction $b+d u$ where $\rho\le u\le1$ for some fixed $0\le\rho\le1$. Above the cutoff the prediction remains unchanged. On a true high label $Y\ge T$ this removes exactly $du$ from the absolute error. Hence the reduction in conditional MAE is at least $\rho E[d\mid Y\ge T]$ provided high labels have positive probability. Strict improvement for $\rho>0$ needs positive probability of an under-threshold high label. A 5% floor does not by itself mean a 5% reduction in high MAE.

On $d>0$ write $Z=\operatorname{clip}((Y-b)/d,0,1)$. Use the probability law weighted by $d/D$, denoting expectation under it by $\mathbb E$. Values on $d=0$ have zero weight. Under this law let $\mu$ be the marginal of $Z$. For a normalized decision $v\in[0,1]$, put
$$
L(v,z)=|v-z|-z=v-2\min(v,z).
$$
The change in original MAE is exactly $D\mathbb E L(v,Z)$, including for outcomes outside the action interval. Every expectation below until the return to original units uses this weighted law. A threshold, support and baseline must be chosen without exploiting the outcome on which the action is issued.

We observe the normalized auxiliary forecast $V\in[0,1]$ when acting. The only guarantees on its joint distribution with $Z$ are the given $\mu$ and $-\mathbb E L(V,Z)\ge S$. This restricts $S\le\mathbb E Z$. Define
$$
H(x)=\Pr_\mu(Z>x),\qquad M(t)=\int_0^t H(x)\,dx,\qquad C(t)=t-2M(t).
$$
Here $M(t)=\mathbb E\min(Z,t)$ and $C(t)$ is the cost of a constant fraction. The best such action already saves $S_0=-\min_t C(t)=\int_0^1(2H(x)-1)_+\,dx$. If the promised saving is smaller, ignore $V$ and use a minimizing constant in the construction below. In that case replace $S$ by $S_0$ throughout. A joint law with an uninformative forecast attaining $S_0$ is allowed by the original lower bound.

## A sharp conversion theorem

For $0\le h\le1$ define the decreasing function
$$
A_h(x)=\min\{H(x),(2H(x)-h)_+\}.
$$
Choose $h$ so $\int_0^1 A_h(x)\,dx=S$. This is possible by continuity from $\mathbb E Z$ down to $S_0$. Nonuniqueness of $h$ changes no integral below. For every requested floor $\rho$ the minimax ordinary excess in normalized units equals
$$
\boxed{W(\rho)=\inf_{g:[0,1]\to[\rho,1]}
\ \sup_{\substack{Z\sim\mu,\ 0\le V\le1\\-\mathbb E L(V,Z)\ge S}}
\mathbb E L(g(V),Z)
=C(\rho)-\int_\rho^1 A_h(x)\,dx.} \tag{1}
$$
Use measurable actions. Even allowing independent randomization cannot improve the infimum. The ambiguity class contains all joint laws of $(V,Z)$ with these summaries. If a richer law is fixed, e.g. the conditional residual distribution in every baseline bin, (1) still gives a sufficient guarantee, but equality need not persist.

Let $a$ be the length of $\{x:H(x)>h\}$ and $c$ the length of $\{x:H(x)>h/2\}$ on $[0,1]$. Then $0\le a\le c\le1$. The optimal prediction fraction has a simple form.

| Requested floor | Use this $u$ |
|---|---|
| $\rho\le a$ | $\max\{\rho,V\}$ |
| $a<\rho<c$ | $\max\{\rho,\lambda V+(1-\lambda)c\}$ with $\lambda=(c-\rho)/(c-a)$ |
| $\rho\ge c$ | $\rho$ |

If $a=c=\rho$, either applicable choice is optimal. For a named ordinary cap $B$ in original label units require $D W(\rho)\le B-R(b)$, where $R$ is ordinary MAE. $W$ is continuous nondecreasing, and $W(0)=-S$. It is possible that no floor, including zero, meets a tighter reference cap. This is a statement about the **worst case consistent with the summaries**. Known joint data can justify other choices.

### Constructive upper bound

For $0\le\lambda\le1$, $0\le k\le1-\lambda$, set $g(v)=\max(\rho,\lambda v+k)$. Pointwise,
$$
L(g(v),z)\le\lambda L(v,z)+
\max\{-k,\ k-2(1-\lambda)z,\ \rho-(2-\lambda)z\}. \tag{2}
$$
Indeed $L(u,z)=\max(-u,u-2z)$ and $L(v,z)$ is at least each of $-v,v-2z,-z$. The three terms control $-g$, $\lambda v+k-2z$ and $\rho-2z$, respectively.

For $\rho\le a$ take $(\lambda,k)=(1,0)$. The bound becomes $-S+\rho-M(\rho)$ in expectation, which is (1) since $A_h=H$ up to $a$. For $\rho\ge c$ take $(0,\rho)$, giving $C(\rho)$. In between take $k=(1-\lambda)c$. Then $\rho=\lambda a+(1-\lambda)c$. The maximum in (2) has corners at $a,c$ and equals
$$
\rho-\lambda\min(z,a)-2(1-\lambda)\min(z,c).
$$
On $[0,a]$, $[a,c]$, $[c,1]$, the function $A_h$ equals $H$, $2H-h$ and zero, respectively, up to endpoint conventions. Thus $S=2M(c)-M(a)-(c-a)h$. Substitution gives $\rho-2M(c)+(c-\rho)h$, exactly (1). Strict and non-strict conventions at the two level sets give the same integrals. The proof uses no continuity of the labels.

### Matching adverse distribution

Put $A=A_h$ and $B_1=1-2H+A$. Both are nonnegative, $A$ is nonincreasing, $B_1$ is nondecreasing and $A+B_1\le1$. Moreover $A$ and $1-B_1=2H-A$ are survival functions on $[0,1]$ with $A\le1-B_1$. This follows from the slopes 0, 1 or 2 of $v\mapsto\min(v,(2v-h)_+)$ and the right continuity of $H$. A possible jump at zero is mass at zero. Couple variables $U\le W_1$ with these two marginal survival functions using a common uniform quantile. Set $V=U$ and, given both endpoints, take $Z=U$ or $Z=W_1$ with probability one half each. The survival of $Z$ is $H$ and
$$
-\mathbb E L(V,Z)=\mathbb E U=S.
$$
Even a decision maker told **both** endpoints has minimal expected conditional excess $-U+(\rho-W_1)_+$. Every point between the endpoints is a conditional median and a floor beyond the upper endpoint costs its overrun. Taking expectations gives $-S+\int_0^\rho B_1(x)\,dx=C(\rho)-\int_\rho^1 A(x)\,dx$. This single law witnesses the lower bound simultaneously for every floor. It rules out gains from randomization. It can be represented by a regression experiment with a constant baseline and a signal carrying the endpoints. It is a mathematical adversary, not a generative model for earthquakes.

## What if we know the value of the available information?

This section strengthens the assumption. Suppose $S$ is the **best** normalized saving in $[0,1]$ attainable from an information set $\mathcal G$. It may exceed the saving achieved by a particular $V$. For any signal define $H_{\mathcal G}(x)=\Pr(Z>x\mid\mathcal G)$ and $A(x)=\mathbb E[(2H_{\mathcal G}(x)-1)_+]$. Conditional medians clipped to $[\rho,1]$ yield the optimal ordinary change
$$
\Phi(\rho)=C(\rho)-\int_\rho^1 A(x)\,dx,\qquad S=\int_0^1 A(x)\,dx.
$$
To see this, the right derivative of conditional absolute loss is $1-2H_{\mathcal G}(x)$. Starting at $\rho$, integrate its negative part until it first reaches zero. This works for atoms and nonunique medians. Assume a regular conditional law is available, as for standard Borel data.

Necessarily $A$ is nonincreasing, $2H-A$ is nonincreasing and $(2H-1)_+\le A\le H$. The two survival functions follow from taking expectations of $(2H_{\mathcal G}-1)_+$ and $\min(2H_{\mathcal G},1)$. Conversely any right-continuous $A$ satisfying these conditions is realizable by the two-endpoint construction above, with both endpoints revealed.

Choose $z_0\in[0,1]$ so the following function integrates to $S$,
$$
A^+(x)=\max\{(2H(x)-1)_+,\ \min(H(x),z_0)\}.
$$
The same continuity argument applies, and $A^+$ obeys all feasibility conditions. The best and worst possible floor costs are
$$
C(\rho)-\int_\rho^1 A^+(x)\,dx
\ \le\ \Phi(\rho)\ \le\
C(\rho)-\int_\rho^1 A_h(x)\,dx. \tag{3}
$$
Both ends hold with equality for the respective constructed information structures **at every floor simultaneously**. For the first inequality, from left to right $A^+$ starts at the lower allowed envelope where it exceeds $z_0$, stays constant where that is feasible and finishes at the upper envelope where it is below $z_0$. Since $A$ is nonincreasing, $A-A^+$ changes sign at most once from positive to negative, allowing zeros. Equal total integrals give the ordering of all suffix integrals. For the second inequality $A_h$ begins at the upper envelope, follows $2H-h$ and finishes at zero. On the middle portion $A-(2H-h)$ is nondecreasing, so the reverse ordering holds. This also explains the two thresholds in the minimax rule.

The lower end of (3) is useful for ruling out a proposed **oracle value**. A poor auxiliary forecast alone does not upper-bound the information available from its features. Equation (1) is the robust guarantee when the achieved saving alone is available.

## Two consequences that matter for data collection

**Smooth versus rounded labels.** Suppose $C(t)$ is positive for $t>0$ and behaves like $K t^r$ near zero for $r\ge1$, $K>0$. For $S$ tending to zero the largest universally guaranteed floor at zero ordinary cost is of order $(S/K)^{1/r}$. Necessity follows from $C(\rho)\le\int_\rho^1 A_h\le S$. For sufficiency mix the supplied $V$ and a constant $t$ equally when $C(t)\le S$. The mean cost is nonpositive by convexity and the floor is $t/2$. A quadratic price occurs for $H(0)=1/2$ with positive finite right density at zero. A mass of ties or systematic overprediction can give $H(0)<1/2$ and a linear price. A density approximation at rounded catalogue labels can therefore give the wrong order.

For an explicit sharp case let $H(x)=1/2-Kx$ for $0\le x<1$, $H(1)=0$, $0<K\le1/4$. Then $C(t)=K t^2$. With $0<S\le K$, write $v=\sqrt{S/K}$. Here $A_h(x)=2K(v-x)_+$ with $h=1-2Kv$ and $A^+(x)=S$ for $x<1$. The guaranteed floor is $v/2$ and the most favorable oracle floor solves $K\rho^2=(1-\rho)S$. Their ratio approaches two as $S$ tends to zero, although the initial error distribution and unrestricted-within-the-interval oracle saving are identical.

**What is distribution-free?** The individual high-label protection follows by algebra even if the labels change. The ordinary guarantee requires the promised summaries to hold for the target population. At a fixed finite archive the identities hold for exact summaries of that archive. They do not turn an empirical improvement into a guarantee on a future population. A chosen floor may lower high MAE while increasing false positives. Early-warning operation requires separate evaluation.

## How to make the bound usable with finite samples

A direct, conservative option uses a frozen auxiliary forecast and iid **groups**. For group sums write $D_g=\sum_i d_i$, $J_g=\sum_i d_i L(V_i,Z_i)$ and $M_g(t)=\sum_i d_i\min(t,Z_i)$. Suppose $D_g\le B_0$ almost surely for a known finite bound. Work with expectations of sums throughout. Division by a positive expected recording count converts the result to original per-record units. For $\rho=\lambda a+(1-\lambda)c$, $0\le a\le c\le1$, the rule $u=\max\{\rho,\lambda V+(1-\lambda)c\}$ satisfies
$$
E\sum_i d_i L(u_i,Z_i)\le
\lambda E J_g+\rho E D_g-\lambda E M_g(a)-2(1-\lambda)E M_g(c).
$$
This includes the edge cases $\lambda=0,1$ with $c=\rho$ or $a=\rho$ respectively. It follows from (2). Supply simultaneous upper limits on $E J_g,E D_g$ and a lower band for $E M_g(t)$ over $t\in[0,1]$. Every triple that clears the upper bound is valid on that event, including a triple picked after observing those limits. No estimation of the conditional high-label law is needed for the sign of the pointwise protection.

One construction uses two Hoeffding bounds with ranges $2B_0$ and $B_0$ and a separate simultaneous CDF band. Choose, independently inside each group, a single index with probabilities $d_i/B_0$, using a dummy value zero for any unused probability. The resulting $Z^*$ values are iid across groups and $E M_g(t)=B_0\int_0^t\Pr(Z^*>x)\,dx$. A two-sided Dvoretzky–Kiefer–Wolfowitz band with radius $\sqrt{\log(2/\delta)/(2n)}$ gives the required lower band after integration. Split the confidence error across the three bounds. This illustrative sampling method discards information. A stronger practical control is to fit the converter on one design sample and directly test its paired ordinary loss on fresh groups. Large groups, uncertain caps, unknown shifts, reuse across directions and the size of the **relative** high gain still matter.

## What is and is not claimed

* The sharp statement is for an interval-restricted auxiliary forecast, one fixed marginal residual law and one scalar lower bound. The normalized law discards inputs with $b\ge T$. Different decisions, richer conditioning or additional summaries can change the optimum. If several references impose a tighter ordinary cap, account for the gap explicitly. Comparing the high gain with another reference also requires its high risk or a separate bound.
* The theorem does not say that a trained model has the required ordinary saving, that a prescribed floor is useful for every application, or that all five earthquake catalogues meet it. It supplies a falsifiable requirement before a new training round.
* Pointwise upward protection was already in this project's [initial method](method.md) and [paths](rays.md). The priority question is the **simultaneous sharp frontier with just the marginal and the ordinary saving, and a single explicit converter attaining its worst side without knowing the pairing**. Conditional quantiles, common-quantile coupling, comparison of information and robust moment arguments themselves are familiar. See the [literature audit](direction-prior.md) and [numerical checks](direction-floor-results.md).
