# P176. A bound for using all other groups with an unknown moment

21 December 2026, 21:04 UTC. Information as in [P175](protocol-175.md). Consider an alternative to the predictable rule of [P170](protocol-170.md) with no random permutation needed. Retain independent groups, even when their distributions, variance matrices and support differ. All quantities here are in units of a common envelope a.

## Estimator

With $Y_i,H_i$ of norm at most one and $X_i=Y_i-H_i$, write $D=\sum X_i$, $S=\sum \|Y_i\|^2$, $B=\sum\|H_i\|^2$. The subscript $-i$ means leave out i. Set $0<\eta\le1$, $h_0=\log(2048/\eta)$, $h(v)=h_0+\log(1+v)$, and $g(v)=h_0+2\log(1+v)$. Use the largest nonnegative solution $U=U(s)$ to $U-\sqrt{2U g(U)}=s$, without a count cap. Put $r(s)=\sqrt{2U h(U)}+2h(U)/3$. At i define
$$
 w_i=\left[\max\left(\frac{\|D_{-i}\|-r(s)-2}{\sqrt U},\frac{B-U-2}{U}\right)\right]_0^1,\qquad s=S_{-i}.
$$
The deterministic model moment B includes i. Return $n^{-1}\sum(H_i+w_i X_i)$.

1. Derive a variance inequality for any shares determined by all the other observations. Seek a bound by the second moment of each share plus a sum of its conditional variances as each of the other observations varies in turn. Explain whether removing the covariance contribution can fail. Compare to the [product rule](protocol-175.md).
2. For this rule seek the same simultaneous $\eta/(1+m)$ covariance guarantee and leading wrong-model constant two as in P170, with $m=\sum E\|Y_i\|^2$. A proof needs to control both variability of the shares and their movement in the presence of large errors in the supplied means. Examine the contribution from deleting one term even when the sum D is zero. Test whether a maximum with a second smooth weight can improve the conservative finite-sample behavior while retaining a guarantee.
3. Check repeated and missing high labels, finite laws, sensitivity to the model moment term, nonidentical means and covariance matrices. Test settings where the assumed and real high occurrence rates are different.

The proposal targets covariance of the estimates before selecting the best forecast. The question of decision performance is separate.
