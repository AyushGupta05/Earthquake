# P163. A movement limit estimated from the current assignment

21 December 2026, 19:28 UTC. In addition to [P162](protocol-162.md) I have seen the P161 GEOFON and P155 STEAD summaries. No P160 summary or P162 implementation yet.

P162 uses the number of observed high cases and a worst-case scale for the gain. I propose to let the limit for each state depend on the **observed variation of the actual gains in that state**. This also makes sense for a dense collection of outputs with relatively small or very predictable changes. We need a guarantee even when the trajectories are badly misspecified. Keep the same random-origin and constrained adjustment as P162.

For a fixed vector statistic G with norm bounded by a, consider either of two variance scales. For the raw second moment use $S=\sum \|G_i/a\|^2$ and $b=1$. For the centered option use $S=n/(n-1)\sum\|(G_i-\bar G)/a\|^2$ and $b=2n/\lfloor n/2\rfloor$. Let $m=E S$ under the iid data law. Write $h(u)=\log\min(1+u,L)$. In each state use the largest u in $[0,n]$ satisfying $u-2\sqrt{b u h(u)}\le S$. Its radius is

$$
\frac{a}{n}\left(\sqrt{2u h(u)}+\frac43 h(u)\right).
$$

Study a dimension-free upper bound under the null with an additive allowance of order $a^2(1+m/L)/n^2$ above a multiple of the full trajectory risk. Under arbitrary iid alternatives seek the matching sharp constant two for the worst risk, at every growing effective scale $\min(m,L)$. For the centered case the alternative class must use an upper bound on variance. Matching its exact value at every alternative would supply information that the lower bound must respect. Show finite bounds directly, including the U-statistic concentration, any heterogeneity in the radii and limitations when the common envelope is loose. Check both versions on the P162 signed example. Avoid silently carrying a guarantee over to scaled-down empirical versions or an assignment with correlated recipients.
