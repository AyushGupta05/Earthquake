# P239. A sharp finite-dimensional problem for every specified norm

22 December 2026 at 08:14 UTC. Work on [P238](protocol-238.md) suggests there is no improvement from ordered weighting without a further restriction. The general upper bound and the sum of the worst k are in [P237](regret-repair.md). This question asks for a characterization of the best uniform bound for any fixed norm N, including fixed dimension. It uses no real outcomes.

For nonnegative u and v let each signed $s_i$ lie between 0 and $v_i-u_i$, with either endpoint the larger one. My conjecture is that the worst price of restoring order is exactly
\[
 \sup_{0<t<1,\,u,v,s}
 \min\!\left\{\frac{N(u+(1-t)s)}{N(u)},\frac{N(v-ts)}{N(v)}\right\}.
\]
Exclude zero denominators. This is suggested by the two inequalities of P237. Check whether all the required near-affine costs can be attained simultaneously for arbitrary fixed quantile and allowed normalization, two schedules with tiny differences, and a small number of labels per law. One possible construction places tiny slopes on long intervals beyond the active labels. Investigate whether only one high threshold is needed, how to solve for a polyhedral norm, and special consequences in three coordinates. Check sharpness examples by solving the actual price problems separately.
