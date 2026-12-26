# What station agreement can prove

[Design](protocol-43.md) · [Implementation](../experiments/site_diffusion.py) · [Audit](../experiments/site_audit.py) · [Direction](local-direction.md)

A group of sensors observing one earthquake shares the same catalogue label. That permits one unusual type of learning signal. If we can shrink disagreements without moving the group's centre, then the sum of convex errors can fall for **any** common label. The practical question is how much a single station can imitate this operation at the next earthquake.

## A privileged training target

Write \(p_i\) for one forecast, \(w_i>0\) for its weight, \(I\) for its event and \(W=\sum_{i\in I}w_i\). Define
\[
  d_i=\frac{1}{W}\sum_{j\in I} w_j\,\mathrm{clip}(p_j-p_i,-c,c).
\]
The experiment uses \(c=.35\). Set \(h_{ij}=\min(1,c/|p_j-p_i|)\) with 1 at a tie. For \(0\le s\le1\), write \(p_i+sd_i=\sum_j A_{ij}p_j\). Off-diagonal entries are \(s w_j h_{ij}/W\) and the row remainder goes to the diagonal. Entries are nonnegative. Since \(w_i A_{ij}=w_j A_{ji}\), the weights are stationary. For any convex \(\ell_y\) Jensen's inequality gives
\[
 \sum_i w_i\ell_y(p_i+sd_i)\le\sum_i w_i\ell_y(p_i).
\]
This is an event-level statement. Individual stations can lose. It applies to absolute error, square loss and excess above any error level. Every mixture of event weights preserves it. Sorted prefix sums evaluate the targets without a dense matrix.

In the experiment we estimate these targets from a training panel alone. For a station and instrument family, predict \(\hat d = \sum_i w_i d_i/(30+\sum_i w_i)\), using weights normalized to mean one. Unseen keys return zero. The absolute label residual clipped at .35 **with its sign retained** is the supervised alternative. The target computed using simultaneous peers at test time is only an upper-control experiment. Its inference conditions violate this project's one-station requirement.

## Exact price of replacing agreement by a single-station forecast

For equally weighted rows in a particular event, let \(a\) be the vector after any correction, \(p\) the initial forecasts, and \(S_k(u)\) the sum of the largest k entries of u, allowing zero entries. The largest possible excess over any common label is
\[
 \sup_y\sum_i (|a_i-y|-|p_i-y|)
   =2\max_{0\le k\le n}\{S_k(a)-S_k(p)\} - (S_n(a)-S_n(p)).
\]
To see this, write each absolute error as \(2(u_i-y)_+ - u_i+y\). The sum of positive parts is \(\max_k\{S_k(u)-ky\}\). The difference of two maxima never exceeds the largest same-index difference. For a maximizing k choose y so that k is optimal for p, between its adjacent order statistics with exterior intervals at 0 and n. This gives the reverse inequality.

The result is the \(L_1\) distance from a to the convex hull of permutations of p. Indeed distance to a compact convex set equals the maximum over \(\|z\|_\infty\le1\) of the linear score \(z^\top a\) minus its support function. By rearrangement sort z in the order of a. The support function uses the same rank order on p. The resulting linear maximum over sorted scores in \([-1,1]\) occurs at a step, +1 for the first k and −1 thereafter. This gives exactly the formula above. In particular, translation of the centre accounts for at least \(|\sum_i(a_i-p_i)|\), from the extreme k values. Zero excess requires both the same centre and majorization. A singleton must stay unchanged. See [Approximate Majorization](https://arxiv.org/abs/1706.05264) and [Wasserstein projections in convex order](https://arxiv.org/abs/2208.10635) for related geometry.

## How much survived?

The table isolates a quarter of the correction applied to the archive pool with no other adjustments. Numbers are record-weighted changes in MAE within a cell, then averaged equally over the three deadlines. The final two columns are the excess bound and its translation component per record, computed before averaging across events. Unknown keys refer to the station plus instrument family missing from that fold's training panel.

| Catalogue | Unknown keys | Live peers, privileged | One station, observed | Worst shared labels | Translation |
|---|---:|---:|---:|---:|---:|
| GEOFON | 0.32% | −0.021139 | −0.001350 | 0.002478 | 0.002050 |
| Northern Chile | 0.00% | −0.016642 | −0.000010 | 0.000208 | 0.000134 |
| INSTANCE | 4.06% | −0.018805 | −0.000096 | 0.000502 | 0.000367 |
| STEAD | 2.46% | −0.009035 | −0.000013 | 0.000232 | 0.000183 |
| CWA | 0.04% | −0.025291 | −0.000209 | 0.000831 | 0.000751 |

The shared-label upper bound was zero to numerical tolerance in the privileged check. The one-station estimates lost this guarantee and retained a small part of the benefit. Centre drift explains much of the gap. A station that is systematically low relative to its peers need not be low relative to the catalogue. Direct calibration from historical labels is a strong control, as in [the British Columbia station study](https://link.springer.com/article/10.1007/s10950-024-10216-5). No novelty claim rests on estimating station offsets.

All tables can be rebuilt from the five files with names like [site_instance_events.csv](../results/site_instance_events.csv) and [site_instance_fit.csv](../results/site_instance_fit.csv). Restrict the first to archive, P43, all rows. The mixed correction after the P42 step and final rounding is a different intervention.
