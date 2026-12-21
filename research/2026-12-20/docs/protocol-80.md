# P80. Match the statistical cost of changing a high-label forecast

21 December 2026 at 02:12 UTC. The first four three-network P79 tests passed against the historical free reference but missed five cells against their own pooled median in Italy and Chile. The price premium was often high in those two sets. I have seen the initial 15-network P79 outcomes through Italy and the GEOFON pilot. No P69 Taiwan, independent Chile, corrected California or forward scores have been examined. P80 changes the interval where fitting is permitted. It does not replace previous registrations.

Use the same endpoints a, v and prior b from P79. For any subset S define the following calibration quantities.
\[
 D_{g,s}(S)=\sum_{i\in S\ \text{in sequence }g,\text{order }s}w_i|a_i-v_i|,\qquad
 B(S)=\frac{\|D_+(S)\|_2+\|D_-(S)\|_2}{\sum_{g,s}D_{g,s}(S)} .
\]
This is the empirical complexity bound from the [representation note](interval-rule.md), per unit of available movement. For the full panel U and the high labels H choose \(\rho=\min(1,B(U)/B(H))\). When H or U has zero movement take zero. With this radius, the high-label bound for the shrunk class, normalized by the original high-label movement, is no larger than the full panel's original bound. This is a complexity budget on these data, not a high-probability guarantee for selected fits. Earthquake sequences are the units.

Replace a and v by \(b+\rho(a-b), b+\rho(v-b)\) both on the panel and when scoring. Refit the same two-orientation rules over these narrower intervals. Keep the same prior fraction relative to the transformed endpoints, P79 weights and prior penalty. Take the midpoint of the two optimal predictions as in P79. Save the radius and a working rule for issuing predictions without labels. A fixed radius and prior fraction apply to every case in a fold and deadline. If support vanishes use the prior. The case \(\rho=1\) is P79.

Compare direct fitting on the narrower intervals with shrinking a completed P79 rule, the same narrow fit at fixed radii 0.1, 0.25, 0.5, squared and square-root radii, using individual records as independent units, equally priced labels, using the fitted constant fraction, and changing the prior to the original compact estimate. Also include the original P78 and P79 forecasts as controls, and keep a fully deployable extreme fit as an alternative to the midpoint. Test the ordinary five strict replays, three-network replays, disjoint pilots and corrected California without changes of parameters. A result driven mainly by the simple prior, or requiring unreasonably low movement to achieve a nominal pass, should be described that way. The primary performance question remains the comparison with mix, with pooled, specialist and matched alternatives reported separately.
