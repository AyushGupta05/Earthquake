# P66. Does high-event station connectivity identify where a specialist is affordable?

20 December 2026 at 23:08 UTC. Entirely exploratory. I have seen all 15 archived P58 comparisons including the three failures on CWA against ordinary squared-residual boosting. That competitor is a result of this project. It beats the historical mixture on high labels in Taiwan at a large cost in mean error relative to the equal pool. It is not an original primary reference.

I computed exact post-hoc sublevel intervals for a common scalar interpolation between the P58 endpoints. At CWA 1 s, mean versus pool requires at most 0.42552, high versus ordinary needs more than 0.56292, so a single constant cannot solve the four-way comparison there. I inspected additive upward corrections using the pooled high probability and a grid of extra P43 site coefficients. The latter gave an approximately feasible weight around 0.7 paired with an extra site unit. A training-only diagonal approximation to the proposed connectivity was about .84 on CWA, .33 on GEOFON, .22 in Chile, .09 in Italy and .02 on STEAD. The two-copy interpretation and choice of scaling below are heavily informed by this information. The California errors are still unknown. Do not change any earlier selection.

## Fixed comparison

Use the P58 panel, with weights w normalized to mean one. Restrict to high labels without re-normalizing. Let X be the event by site table of weight, adding observations at the same station-family within an event. Let m be row sums, d column sums. Estimate how much an unobserved station bias can be learned by removing a separate unrestricted mean from each event,

    L = diag(d) − Xᵀ diag(1/m) X
    b_j = 1 − [(I + L)⁻¹]jj.

Let c be the **all-record** site-weighted average of b under the same training panel. Use zero for absent evidence. The main proposed P66 output is

    u + max(g,c²) (v − u) + c a,

where u,v,g are the P58 endpoints and common fraction, a is its full P43 station shift before the quarter scaling. The same extra shift is added to both endpoints. At application time only a known station key, static data and the one waveform prefix may be used. No batch statistics or event grouping. This is a hypothesis about when the extra room from site corrections can offset a stronger specialist. No MAE bound follows. The network model and graph variance reduction use standard techniques.

Include the diagonal approximation, a local b, an independent union of the two weights, a single c, half and double the prior precision, the full extra site change, the c part alone and the specialist part alone. Compare to P58 and a version protecting its reference decision at T. Apply the original 15-cell ledger versus mix and all three additional comparators, the strictly truncated versions, the automatic Chile trigger, retraining and the P60/P63 independent panels. Use the untouched pooled forecast to fill unsupported Italian P63 folds. For strict comparisons refit ordinary from the earlier saved settings and training inputs. Validate reproduction on the historical archive. Also fit ordinary inside the independent calibration when possible. Carry forward individual event, station and sequence uncertainty and harm checks. Do not interpret a fourth-comparator win as a requirement of the user's original criterion.
