# Frozen numerical study • 27 December 2026

This is a theory study of training with hidden correspondences. The hypothesis is that two mechanisms hiding equally many links, even with the same local assignment probabilities, can allow opposite conclusions about a protected tail objective. The result concerns optimal decisions under specified laws. The historical earthquake comparisons motivated the question and supply no confirmatory observations.

**Timing and scope.** The design follows exploratory normal calculations, including a search for two operating points. The choices below are fixed before generating the finite hidden-link trials. The analytic examples are constructions. There is no claim that random real-world tasks were sampled. CPU only. Use no real training records, held-out catalogues, waveforms or paid compute.

## Two matched designs

Each of four blocks has an odd number m of records. Draw u,v independently and uniformly modulo m. In Global the cyclic shifts are (u,v,u+v,u+2v). In Split they are (u,u,v,v). The stored order of each right list is shifted relative to the left. Each shift applies to the synchronization signal and the learning task together. The shift laws have the same support size m², identical one-link probabilities and the same within-block assignment laws. Some two-block probabilities differ. The general theorem will use polynomial interpolation to match any fixed number of assignments.

Each left anchor A is a fair sign and the product of its two aligned signs has mean sqrt(log(m)/m). Independently each aligned task sample has a fair sign X and a binary category H. Write ε=0.5/sqrt(4m) and let θ be an unknown common sign. Training draws from stratum C=1. The conditional chance of H=1 is [1+ε(θX−a)]/2. Responses are uniform on [0,0.1] or [0.9,1] given H=0 or H=1 respectively. Integrate the within-category uniform draw exactly. At deployment C=1 has probability D. Outside that stratum X=0 and H has the sign-independent probability making the marginal tail probability exactly p=0.01. The tail is Y≥0.5.

| Operating point | D | a | Limit prediction |
|---|---:|---:|---|
| Selective | 0.018 | 0.70 | Global alone feasible |
| Broad | 0.0025 | 0.24 | Split alone feasible |

For each θ the two requirements are no increase in overall MAE and at least 5% lower tail MAE relative to the pooled conditional median given C. Average risk includes training randomness. The fair-sign posterior and sign symmetry allow exact minimax comparisons with randomized decisions.

## Checks and outputs

1. Certify the strict limiting inequalities with rational bounds. If any sign or model premise fails, retract the claimed example. Do not move an operating point. Compare expected block access, optimal sign accuracy and the average posterior sign in the best fraction of decisions required by the tail target.
2. Compute the finite posterior by marginalizing **every** possible shift pair in each design. No learned estimator, tuned threshold or validation selection. Matched controls are no linked task data and all task data linked. Report optimal sign accuracy and the same upper-fraction statistic. Report the oracle subset size distribution based on the true shifts and anchor evidence, and audit a feasible partial alignment rule using a penalty (log m)^(1/4) per block. Treat these subset diagnostics as descriptive.
3. In each finite panel solve the actual two-constraint problem. Use the supremum over 0≤t≤1 of the Bayes minimum of (1−t)(overall−baseline)/(Dε) + t(tail−0.95 baseline_tail). Negative gives strict feasibility and positive gives infeasibility. Use simultaneous 95% Dvoretzky–Kiefer–Wolfowitz bands for the CDF of the posterior absolute mean across all 2 × 4 × 4 panels, including the controls in the multiplicity budget. Propagate the bands through the optimization in both directions. Report unresolved intervals honestly. Call a finite reversal only if **both** opposite pairs of strict signs are resolved at the same m. Otherwise report the boundary of the evidence, even if the asymptotic construction works.
4. Cross-check posterior and alignment code against direct enumeration on small problems, verify symmetry, loss integrals, numerical optimization and exact local assignment matching. Validate the boundary cases where the statistical reduction should fail. Use dedicated test streams. Reject or repair implementation errors and retain an audit trail. No result-dependent changes of design or sample size.

## Fixed resources and stopping rules

| m | Independent trials per operating point |
|---:|---:|
| 31 | 65,536 |
| 127 | 65,536 |
| 509 | 65,536 |
| 2039 | 32,768 |

Use NumPy PCG64, SeedSequence entropy [20261227, m, j], j=0 for Selective and j=1 for Broad. Use batches of 128. Reuse the same independent trials across the four panels within an operating point. Invariance allows simulation with θ=+1 and zero shifts for the posterior magnitude and the alignment diagnostics, with shift-equivariant tie handling or explicit documentation of any departures for ties. The hidden laws are integrated with uniform prior weights in the inference code. Aggregate output only.

Run one complete pass. If compute fails, keep completed sizes and explicitly label omissions. No benchmark expansion to rescue a negative. Fix demonstrable bugs under the same protocol. A candidate theory paper requires a checked two-way statistical reduction, a verified strict reversal and an explicit comparison with the closest prior results. Drop any part that is equivalent to past work. A practical method claim additionally requires independent real evidence and is outside this study.
