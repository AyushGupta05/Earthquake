# Which earthquakes are counted?

[Scale rule](scale.md) · [Earlier exposure model](exposure-policy.md) · [Algorithm plan](protocol-97.md) · [Solver](../experiments/scale_coverage.py) · [Independent linear programs](../tests/test_scale_coverage.py)

Seven out of ten stations measuring the same earthquake can improve while the many earthquakes seen at only one station get worse. A correction that protects each magnitude interval can still shift the error toward earthquakes with sparse coverage. Here is a way to optimize for both sources of uncertainty jointly.

## The objective

Keep the P94 one-sided correction, maximum disagreement, knots, Lipschitz requirement and label-replacement model. Each calibration row has a **known** design weight and belongs to an event represented by n records. A positive multiplier \(q(n)\) decreases weakly with n while total event weight \(nq(n)\) increases weakly. This admits equal influence per record, equal influence per event and an infinite family of intermediate rules. No count is required at prediction time.

For each interval require its worst expected change under replacement to be nonpositive after multiplying each design weight by **any** admissible q. These are closed local checks. By the [scale theorem](scale.md#2-what-does-protecting-each-interval-buy), they protect the joint family of multiplier, scale and upper-label price changes on the calibration data. By the greedy argument, once we can find the largest locally feasible coefficient under a supplied upper bound, the global greatest solution follows. This condition does not require labels in an event to be identical. If a subgroup redefines the size of an event, those new counts are a different weighting rule.

## A finite search without enumerating the profiles

Let \(n_1<\cdots<n_d\) be sizes among active records of a cell. Missing sizes may be interpolated, and overall normalization is immaterial for a sign. Put \(q(n_1)=1\). The next multiplier is between \(\rho_j q(n_j)\) and \(q(n_j)\), with \(\rho_j=n_j/n_{j+1}\). Let \(g_j(b)\) be the sum of charges from size \(n_j\) at offset b, with design weights but before these new multipliers. The earlier support recurrence is
\[
 V_d=g_d,\qquad V_j=g_j+\max(V_{j+1},\rho_j V_{j+1}).
\]
Thus \(V_1\) is the maximum total charge. A maximizing vertex chooses the upper ratio for a positive suffix and the lower ratio otherwise. The choice is deterministic at zero.

**Why two measurements can miss a violation.** At sizes 1, 2 and 4 take charges −2, +5 and −3. Equal record weights give zero. Equal event weights give −.25. The intermediate profile (1,1,.5) gives **+1.5**. These values occur with three unit moves, two correct and one incorrect, design weights 2, 5, 3 and no replacement charge. They can scale linearly with the permissible move. Then every positive common step is disallowed in the robust problem, even though both endpoints accept the full step.

**Algorithm.** Begin at the largest permitted b. Stop if the support is nonpositive. Otherwise take the violating multiplier profile just found. Hold it fixed and perform the ordinary three-hinge sweep of P94 with the new row weights to find the **last** feasible offset no greater than b. Replace b with that answer and recheck the support. Each update excludes an upper portion containing no feasible point for the whole family. This argument does not assume a convex set of permissible offsets. A previous witness can become violated again at a much smaller coefficient. The method keeps checking all of them implicitly.

**Proposition.** For N active records the number of support queries in exact arithmetic is \(O((N+1)(d+1))\), despite the \(2^{d-1}\) vertices. The last feasible coefficient is returned.

**Proof.** There are at most 3N distinct slope breakpoints of the individual contributions. Between adjacent breakpoints all \(g_j\) are affine. On this interval every \(V_j\) is convex by backward induction because both multipliers are positive. In particular the set where each suffix is nonpositive is an interval, possibly empty or a point. For the deterministic tie convention, each suffix can change its chosen ratio at most twice, counting the two sides of an isolated equality. Across d−1 decisions there are at most \(2(d-1)\) distinct interior switch locations. Split at all of them. The selected vertex is fixed on each open subinterval. Also count the switch points individually to allow simultaneous ties.

On such a subinterval the support equals the chosen vertex's affine cost. After rejecting one offset there, a subsequent smaller offset in the same subinterval cannot also be rejected there. If a smaller offset satisfies this vertex then further decreases within the segment keep it satisfied, by affinity. If none does, the update leaves the subinterval. Each isolated switch or original breakpoint is visited at most once because rejected iterates strictly decrease. Hence there are at most \(4d-3\) rejections per open affine interval plus the original breakpoints and endpoints. The zero action is always available. The invariant on excluded values gives optimality. ∎

One support calculation costs \(O(N+d)\) once sizes are indexed. A fresh hinge sweep costs \(O(N\log(N+1))\). The conservative complexity bound multiplies these per-query costs by the query bound. This is a specialized separation method for a scalar feasible set with holes. The basic recurrence and use of violated constraints predate this experiment.

## Verification

In finite precision a small absolute residual is rechecked against a second support function which subtracts \(2\cdot10^{-11}\) times the available width of each active record before applying the size multipliers. This controls an apparent pass caused by normalizing the first size to one. The iteration guard covers both support envelopes. A step that fails to shrink a violating interval is an error.

The tests enumerate all extreme profiles for small panels and solve an independent scalar linear program between every pair of possible kinks, working downward until one succeeds. They check 55 random cases with several sensitivity and replacement settings, a disconnected feasible set, the endpoint counterexample, empty cells and invalid counts. They also check that the result cannot exceed the endpoint-only fit and that a row-only run matches the original solver. This verifies the implementation on the test cases. The mathematical argument is a separate claim.
