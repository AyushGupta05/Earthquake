# P222. Simultaneous price experiment on known populations

22 December 2026 at 03:09 UTC. Test the [P221](protocol-221.md) proposal. Use synthetic finite populations so the population game can be evaluated exactly. Compare one learned rule with the exact population rule, a finite rule estimated on the sampled rows, a fixed center or reference and a simple smoothing or coarsening control.

1. Construct an example with the frequencies from P218, embedded in a two-class problem with positive class masses. Establish the worst population guarantee of all empirical optima at one price, allowing any extension to absent types. Check the bound and growing sequences numerically.
2. Include fixed populations, ties, zero gaps, shifted references and sloping nontrivial CDF bands where the empirical rule is a strong alternative. On small tables check the joint monotone best response against an independent optimizer. Verify the defect bound for arbitrary ordered atoms as well as fitted ones. Include cases where an invalid assumption would change the calculation.
3. Check the entire normalized weighted path using all breaks where feasible, otherwise describe exactly which prices were checked. Report excess loss, failures and the effect of sample size. Keep statements about the population model separate from performance under actual earthquake labels.
