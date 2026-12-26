# P65. Exact minimum depth

20 December 2026 at 23:02 UTC. I have run P64 and seen a few lines from its design and test files. I found schedules with depth exactly d in small reverse searches. An odd-even reversal of d tokens closes the upper-bound gap for all non-powers of two. The reversal is classical. Use the token encounters as the schedule of gate **indices** without permuting any actual scores. Use recursive bisection as before at powers of two. Check the exact bound, the triple criterion and held-out invariants. Test the lower bound independently by enumerating perfect matchings of the remaining cover graph at small widths. Evaluate with the same scoring procedure as P64. Keep the P64 outputs unchanged. No California errors have been inspected.

This is about the universal gate model. It says nothing about an optimum for a particular law or already ordered input. The schedule is not used to select a point prediction for the main comparisons.
