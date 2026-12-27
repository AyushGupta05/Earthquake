# Simulating linked samples from partially matched files

[Companion paper](paper/finite-links.pdf) · [Frozen follow-up](PROTOCOL.md) · [Original study](../README.md)

The exact reduction concerns the worst task family with unknown marginals. Anchor-only permutations suffice, but forcing the output anchor law can raise the optimum. The forward rate to a random count of linked samples allows arbitrary partial matches. The two-way rate requires fully matched source lists. Neither rate is an exact finite TV value.

## What the numbers mean

* [Replacement](results/replacement.csv) gives deterministic brackets for ideal masks. Opposite strict pairs occur at 4/4 sizes. The [original decisions](../results/verdict.csv) certify the reversal at 0/4. Broad Global changes from feasible to infeasible under replacement at all four sizes.
* [Distances](results/distances.csv) reports the two directions for all 16 panels. [Transfer](results/transfer.csv) certifies only the four Broad Split passes. Twelve intervals contain zero. Floating safeguards are distinct from the rational replacement certificates.
* [Secondary check](results/secondary.csv) reuses the same eight samples. Seven exploratory threshold crossings cannot change the original verdicts. The paper gives the derivations, error bounds and limitations.

## Reproduce

Keep the parent directory intact. Use the [parent dependencies](../requirements.txt) and run the two test suites separately. From the parent directory use its simulation instructions to recreate work/trials if needed. The trial arrays are excluded. The audit checks all eight original digests and stops on any mismatch. Use a fresh output directory.

~~~sh
shasum -a 256 -c SHA256SUMS
python -B -W error -m unittest discover -s src
cd finite
shasum -a 256 -c SHA256SUMS
python -B -W error -m unittest discover -s src
python -B -W error src/enclose.py ../work/finite
python -B -I -W error src/crosscheck.py ../work/finite/replacement.csv
python -B -W error src/audit.py ../work/trials ../work/finite
for t in replacement distances transfer secondary
do
    cmp "results/$t.csv" "../work/finite/$t.csv" || exit 1
done
~~~

Byte comparison targets the original environment. Floating results can vary by platform. To rebuild the PDF run Tectonic on main.tex inside paper. No new seeds, operating points, training sweeps or earthquake inputs are needed.

## Use the kernels

In [directional.py](src/directional.py), best enumerates size-k matchings for small posterior matrices, potentially factorial work. For a finite anchor law compute the sum of these minima across blocks for each anchor and joint count vector. Couple anchors to vectors by minimizing this cost subject to both laws. Draw one vector given the anchor, then call partial in each block with fresh independent shuffle randomness. Never expose routing or identifiers.

For ideal count laws use transport(m, source, p, target, q) with rows of count vectors and probability vectors. Divide each positive joint-plan row by its source mass to sample the whole target vector conditionally. Ignore zero rows. Call convert on each File using that vector. Solve again with the two laws exchanged for the reverse cost. The LP is floating point for ordinary finite examples, without a guarantee for tiny masses. Multiply coefficients by sqrt(L/m) to get rates up to constants.

[shuffled.py](src/shuffled.py) provides the two-draw training_files rule for full sources. Its diagnostic uses a doubly stochastic posterior. Its older count_costs reports root-count transport and positive parts. Use directional.py for the asymmetric surplus price. [Tests](src/test_directional.py) check the anchor counterexample by fractions, all count pairs through six rows against enumeration, endpoint conservation, partial links, ties, zero masses and joint dependence.

This work is a research draft. AI-assisted internal checks do not replace independent review. There is no new earthquake prediction result.
