# When can uncertain record links be treated as missing training data?

[Read the 25-page paper](paper/uncertain-links.pdf) · [Novelty and priority review](NOVELTY.md) · [Numerical study](EXPERIMENT.md) · [Verification](CHECKS.md)

**Research draft, 27 December 2026.** The theory merits independent mathematical review. The original earthquake goal remains unmet. No new earthquake records or held-out data entered this work.

Imagine knowing half the links between two files. That could mean receiving every link in half the files, or half the links in every file. Both designs can provide the same average information. Throwing away uncertain files works well in the first case and can lose useful training information in the second. Keeping individual rows changes the answer.

[Finite companion, proofs and replay](finite/README.md) · [Companion PDF](finite/paper/finite-links.pdf)

**Follow-up on learning from sampled links.** [What should a matched file remember?](finite/paper/posterior-draws.pdf) studies the number of independent linkage draws needed by a learner. A suitably chosen binary field comes within one draw of direct access for the specified tolerance, yet can leave a permanent accuracy gap. The [separate supplement](finite/paper/simulation-supplement.pdf) considers replacing training files for unspecified future decisions. [Related work and limits](finite/RELATED.md) · [Reproduce the comparisons](finite/README.md)

**Learning without recovering the links.** The [focused article](finite/paper/pooling.pdf) asks how many candidate assignments a classifier needs when no link is certain. [Use the weighted learner](finite/REPRODUCE.md) · [See both public-data comparisons](finite/VALIDATION_RESULTS.md) · [Check what overlaps with prior work](finite/RELATED.md). The studies use randomized linkage or validation assignments on public records. No earthquake endpoint was reopened.

## Claims and evidence

| Question | Main result | Where to check |
|---|---|---|
| How much can whole-block selection cost? | Matching upper and lower bounds for the worst-case decision loss measured by two-way simulation, under a local dependence budget, known marginals and a known parameter-free model for the links. | Theorem 1, pp. 2–4 and Appendix A |
| Can a learner use this result? | Two independent draws of a matching given the auxiliary data suffice to select blocks. Randomize pair order in each retained block. | Proposition 4, p. 5 and [implementation](src/select_blocks.py) |
| Can the learner keep individual rows? | A different necessary and sufficient condition for vanishing error. Its finite rate bounds differ. | Theorem 8, Appendix E and [finite checks](src/test_rows.py) |
| Do the link patterns matter for a 5% improvement in rare-target MAE without increasing overall MAE? | The normalized limiting values give opposite feasibility decisions at two operating points for all sufficiently large prime block sizes. Raw overall margins shrink. | Theorems 6–7, pp. 6–7 and [rational limit bounds](results/limit.csv) |
| Is the predicted reversal established at a tested finite size? | **No. Zero of four sizes met the prespecified criterion** in 458,752 synthetic trials. Seven of eight Selective intervals straddle zero. Both designs pass Broad at all four sizes. | [Protocol](PROTOCOL.md), [verdicts](results/verdict.csv), [32 panels](results/finite.csv) and [figure](paper/chart.tex) |

**Reading the original paper.** The phrase “in the limit” in the abstract refers to the signs of the normalized limits. Setting the signal perturbation literally to zero makes the denominator vanish. Under the stated reference both raw targets can then be met without data. In the mask proof the symbol ℓ again means λ². The four dimensions in the witness describe each observation on each side. The sign parameter has one coordinate per block. These clarifications leave the frozen protocol, proofs and tables intact.

The weak signal restriction, independence assumptions and fixed number of blocks matter. The theorem applies to a specified class of bounded decisions. It cannot certify a benefit on a particular real dataset. The [historical seismic comparison](https://github.com/AyushGupta05/Earthquake/blob/faed6cf9c2c47ce4f2df09be9125b090ff645688/research/2026-12-20/docs/wave-decision.md) is separate. Earlier, the paired method missed its control test. There was no further predictor search.

## Try the extraction rules

The caller supplies integer permutations shaped `(draws, blocks, rows)`. Each maps a left index to its **observed** right position. Draws must be independent conditional on the same anchor. Each draw is a joint sample across blocks. Inferring the matching distribution is outside this implementation.

```python
import numpy as np
from src.select_blocks import select, select_rows

# A fixed example to see the indexing. Only one block, with four records.
left = np.array([[10, 20, 30, 40]])
right = np.array([[200, 300, 400, 100]])
draws = np.array([[[3, 0, 1, 2]], [[2, 0, 1, 3]]])
block, = select(left, right, draws, np.random.default_rng(17))
rows, = select_rows(left, right, draws)
assert len(block.left) == 4  # exactly half the links agree
assert list(zip(rows.left, rows.right)) == [(20, 200), (30, 300)]
```

Four independent draws give the separate block and row diagnostics. The block confidence interval needs independent repetitions of the anchor process. Reusing a single anchor can estimate only a conditional quantity. The simulation in this study integrates the full likelihood to evaluate optimal decisions. It is not a deployment benchmark for either extraction rule.

## Reproduce on CPU

Use a fresh directory, Python 3.10 and a POSIX C++17 compiler. The [original experiment](EXPERIMENT.md) records the reference versions. No network is needed after dependency installation. To verify the files as released, use `shasum -a 256 -c SHA256SUMS` on macOS or `sha256sum -c SHA256SUMS` on Linux.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -W error -m unittest discover -s src -v

# The mathematical limit uses only the standard library.
python -I -S src/certify.py work/results

# Finite measurements, descriptive replay and figure.
python -W error src/simulate.py work/trials
python -W error src/analyze.py work/trials work/results
python -W error src/overlap.py work/trials work/results
python -W error src/figure.py work/results work/chart.tex
for table in alignment finite limit overlap verdict
do
    cmp "results/$table.csv" "work/results/$table.csv" || exit 1
done
cmp paper/chart.tex work/chart.tex
```

The test suite has 18 checks. A clean second run on the reference machine matched the [eight simulation digests](results/replay.csv), five generated CSVs and figure source exactly. Each digest is the SHA-256 of the posterior array bytes followed by the diagnostic array bytes in C order. These are printed by the simulation. A different library or CPU can change low-order floating point bits. The analytic certificate uses exact fractions. The second run reuses all frozen seeds and checks reproducibility. Independent statistical replication remains open.

For the paper, run `tectonic main.tex` from [paper](paper/main.tex) to produce `main.pdf`. The checked-in PDF is named `uncertain-links.pdf`. A first build can require TeX packages. The [protocol commit](https://github.com/AyushGupta05/Earthquake/commit/9b88f0858b45758e1ad6c9cec1c04ffe1dfe9d09) precedes the finite draws. The overlap diagnostic and row theorem followed them. No trial arrays, desktop logs, private input records or model weights are part of this release.

This is an AI-assisted working paper for technical review. The [remaining decisions](NOVELTY.md#submission-decision-and-finite-stopping-rules) include human proof, priority and authorship review. No conference submission has been made.
