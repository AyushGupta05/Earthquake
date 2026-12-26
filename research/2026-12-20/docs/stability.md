# Replaying one signal at a time

The issue first arose when comparing one CPU station prediction with the batched calculation. A tree could split at a number as small as \(2.2\times10^{-16}\) in an input computed by subtracting a cumulative probability from one. This could move an output much more than floating-point error in the network itself. [P72](protocol-72.md) records the diagnostic and the refit.

Each cell below is a **maximum absolute difference**, in magnitude units, over 16 windows per fold at each of three deadlines across five folds. This is a replay sample of 240 comparisons per row. The CPU calculation uses a single waveform. Historical batch predictions use the saved histograms with the original replay precision. Each refitted rule is compared against its own batched prediction. Reusing the batch histograms and medians with the CPU waveform features reproduced the original prediction exactly on these checks.

| Networks and catalogue | Original | Direct sum | Omit feature | Collapse near zero | P72 smooth |
|---|---:|---:|---:|---:|---:|
| 3 GEOFON | .016535 | .000002 | .000002 | .000002 | .000013 |
| 3 Chile | .029228 | .001487 | .000001 | .000001 | .000185 |
| 3 INSTANCE | .007205 | .005524 | <.000001 | .000001 | .000054 |
| 3 STEAD | .002269 | .001190 | <.000001 | <.000001 | .000049 |
| 3 CWA | <.000001 | <.000001 | <.000001 | <.000001 | <.000001 |
| 15 GEOFON | .000008 | .000008 | .000008 | .000008 | .000057 |
| 15 Chile | .008450 | .008450 | .000293 | .005655 | .000293 |
| 15 INSTANCE | .002290 | .002290 | .000003 | .000003 | .000039 |
| 15 STEAD | .002456 | .002456 | .001645 | .001047 | .001047 |
| 15 CWA | .000002 | .000002 | .000002 | .000002 | .000002 |

The three-network smoothed refit preserved the 15 of 15 overall and high-label point passes against the baseline. All four 1 s overall misses of the original comparison against the equal pool need to be taken seriously. Hard collapse was more stable on these three-network samples. With 15 networks all five versions passed 15/15 against the baseline. P72 averaged −2.81% overall and −20.74% at high labels, very close to P58. The largest difference for the disjoint GEOFON pilot at 15 networks was below \(10^{-6}\) for all versions. In the [three-network pilot](../results/survival/three-pilot) it was below that threshold for the original GEOFON method but rose to .000139 under smoothing.

Direct summation removes cancellation but leaves real differences in tiny probabilities. Numerical stability of this single input does not bound the effect of all tree thresholds. The rule should be compared on pinned CPU and GPU implementations before any real-time inference claim. These samples do not support a uniform stability guarantee. See the [three-network tables](../results/survival/three-prefix), [15-network tables](../results/survival/prefix), [pilot](../results/survival/pilot) and [inference implementation](../experiments/survival_station.py).
