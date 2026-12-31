# What happened in the two public-data comparisons?

Both experiments used public records. The first asked which classifier to use next. The second trained classifiers on a previously unused target in a subset of the flight training records. Each had its own fixed comparisons. The numbers below are percentage points. Positive gains favor the proposed rule. The intervals account for four primary contrasts **within each study**, using paired Monte Carlo standard errors with a two-sided Bonferroni adjustment. They describe randomization on fixed files only.

## Training on real values with randomized pairings

[Design](TRAINING.md) · [Group sizes](results/training_design.csv) · [All 147 method rows](results/training_scores.csv) · [Main decisions](results/training_primary.csv) · [Paper and proofs](paper/pooling.pdf#page=7)

Predict at least 180 minutes in the air. Each of 512 repetitions sampled 16,384 flights without replacement from 105,475 eligible January–April 2013 flights. We assigned groups at random, sampled permutations independently inside them and tested on the same 28,128 correctly linked May flights. No earlier model, label or period was changed. At group size 64 the first proposal linked 1.559% of training pairs correctly.

| Class trained by pooling cycles | Alternative | Mean gain | Adjusted interval | Pass |
|---|---|---:|---:|---|
| Distance threshold | Corrected average | +4.294 | [3.671, 4.916] | Yes |
| Distance threshold | Match prevalence | +0.505 | [0.409, 0.600] | Yes |
| Destination lookup | Corrected average | +24.647 | [23.864, 25.430] | Yes |
| Destination lookup | Match prevalence | −5.072 | [−5.324, −4.821] | No |

The rule required a gain of at least 0.1 and a positive adjusted lower endpoint. **Only distance passed both comparisons.** The prevalence alternative chooses a distance threshold with the right predicted class share using the two separate lists. It uses the same ordering as the learned threshold. For destination lookup it brings in another feature.

| Mean May accuracy at size 64 | Distance | Destination |
|---|---:|---:|
| Average of two scores with correction | 94.002% | 68.071% |
| Same cycles, corrected with equal row weights | 97.814% | 86.060% |
| One shuffled file with 256 symbols | 98.233% | 91.824% |
| All cycles with correction | 98.296% | 92.719% |
| Match prevalence using distance | 97.791% | 97.791% |
| Fixed 1,350-mile cutoff | 99.072% | 99.072% |

These extra comparisons are descriptive. The corrected average actually trailed the majority rule for destination lookup. Against an alternative using the very same cycles, the gains are smaller at 0.482 and 6.658 points. At group size four, the threshold gain against the corrected average was just 0.047 points. With 256 symbols the marked file lost that comparison. Small examples also show that margin correction can hurt when the true margins are already known to be fair.

The fixed 1,350-mile rule assumes 450 miles per hour and needs no training labels. It had higher mean May accuracy than **every** trained rule here, even training with true links. This study supports preserving assignment structure when training is required. It gives no reason to buy linkage for this flight task if the fixed rule is available. The corruption was imposed by design. The study does not establish that a naturally fitted linker samples uniformly or independently, or that these gains transfer to another population.

The design was fixed before scoring the new label or inspecting its distribution, after the synthetic illustrations and the separate model-selection study. A reporting helper for alternate test sizes was corrected after scoring. The prespecified size stayed fixed and all three tables replayed byte for byte. An integer implementation reconstructed the primary decisions separately from the scorer.

## Selecting a classifier for a later period

[Design](VALIDATION.md) · [Linkage](results/selection_links.csv) · [Period averages](results/selection_windows.csv) · [All methods](results/selection_scores.csv) · [Contrasts](results/selection_gains.csv) · [Full validation analysis](paper/posterior-draws.pdf#page=124)

Here the analyst uses one assignment and the **count** of edges shared with a second proposal. No cycle rule was tested. For each fixed candidate, let `A` be apparent accuracy and `M` the accuracy under independent empirical margins. Rank by `A − (1 − r) M` for `r = (H − 1)/(m − 1) > 0` and fall back to `M` otherwise. The [implementation](src/validation.py) uses a 0/1 prediction matrix with one candidate per row. The training API in the other study uses signs and one candidate per column. Its training score retains the untruncated count even for `H ≤ 1`.

Compare the next-period regret against the first draw alone and against selection on agreements alone. The primary flight design uses four-hour time and route keys and 13 pairs of weeks. The primary DBLP–ACM design uses a sampled author-based assignment within year and five overlapping year pairs. Each episode uses 512 repetitions. A win required at least 0.1 point of mean gain, a positive adjusted lower endpoint and positive average savings after omitting each episode in turn.

| Design | Alternative | Mean gain | Adjusted interval | Leave-one-out range | Pass |
|---|---|---:|---:|---:|---|
| Flights | First draw | +0.1063 | [0.0938, 0.1187] | [0.0213, 0.2276] | Yes |
| Flights | Agreements | −0.0171 | [−0.0280, −0.0063] | [−0.0846, 0.0927] | No |
| Papers | First draw | −0.0229 | [−0.0281, −0.0177] | [−0.0286, 0.0000] | No |
| Papers | Agreements | −0.0519 | [−0.0690, −0.0348] | [−0.0674, 0.0026] | No |

**One of four passed.** On flights, correcting the first assignment reduced validation regret from 0.298 to 0.092. Using only agreements had validation regret 0.132 yet smaller next-week regret than the count (0.539 versus 0.556). On papers the count tied the first draw for four year pairs and lost for one. Mean first-proposal precision across episodes was 54.42% for flights and 95.27% for papers. Task-dependent keys, changed candidate rankings and mismatched linkage models can all matter. This comparison does not identify their individual causal contributions.

The seven designs and both accuracy objectives are retained, including richer controls with group membership, historical correspondence data or additional assignments. The [reproduction instructions](REPRODUCE.md) cover all outputs. No raw records, keys, sampled assignments or trial-level decisions are distributed.
