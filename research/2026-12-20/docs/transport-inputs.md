# Checking the inputs before changing how reports are fitted

[Plan](protocol-260.md) · [Reconstruction code](../experiments/transport_inputs.py) · [Records of all folds](../results/transport_inputs) · [Proposed fit](protocol-261.md)

All 165 fold and deadline combinations reproduced their saved decisions. Each row below counts an observation at a given deadline once. The held-out checks rebuild the quarter step **and** the P248 report from stored components. The maximum discrepancy for either was zero.

| Original fits | Calibration observations | Held-out estimates | Decisions |
|---|---:|---:|---:|
| Smaller, five catalogues | 1,533,054 | 11,647,791 | 75 |
| Historical, five catalogues | 1,800,000 | 11,647,791 | 75 |
| Full GEOFON | 93,054 | 93,060 | 15 |

The ordinary regression is refitted inside each calibration split. The menu endpoints, mixture fraction, total gain and high contribution matched exactly against the saved tables. This checks the training inputs and station-level arithmetic of the proposed follow-up. It reuses earlier model outputs and the same recordings. See [the separate raw waveform checks](grid-run.md) for the end-to-end scope.

The positive row masses come from the original sampling design. We checked that no calibration event or sequence also occurs in the same fold's evaluation set. The menu and previous projection coefficients still depend on the calibration sample used to fit them. The historical network training assignments may include calibration records, so the two fit types should be distinguished.

## Commands

Start with the prepared inputs from the [earlier run](grid-run.md), including the old prefix decision controls required by the historical loader. The command checks estimates and stores one local calibration array per fold and deadline. The hashes in the small result tables identify those files. Different software and devices can produce different serialized bytes.

~~~sh
python -m experiments.transport_inputs --scale pilot geofon chile instance stead cwa
python -m experiments.transport_inputs --scale archive geofon chile instance stead cwa
python -m experiments.transport_inputs --scale full geofon
~~~
