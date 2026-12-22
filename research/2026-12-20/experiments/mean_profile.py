"""P269. Fit both representations on the same sequence blocks, then seal the forecasts."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import mean_inputs as mi, mean_intervals as iv
from experiments.cost_audit import save
from experiments.local_fit import digest_array
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.replay_identity import file_id


DEST = Path("results/mean_profile")
FIELDS = ("means", "probability", "inclusive")


def address(root, tag, k, sec):
    return root/"mean_profile"/tag/f"f{k}_s{sec}.npz"


def fit(root, tag):
    start = monotonic()
    target, data = mi.batches(root, tag)
    records = []
    for k, j, ix, te, w, _, train, held, _, _ in data:
        sec = DURATIONS[j]
        path = address(root, tag, k, sec)
        path.parent.mkdir(parents=True, exist_ok=True)
        outputs = iv.estimate(train, held, target.y[ix], w, target.group[ix], target.threshold)
        save(path.parent, path.stem, **outputs)
        records.append(dict(catalogue=tag, fold=k, seconds=sec, train_n=len(ix), issued=len(te),
                            cal_id=digest_array(ix), test_id=digest_array(te), weight_id=digest_array(w),
                            design_id=digest_array(train[1]), test_design_id=digest_array(held[1]),
                            sha256=file_id(path)))
        print(tag, k, sec, outputs["means"].shape, round(monotonic()-start, 1), flush=True)
    if len(records) != 15:
        raise ArithmeticError("Incomplete set of conditional regressions")
    DEST.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(DEST/f"{tag}_forecasts.csv", index=False)


def read(root, tag, k, j, ix, te, w, train, held, pins):
    sec = DURATIONS[j]
    path = address(root, tag, k, sec)
    row = pins.loc[k, sec]
    if (row["catalogue"] != tag or row["train_n"] != len(ix) or row["issued"] != len(te)
            or row["cal_id"] != digest_array(ix) or row["test_id"] != digest_array(te)
            or row["weight_id"] != digest_array(w) or row["design_id"] != digest_array(train[1])
            or row["test_design_id"] != digest_array(held[1]) or row["sha256"] != file_id(path)):
        raise ValueError("Mismatched interval estimates or roles")
    with np.load(path) as z:
        forecasts = {key:z[key] for key in FIELDS}
    n = len(ix)+len(te)
    for key, out in forecasts.items():
        shape = (n,) if key == "inclusive" else (n, len(iv.OFFSETS))
        if out.shape != shape or not np.isfinite(out).all():
            raise ValueError("Missing or incomplete interval estimates")
    return tuple({k:v[s] for k, v in forecasts.items()}
                 for s in (slice(len(ix)), slice(len(ix), None)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=tuple(THRESHOLDS))
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for name in args.tags:
            fit(args.root, name)
