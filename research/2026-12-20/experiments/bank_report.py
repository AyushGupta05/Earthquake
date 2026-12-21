"""Paired comparisons with explicit per-rule neural inference counts."""
from numbers import Integral

import numpy as np
import pandas as pd

from experiments.boundary_audit import changes
from experiments.decision import CUTOFF
from experiments.ledger import record
from experiments.paired_profiles import comparisons
from experiments.replay import DURATIONS


def report(tag, scale, ctx, refs, out, counts, dest, main):
    if (set(refs) & set(out) or not set(main) <= set(out) or not main or "mix" not in refs
            or len(set(main)) != len(main) or set(counts) != set(out)
            or any(not isinstance(n, Integral) or n < 1 for n in counts.values())):
        raise ValueError("Distinct references, named decisions and positive counts required")
    y, high = ctx["y"], ctx["high"]
    if (not high.any() or not np.array_equal(high, y >= CUTOFF[tag])
            or any(v.shape != (len(y), 3) or not np.isfinite(v).all()
                   for v in (*refs.values(), *out.values()))):
        raise ValueError("Invalid label mask or forecasts")
    rows, ledger, alarms = [], [], []
    for j, d in enumerate(DURATIONS):
        errors = {key: abs(z[:, j]-y) for key, z in refs.items()}
        r = refs["mix"][:, j]
        for name, z in out.items():
            facts = dict(catalogue=tag, scale=scale, models=counts[name], method=name, seconds=d)
            x = z[:, j]
            if name in main:
                line = record(tag, name, d, x, r, ctx)
                line.update(**facts, historical=scale == "archive" and tag != "ceed_local")
                ledger.append(line)
            for threshold in (4., float(CUTOFF[tag])):
                alarms.append({**facts, **changes(x, r, y, threshold, threshold)})
            loss = abs(x-y)
            for ref, base in errors.items():
                delta = loss-base
                a, b = float(delta.mean()), float(delta[high].mean())
                rows.append(dict(**facts, reference=ref, d_MAE=a, d_tail=b,
                                 point_pass=a <= 0. and b < 0.,
                                 harmed=int((delta[high] > 0.).sum())))
    compared = {**refs, **{key: out[key] for key in main}}
    paired = pd.DataFrame(comparisons(tag, ctx, compared, list(main), list(refs)))
    paired.insert(1, "scale", scale)
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in (("paired", paired), ("ledger", ledger), ("controls", rows), ("alerts", alarms)):
        pd.DataFrame(data).to_csv(dest/f"{tag}_{name}.csv", index=False, float_format="%.16g")
    print(pd.DataFrame(ledger)[["catalogue", "seconds", "method", "d_MAE", "d_tail",
                                "point_pass"]].to_string(index=False), flush=True)
