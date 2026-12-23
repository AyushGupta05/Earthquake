"""Sensitivity to the original P67 exclusions and held-out folds. No new predictions."""
import argparse
from math import fsum
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import decision_diagnostics as diag, fresh_split as split
from experiments import decision_evaluate as ev, fresh_score


def subsets(y, assignment, clean, threshold, a, b):
    """Reassemble both numerators from the five partitions and keep the original cutoff."""
    if (y.ndim != 1 or any(v.shape != y.shape for v in (assignment, clean, a, b))
            or clean.dtype != np.bool_ or set(assignment) != set(range(5))
            or not all(np.isfinite(v).all() for v in (y, a, b)) or not np.isfinite(threshold)):
        raise ValueError("Invalid fold inputs")
    losses = abs(a-y), abs(b-y)
    diff = losses[0]-losses[1]
    high = y >= threshold

    def record(mask, role, fold=-1):
        out = dict(role=role, fold=fold)
        for suffix, ix in (("", mask), ("_high", mask & high)):
            x = diff[ix]
            out["n"+suffix] = len(x)
            out["delta"+suffix] = fsum(x)/len(x) if len(x) else np.nan
            for name, err in zip(("mae", "base"), losses):
                out[name+suffix] = err[ix].mean() if len(x) else np.nan
        out["pass_pair"] = (out["delta"] <= 0 and out["delta_high"] < 0) if out["n_high"] else None
        return out

    folds = [record(assignment == k, "one_fold", k) for k in range(5)]
    overall = record(np.ones(len(y), bool), "all")
    for suffix in ("", "_high"):
        total = fsum(v["delta"+suffix]*v["n"+suffix] for v in folds if v["n"+suffix])
        if overall["n"+suffix]:
            np.testing.assert_allclose(total/overall["n"+suffix], overall["delta"+suffix],
                                       atol=1.e-13, rtol=1.e-12)
    return [overall, record(clean, "unflagged"), *folds]


def score(stage):
    root, rows = Path(".cache"), []
    scale = "pilot" if stage == "earthquake" else "full"
    for tag in diag.TASKS[stage]:
        roles, table, keep = split.prepare(root, tag, scale)
        origin = root/("reproduction/checkpoints" if scale == "full" and tag == "chile" else "fresh")
        uid = diag.dv.read(diag.dv.PUBLIC/stage/f"{tag}_f0_s1.json")["identity"]["uid"]
        if fresh_score.check(origin/scale/tag, tag, scale, roles, root/tag) != uid:
            raise ValueError("Original input hashes do not match")
        with np.load(root/tag/"meta.npz", allow_pickle=False) as m:
            fold = m["fold"]
        if len(roles) != 5 or int(table.test_clean.sum()) != keep.sum():
            raise ValueError("Wrong exclusions")
        for r in roles:
            np.testing.assert_array_equal(r.test, np.flatnonzero(fold == r.testfold))
        paired = ev.read(diag.dv.PUBLIC/stage/f"{tag}_pairs.csv").set_index(
            ["seconds", "method", "reference"], verify_integrity=True)
        for sec, y, group, t, points, logs in diag.load(stage, tag):
            for record in logs:
                key = f"{tag}_f{record['fold']}_s{sec}"
                if diag.dv.read(diag.dv.PUBLIC/stage/f"{key}.json")["identity"]["uid"] != uid:
                    raise ValueError("Changed training source")
            for name, refs in diag.dv.PRIMARY.items():
                for ref in refs:
                    part = subsets(y, fold, keep, t, points[name], points[ref])
                    prior = paired.loc[sec, name, ref]
                    for field in ("mae", "mae_high", "base", "base_high", "delta", "delta_high"):
                        np.testing.assert_allclose(part[0][field], prior[field], rtol=1.e-12, atol=1.e-12)
                    if part[0]["pass_pair"] != prior.paired:
                        raise ArithmeticError("Full sample sign changed")
                    rows.extend(dict(stage=stage, task=tag, seconds=sec, method=name, reference=ref,
                                     **entry) for entry in part)
        print(stage, tag, "recorded", flush=True)
    ev.write(pd.DataFrame(rows), diag.OUT/f"{stage}_folds.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("earthquake", "scale"))
    score(ap.parse_args().stage)
