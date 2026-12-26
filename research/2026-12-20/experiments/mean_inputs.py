"""P268. Common, disjoint inputs to conditional mean regressions and matched controls."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import tree_reference as tr
from experiments.cost_audit import save
from experiments.fresh_score import check, masses
from experiments.fresh_split import BUDGETS, prepare
from experiments.hull_replay import NAMES, head_features
from experiments.local_fit import digest_array
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.replay_identity import file_id
from experiments.screen import HEADS
from experiments.tree_comparison import inputs


DEST = Path("results/mean_inputs")
NEURAL = ("pool", *HEADS)
FIELDS = tuple(f"{head}_{f}" for head in NEURAL for f in ("median", *NAMES))
REPORTS = ("pool", "mix", *tr.MODELS)


def summarize(raw, j, t, n):
    """Build distribution features from only the specified deadline."""
    results = np.empty((n, len(FIELDS)), dtype="f4")
    if j not in range(3) or n < 1 or any(raw[k].shape != (n, 3, 101) for k in HEADS):
        raise ValueError("Unexpected duration or histogram layout")
    for a in range(0, n, 8192):
        sl = slice(a, a+8192)
        p = {k:raw[k][sl, j] for k in HEADS}
        p["pool"] = np.mean(list(p.values()), axis=0, dtype=float)
        cols = []
        for name in NEURAL:
            m, z = head_features(p[name], t)
            cols.extend((m, z))
        results[sl] = np.column_stack(cols)
    if not np.isfinite(results).all():
        raise ArithmeticError("Nonfinite network features")
    return results


def aligned(features, cal, test):
    n = len(cal["pool"])+len(test["pool"])
    if features.shape != (n, len(FIELDS)) or not np.isfinite(features).all():
        raise ValueError("Invalid feature shape or nonfinite input")
    for name in ("pool", "mix"):
        np.testing.assert_array_equal(features[:, FIELDS.index(name+"_median")],
                                      np.r_[cal[name], test[name]])


def build(root, tag):
    start = monotonic()
    roles, _, _ = prepare(root, tag, "pilot")
    path = root/"fresh"/"pilot"/tag
    uid = check(path, tag, "pilot", roles, root/tag)
    folder = root/"mean_inputs"/tag
    folder.mkdir(parents=True, exist_ok=True)
    target, batches = inputs(root, tag)
    logs = []
    for role in roles:
        raw, records = masses(path/f"fold{role.testfold}", uid, BUDGETS["pilot"], role, False)
        for j, sec in enumerate(DURATIONS):
            k, index, ix, te, w, _, cal, test = next(batches)
            if (k != role.testfold or j != index or not np.array_equal(ix, role.panel)
                    or not np.array_equal(te, role.test) or not np.array_equal(w, role.weights)):
                raise ValueError("Mismatched pilot roles")
            a = summarize(raw, j, target.threshold, len(ix)+len(te))
            aligned(a, cal, test)
            name = f"f{k}_s{sec}"
            save(folder, name, x=a, fields=np.array(FIELDS))
            entry = dict(catalogue=tag, fold=k, seconds=sec, train_id=digest_array(role.train),
                         cal_id=digest_array(ix), test_id=digest_array(te), weight_id=digest_array(w),
                         bank=uid, cal_n=len(ix), test_n=len(te), dimension=a.shape[1],
                         sha256=file_id(folder/(name+".npz")))
            for head in HEADS:
                hashes = {row["outputs"] for row in records if row["head"] == head}
                if len(hashes) != 1:
                    raise ArithmeticError("Unmatched neural outputs")
                entry[head] = hashes.pop()
            logs.append(entry)
            print(tag, k, sec, a.shape, round(monotonic()-start, 2), flush=True)
        del raw
    if len(logs) != 15 or next(batches, None) is not None:
        raise ArithmeticError("Incomplete pilot folds")
    DEST.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(logs).to_csv(DEST/f"{tag}.csv", index=False)


def design(features, reports):
    """Exclude corrections fitted on the calibration outcomes."""
    n = len(features)
    p = {a:np.asarray(reports[a], float) for a in REPORTS}
    if (any(v.shape != (n,) or not np.isfinite(v).all() for v in p.values())
            or features.shape != (n, len(FIELDS)) or not np.isfinite(features).all()):
        raise ValueError("Inconsistent regression inputs")
    b = .5*(p["pool"]+p["plain"])
    z = np.column_stack([b, *(p[a] for a in tr.MODELS), p["plain"]-p["pool"],
                         p["LDS"]-p["plain"], p["DenseWeight"]-p["plain"],
                         p["mix"]-p["pool"], features,
                         *(features[:, FIELDS.index(h+"_median")]-b for h in NEURAL)])
    if not np.isfinite(z).all():
        raise ValueError("Unrepresentable input")
    return b, np.asarray(z, dtype="f4")


def batches(root, tag):
    target, data = inputs(root, tag)
    pins = pd.read_csv(DEST/f"{tag}.csv").set_index(["fold", "seconds"], verify_integrity=True)
    def iterate():
        for k, j, ix, te, w, grid, cal, test in data:
            sec = DURATIONS[j]
            row = pins.loc[k, sec]
            path = root/"mean_inputs"/tag/f"f{k}_s{sec}.npz"
            if (row["catalogue"] != tag or row["sha256"] != file_id(path)
                    or row["cal_id"] != digest_array(ix) or row["test_id"] != digest_array(te)
                    or row["weight_id"] != digest_array(w)):
                raise ValueError("Different post-training roles or inputs")
            with np.load(path) as z:
                x = z["x"]
                np.testing.assert_array_equal(z["fields"], FIELDS)
            aligned(x, cal, test)
            a, b = design(x[:len(ix)], cal), design(x[len(ix):], test)
            clean = {v:cal[v] for v in REPORTS}, {v:test[v] for v in REPORTS}
            yield k, j, ix, te, w, grid, a, b, *clean
    return target, iterate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=tuple(THRESHOLDS))
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for name in args.tags:
            build(args.root, name)
