"""P129. A training-only forest as the grouping variable for residual evidence."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.bag_frontier import sample
from experiments.bag_policy import ROWS, calibrate, teacher
from experiments.fold_ledger import evidence, lookup
from experiments.ird_fit import selected
from experiments.ird_split import REPEATS, read
from experiments.miss_numeric import panels
from experiments.movement_numeric import aggregate
from experiments.prox_numeric import RANGE
from experiments.scale_numeric import BANKS, restrict


def partition(r, v, t):
    if not 0. < t < 10. or r.shape != v.shape:
        raise ValueError("Inconsistent numeric inputs")
    level = np.searchsorted([t-3., t-2., t-1.], r, side="right")
    return level+ROWS*np.searchsorted([.05, .25], v-r, side="right")


def decisions(a, b, y, t, other, r, v, seed):
    if a.shape != b.shape or a.shape != other.shape or r.shape != v.shape:
        raise ValueError("Teacher and incumbent must share the training rows")
    keep, m, z, h = sample(a, restrict(a, b, t), y, t, np.ones(len(a)))
    left = a[keep]
    right = restrict(left, b[keep], t)
    extra = other[keep]
    present = teacher(left, left, right, t)
    group = teacher(extra, left, right, t)
    shuffled = teacher(np.random.default_rng(seed).permutation(extra), left, right, t)
    cells = partition(a, b, t)
    rules, details = calibrate(cells[keep], group, present, shuffled, m, z, h)
    u = restrict(r, v, t)
    index = partition(r, v, t)
    out = {k: np.clip(r+(u-r)*op[index], r, u) for k, op in rules.items()}
    out.update(quarter=r+.25*(u-r), half=.5*(r+u), full=u, P129=out.pop("P127"))
    del out["whole"]
    if any(not np.isfinite(x).all() or (x < r).any() or (x > u).any() for x in out.values()):
        raise ArithmeticError("Invalid movement")
    return out, details


def paired(bank):
    """Keep one common disjoint split and link the calibration rows only."""
    store = {}
    for meta, p in bank:
        key = meta["seed"], meta["fold"], meta["direction"]
        target = store.setdefault(key, {})
        name = meta["incumbent"]
        if name in target or name not in BANKS:
            raise ValueError("Repeated forest")
        target[name] = meta, p
    expected = {(seed, fold, side) for seed in REPEATS for fold in range(5) for side in ("high", "low")}
    if set(store) != expected:
        raise ValueError("Incomplete task")
    for group in store.values():
        if set(group) != set(BANKS):
            raise ValueError("Missing bank")
        for name, (meta, p) in group.items():
            key = "reference" if name == "homogeneous" else "homogeneous"
            _, other = group[key]
            for k in ("ix", "y", "b", "t", "size", "test_y"):
                np.testing.assert_array_equal(p[k], other[k])
            yield meta, p, other["a"]


def evaluate(frame, previous, methods, n):
    data = list(aggregate(frame, methods, n))
    ref = lookup(previous)
    for row in data:
        method = row["method"]
        if method in ("quarter", "half", "full"):
            prior = ref[method]
            for key in ("n", "high", "passed", "both", "harmful", "material"):
                if row[key] != prior[key]:
                    raise ArithmeticError("Simple fraction comparison changed")
            for key in ("d_MAE", "d_tail", "CVaR99"):
                np.testing.assert_allclose(row[key], prior[key], atol=1.e-12, rtol=0.)
    r, v, y, t, group = (frame[k].to_numpy() for k in ("r", "v", "y", "t", "group"))
    np.testing.assert_array_equal(np.unique(group), np.arange(10))
    subset = {name: frame[name].to_numpy()-t for name in methods}
    prior = {z["method"]: z for z in data}
    check = evidence(r-t, restrict(r, v, t)-t, y-t, 0., group, subset, prior, RANGE)
    main = prior["P129"]
    for row, cert in zip(data, check, strict=True):
        if cert["method"] != row["method"]:
            raise ValueError("Unmatched results")
        if row["method"] == "constant" and cert["fold_upper"] > 1.e-10:
            raise ArithmeticError("Unattainable constant")
        yield dict(**row, fold_lower=cert["fold_lower"], fold_upper=cert["fold_upper"],
                   separated=cert["separated"], beyond=cert["material"],
                   all_gap=main["d_MAE"]-row["d_MAE"], large_gap=main["d_tail"]-row["d_tail"],
                   wins=main["d_MAE"] <= row["d_MAE"] and main["d_tail"] < row["d_tail"],
                   losses=main["d_MAE"] >= row["d_MAE"] and main["d_tail"] > row["d_tail"],
                   old_all=row["d_MAE"]-ref["P124"]["d_MAE"],
                   old_high=row["d_tail"]-ref["P124"]["d_tail"])


def run(root, results):
    old = {(key, side): pd.read_csv(results/"retained_numeric"/f"{key}_{side}.csv")
           for key in BANKS for side in ("high", "low")}
    scores, fits = [], []
    for task in selected(root):
        data = read(root, task.dataset)
        x, y = data.iloc[:, 1:].to_numpy("f4"), data.iloc[:, 0].to_numpy(float)
        sets = {}
        base = dict(dataset=task.dataset, family=task.family)
        for meta, p, teacher_values in paired(panels(root, task.dataset, x, y)):
            group = REPEATS.index(meta["seed"])*5+meta["fold"]
            q, log = decisions(p["a"], p["b"], p["y"], p["t"], teacher_values,
                               p["r"], p["v"], 129000+group)
            fits.extend(dict(**base, **meta, **a) for a in log)
            frame = pd.DataFrame(dict(ix=p["ix"], y=p["test_y"], seed=meta["seed"], group=group,
                                      t=p["t"], r=p["r"], v=p["v"], **q))
            sets.setdefault((meta["incumbent"], meta["direction"]), []).append(frame)
        for (key, side), frames in sets.items():
            prev = old[key, side]
            ref = prev[prev.dataset == task.dataset]
            rows = evaluate(pd.concat(frames, ignore_index=True), ref, tuple(q), len(y))
            scores.extend(dict(**base, incumbent=key, direction=side, **row) for row in rows)
        print(task.dataset, len(scores), flush=True)
    if len(scores) != 2016 or len(fits) != 13440:
        raise ValueError("Incomplete results")
    dest = results/"bag_numeric"
    dest.mkdir(exist_ok=True, parents=True)
    values = pd.DataFrame(scores)
    details = pd.DataFrame(fits).replace({"method": {"P127": "P129"}})
    for (bank, side), frame in values.groupby(["incumbent", "direction"]):
        frame.to_csv(dest/f"{bank}_{side}.csv", index=False, float_format="%.17g")
        d = details[(details.incumbent == bank) & (details.direction == side)]
        for subset in ("primary", "controls"):
            keep = d.method.isin(("P129", "paired", "current", "ungrouped"))
            part = d[keep if subset == "primary" else ~keep]
            part.to_csv(dest/f"{bank}_{side}_fits_{subset}.csv", index=False, float_format="%.16g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".cache/ird"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args.root, args.results)
