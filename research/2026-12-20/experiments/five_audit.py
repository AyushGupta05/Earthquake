"""P93. Evaluate the overlapping-pair readouts on previously held-out sequences."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.bank_report import report
from experiments.cost_audit import save
from experiments.five_panel import panel
from experiments.five_rule import Pair, fit
from experiments.fresh_fit import read, token, write
from experiments.mixture_audit import verify_split
from experiments.replay import DURATIONS, THRESHOLDS, median
from experiments.replay_identity import file_id
from experiments.time_audit import assignments
from experiments.triplet_score import load_results


MAIN = ("P93", "midpoint", "corrected_midpoint", "protected")


def references(root, tag, scale, points):
    refs = {k: points[k] for k in ("mix", "pool", "eqdgr", "mixdgr", "P69", "free_corrected")}
    if scale == "archive":
        source = root/tag/"connections_prefix.npz"
    else:
        source = root/"fresh"/scale/tag/"forecasts_matched.npz"
    with np.load(source) as f:
        wide = f["mix"]
        for name in ("P58", "P66", "ordinary"):
            refs[name] = f[name]
        if scale == "archive":
            refs["prefix_mix"] = wide
            refs["pool15"] = median(np.load(root/tag/"check_pool_prefix.npy", mmap_mode="r"))
        else:
            refs.update(free15=f["free15"], pool15=f["pool"])
    if wide.shape != refs["mix"].shape:
        raise ValueError("The larger budget covers different rows")
    gap = abs(wide-refs["mix"])
    if not np.isfinite(gap).all() or gap.max() > .01:
        raise ValueError("Inconsistent mixture reference across budgets")
    return refs, float(gap.max())


def reload(path, tag, scale, fold, seconds, rid, digest):
    data = read(path)
    expected = dict(catalogue=tag, scale=scale, fold=fold, seconds=seconds, owner=rid, panel=digest)
    if data["identity"] != expected:
        raise ValueError("Incorrect paired rule")
    policy = Pair.restore(data["pair"])
    if policy.threshold != THRESHOLDS[tag]:
        raise ValueError("Wrong label cutoff")
    return policy


def run(tag, root, scale, dest):
    path = root/"three"/scale/tag
    folder = root/"five"/scale/tag
    ctx, points, _, _ = load_results(root, path, tag, scale)
    refs, gap = references(root, tag, scale, points)
    m, u, v = points["mix"], points["free_corrected"], points["P69"]
    del points
    t = THRESHOLDS[tag]
    roles, _ = assignments(root, tag, ctx, t, scale)
    rid = token(read(path/"run.json"))
    forecasts, logs = {}, []
    hits = np.zeros(m.shape, dtype=np.int16)
    for role in roles:
        verify_split(ctx, role)
        k, ix, te = role.testfold, role.panel, role.test
        inputs, meta = panel(folder, rid, role)
        for j, seconds in enumerate(DURATIONS):
            policy, design = fit(*(z[:, j] for z in inputs), ctx["y"][ix], role.weights,
                                 ctx["seq"][ix], t)
            facts = dict(catalogue=tag, scale=scale, fold=k, seconds=seconds,
                         owner=rid, panel=meta["sha256"])
            label = folder/f"pair{k}_{seconds}.json"
            write(label, dict(identity=facts, pair=policy.export()))
            op = reload(label, tag, scale, k, seconds, rid, meta["sha256"])
            values = op.predict(m[te, j], u[te, j], v[te, j])
            samples = np.linspace(0, len(te)-1, min(len(te), 12), dtype=int)
            checks = [op.predict(m[te[i:i+1], j], u[te[i:i+1], j], v[te[i:i+1], j])
                      for i in samples]
            diff = max(abs(values[q][samples]-np.array([z[q][0] for z in checks])).max()
                       for q in values)
            if not np.isfinite(diff) or diff > 1.e-11:
                raise ArithmeticError("Single-prefix calculation disagrees with batch")
            for key, x in values.items():
                if key not in forecasts:
                    forecasts[key] = np.full_like(m, np.nan, dtype=float)
                forecasts[key][te, j] = x
            hits[te, j] += 1
            stamp = file_id(label)
            logs.extend(dict(**facts, **row, test=len(te), max_mass=meta["max_mass"],
                             max_mix=gap, single=diff, sha256=stamp) for row in design)
        print(tag, scale, k, "checked", flush=True)
    if (hits != 1).any():
        raise ArithmeticError("Outer fold coverage is incomplete")
    mask, y = ctx["high"], ctx["y"][:, None]
    if np.any(abs(forecasts["protected"][mask]-y[mask]) > abs(m[mask]-y[mask])):
        raise ArithmeticError("Unexpected protected harm")
    save(folder, "predictions", mix=m, **{key: forecasts[key] for key in MAIN})
    report(tag, scale, ctx, refs, forecasts, dict.fromkeys(forecasts, 5), dest/scale, MAIN)
    pd.DataFrame(logs).to_csv(dest/scale/f"{tag}_design.csv", index=False, float_format="%.16g")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+", choices=tuple(THRESHOLDS))
    p.add_argument("--scale", required=True, choices=("archive", "pilot", "full"))
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--dest", type=Path, default=Path("results/five"))
    args = p.parse_args()
    with threadpool_limits(1):
        for dataset in args.tags:
            run(dataset, args.root, args.scale, args.dest)
