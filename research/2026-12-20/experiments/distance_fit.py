"""P274. Fit, issue and store tagged-grid forecasts from the original pilot inputs."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments import distance_score as ds, mean_inputs as mi
from experiments.cost_audit import save
from experiments.local_fit import digest_array
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.replay_identity import file_id


DEST = Path("results/distance_score")


def address(root, tag, k, sec, mode):
    return root/"distance_fit"/tag/f"f{k}_s{sec}_{mode}.npz"


def diagnostics(grid, mass, y, w):
    """CRPS on continuous observations and separate probability and distribution losses."""
    target = grid.target(y)
    if (mass.shape != target.shape or y.shape != w.shape or not np.isfinite([mass, target]).all()
            or not (w > 0.).all() or not np.isfinite(w).all()):
        raise ValueError("Inconsistent score inputs")
    high = y >= grid.t
    s = mass[:, grid.cut:].sum(axis=1)
    f = np.cumsum(mass, axis=1)[:, :-1]
    z = np.cumsum(target, axis=1)[:, :-1]
    # The integral of 1{y<=t} across each interval divided by its width equals z.
    crps = ((f*f+(1.-2.*f)*z)*np.diff(grid.nodes)).sum(axis=1)
    nll = -(target*np.log(np.maximum(mass, np.finfo(float).tiny))).sum(axis=1)
    def avg(a):
        return np.average(a, weights=w)
    return dict(n=len(y), high=int(high.sum()), weight=w.sum(), crps=avg(crps), log=avg(nll),
                brier=avg((s-high)**2), probability=avg(s), prevalence=avg(high))


def combine(items):
    weights = [v["weight"] for v in items]
    return {key:(sum(v[key] for v in items) if key in ("n", "high", "weight")
                 else np.average([v[key] for v in items], weights=weights))
            for key in items[0]}


def fit(root, tag):
    start = monotonic()
    target, batches = mi.batches(root, tag)
    grid = ds.Grid(target.threshold)
    rows, metrics = [], []
    for k, j, ix, te, w, _, train, held, _, _ in batches:
        sec = DURATIONS[j]
        identity = dict(cal_id=digest_array(ix), test_id=digest_array(te), weight_id=digest_array(w),
                        features=digest_array(train[1]), held=digest_array(held[1]))
        for mode in ds.MODES:
            seed = 274000+1000*k+100*j
            cal, model = ds.holdout(grid, mode, train, target.y[ix], w, target.group[ix], seed)
            meta = dict(catalogue=tag, fold=k, seconds=sec, mode=mode)
            actions = [grid.decisions(cal)]
            metrics.append(dict(**meta, role="calibration", **diagnostics(grid, cal, target.y[ix], w)))
            stats = []
            for a in range(0, len(te), 8192):
                sl = slice(a, a+8192)
                mass = ds.predict(grid, model, tuple(x[sl] for x in held))
                actions.append(grid.decisions(mass))
                obs = target.y[te[sl]]
                stats.append(diagnostics(grid, mass, obs, np.ones(len(obs))))
            metrics.append(dict(**meta, role="test", **combine(stats)))
            path = address(root, tag, k, sec, mode)
            path.parent.mkdir(parents=True, exist_ok=True)
            save(path.parent, path.stem, actions=np.concatenate(actions))
            rows.append(dict(**meta, seed=seed, **identity, sha256=file_id(path)))
            print(tag, k, sec, mode, round(monotonic()-start, 2), flush=True)
    if len(rows) != 15*len(ds.MODES) or len(metrics) != len(rows)*2:
        raise ArithmeticError("Incomplete distance controls")
    DEST.mkdir(parents=True, exist_ok=True)
    for name, entries in (("forecasts", rows), ("diagnostics", metrics)):
        pd.DataFrame(entries).to_csv(DEST/f"{tag}_{name}.csv", index=False, float_format="%.17g")


def read(root, tag, grid, k, j, ix, te, w, train, held, pins):
    """Check common rows, roles and feature hashes before decoding compact actions."""
    sec = DURATIONS[j]
    identity = dict(cal_id=digest_array(ix), test_id=digest_array(te), weight_id=digest_array(w),
                    features=digest_array(train[1]), held=digest_array(held[1]))
    for mode in ds.MODES:
        path = address(root, tag, k, sec, mode)
        row = pins.loc[k, sec, mode]
        if (row["catalogue"] != tag or row["sha256"] != file_id(path)
                or any(row[key] != value for key, value in identity.items())):
            raise ValueError("Invalid station input or stale score forecasts")
        with np.load(path) as z:
            act = z["actions"]
        if (act.shape != (len(ix)+len(te), len(ds.RATIO)) or act.dtype != np.uint8
                or act.max() >= len(grid.nodes)):
            raise ValueError("Mismatched action indices")
        yield mode, grid.nodes[act[:len(ix)]], grid.nodes[act[len(ix):]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=tuple(THRESHOLDS))
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for name in args.tags:
            fit(args.root, name)
