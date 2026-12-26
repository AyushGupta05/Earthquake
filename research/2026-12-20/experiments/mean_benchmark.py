"""P268. Fit, verify and evaluate shared-input point baselines."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import mean_inputs as mi, mean_stack as ms
from experiments import tree_comparison as tc
from experiments.cost_audit import save
from experiments.local_fit import digest_array
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.replay_identity import file_id


DEST = Path("results/mean_stack")
METHODS = (*ms.CONTROL, *ms.SHARES)
REFERENCES = (*mi.REPORTS, "prior", "P153", "P264_direct")


def folder(root, tag):
    return root/"mean_stack"/tag


def build(root, tag):
    start = monotonic()
    target, batches = mi.batches(root, tag)
    cache = folder(root, tag)
    cache.mkdir(parents=True, exist_ok=True)
    rows, pins = [], []
    for k, j, ix, te, w, _, train, held, cal, test in batches:
        y, t = target.y[ix], target.threshold
        c, h = ms.controls(train, held, y, w, target.group[ix], t)
        plans, logs = ms.select({**cal, **c}, y, t, w)
        sec = DURATIONS[j]
        for name, plan in plans.items():
            c[name] = plan.issue({**cal, **c})
            h[name] = plan.issue({**test, **h})
        for log in logs:
            rows.append(dict(catalogue=tag, fold=k, seconds=sec, **log))
        key = f"f{k}_s{sec}"
        save(cache, key, **{v:np.r_[c[v], h[v]] for v in METHODS})
        pins.append(dict(catalogue=tag, fold=k, seconds=sec, cal_id=digest_array(ix),
                         test_id=digest_array(te), weight_id=digest_array(w),
                         sha256=file_id(cache/(key+".npz"))))
        print(tag, k, sec, logs[0]["first"], logs[0]["second"], round(monotonic()-start, 2),
              flush=True)
    if len(pins) != 15 or len(rows) != len(pins)*len(ms.SHARES):
        raise ValueError("Incomplete point controls")
    DEST.mkdir(parents=True, exist_ok=True)
    for key, logs in (("decisions", rows), ("forecasts", pins)):
        pd.DataFrame(logs).to_csv(DEST/f"{tag}_{key}.csv", index=False, float_format="%.17g")


def panels(root, tag):
    target, data = mi.batches(root, tag)
    def frame(name):
        return pd.read_csv(DEST/f"{tag}_{name}.csv", float_precision="round_trip")
    pins = frame("forecasts").set_index(["fold", "seconds"], verify_integrity=True)
    table = frame("decisions").set_index(["fold", "seconds", "method"], verify_integrity=True)
    def iterate():
        for k, j, ix, te, w, grid, train, held, cal, test in data:
            sec = DURATIONS[j]
            row = pins.loc[k, sec]
            path = folder(root, tag)/f"f{k}_s{sec}.npz"
            if (row["catalogue"] != tag or row["sha256"] != file_id(path)
                    or row["cal_id"] != digest_array(ix) or row["test_id"] != digest_array(te)
                    or row["weight_id"] != digest_array(w)):
                raise ValueError("Missing or mismatched controls")
            with np.load(path) as z:
                out = {a:z[a] for a in METHODS}
            if any(v.shape != (len(ix)+len(te),) or not np.isfinite(v).all() for v in out.values()):
                raise ValueError("Invalid stored predictions")
            c = {**cal, **{a:out[a][:len(ix)] for a in ms.CONTROL}}
            h = {**test, **{a:out[a][len(ix):] for a in ms.CONTROL}}
            np.testing.assert_array_equal(c["anchor"], train[0])
            np.testing.assert_array_equal(h["anchor"], held[0])
            plans, _ = ms.select(c, target.y[ix], target.threshold, w)
            for name, plan in plans.items():
                prev = table.loc[k, sec, name]
                if (prev["catalogue"] != tag
                        or ms.Mix(prev["first"], prev["second"], prev["beta"]) != plan):
                    raise ValueError("Control mixture changed on replay")
                c[name], h[name] = plan.issue(c), plan.issue(h)
                np.testing.assert_array_equal(np.r_[c[name], h[name]], out[name])
            yield k, j, ix, te, w, grid, train, held, c, h
    return target, iterate()


def evaluate(root, tag, result, methods, refs=REFERENCES):
    target, bank = tc.forecasts(root, tag)
    shape = (len(target.y), 3)
    if (set(result).intersection(bank) or not set(methods).issubset(result)
            or any(v.shape != shape or not np.isfinite(v).all() for v in result.values())):
        raise ValueError("Inconsistent evaluation outputs")
    bank.update(result)
    return tc.compare(target, bank, methods, refs)


def score(root, tag):
    target, data = panels(root, tag)
    results = {v:np.full((len(target.y), 3), np.nan) for v in METHODS}
    seen = np.zeros_like(results["anchor"], dtype=int)
    for _, j, _, te, _, _, _, _, _, held in data:
        np.add.at(seen[:, j], te, 1)
        for v in METHODS:
            results[v][te, j] = held[v]
    if np.any(seen != 1):
        raise ArithmeticError("Mismatched evaluation population")
    table = evaluate(root, tag, results, METHODS)
    table.to_csv(DEST/f"{tag}_paired.csv", index=False, float_format="%.17g")
    print(tag, table.groupby("method").paired.sum().to_dict(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=tuple(THRESHOLDS))
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--mode", choices=("fit", "score", "all"), default="all")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for name in args.tags:
            if args.mode != "score":
                build(args.root, name)
            if args.mode != "fit":
                score(args.root, name)
