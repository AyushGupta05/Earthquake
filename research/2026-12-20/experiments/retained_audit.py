"""P122. Apply the P121 fit on the same training and evaluation panels as P95."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.bank_report import report
from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.fraction_audit import oracle
from experiments.fresh_fit import read, write
from experiments.matched_audit import assemble
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.replay_identity import file_id
from experiments.retained_policy import (CONFIG, FITTED, FIXED, apply, endpoint, restore, train)
from experiments.scale_audit import forecasts, panels


MAIN = ("P122", "accuracy", "flat", "short", "half", "whole", "cap25", "unlocked")


def procedure(path, identity, t, training, test):
    profiles, rows = train(*training, t)
    write(path, dict(identity=identity, threshold=t,
                     profiles={k: op.export() for k, op in profiles.items()}))
    fitted = restore(read(path), identity, t)
    r, v = test
    issued = apply(fitted, r, v, t)
    for name in profiles:
        np.testing.assert_array_equal(profiles[name].y, fitted[name].y)
    for i in np.linspace(0, len(r)-1, min(12, len(r)), dtype=int):
        single = apply(fitted, r[i:i+1], v[i:i+1], t)
        if any(single[k][0] != issued[k][i] for k in issued):
            raise ArithmeticError("Single-station adjustment depends on other records")
    stamp = file_id(path)
    return issued, [dict(**identity, **row, sha256=stamp) for row in rows]


def baselines(root, tag, scale, n, ctx, refs, old, proposal):
    rivals = dict(mix=old, proposal=proposal)
    if n == 5:
        other, bank, active, _ = assemble(root, tag, scale)
        for key in ("y", "high", "ev", "seq", "fold"):
            np.testing.assert_array_equal(ctx[key], other[key])
        np.testing.assert_array_equal(old, bank["mix"])
        np.testing.assert_array_equal(proposal, bank["P69"])
        rivals.update(ABCDE=active["ABCDE"], ABCDE_pool=active["ABCDE_pool"])
    else:
        rivals.update(pool=refs["pool"], eqdgr=refs["eqdgr"])
        if "free15" in refs:
            rivals["free15"] = refs["free15"]
    for key, folder in (("P95_locked", "scales"), ("P98_locked", "scale_coverage")):
        with np.load(root/tag/f"{folder}_{n}_{scale}"/"predictions.npz") as z:
            rivals[key] = z["locked"]
    return rivals


def hindsight(out, old, proposal, y, t):
    for j, seconds in enumerate(DURATIONS):
        r, v = old[:, j], proposal[:, j]
        for key in ("P122", "unlocked", "short"):
            group = {name: p[:, j] for name, p in out.items()
                     if ("short" if name == "cap25" else
                         name if name in ("unlocked", "short") else "P122") == key}
            u = endpoint(r, v, t, CONFIG[key])
            for row in oracle(r, u, y, t, group):
                yield dict(seconds=seconds, panel=key, **row)


def run(root, results, tag, scale, n):
    start = monotonic()
    ctx, refs, old, new = forecasts(root, tag, scale, n)
    old, new = np.asarray(old, float), np.asarray(new, float)
    t, y = CUTOFF[tag], ctx["y"]
    folder = root/tag/f"retained_{n}_{scale}"
    folder.mkdir(parents=True, exist_ok=True)
    dest = results/"retained"/str(n)/scale
    dest.mkdir(parents=True, exist_ok=True)
    rivals = baselines(root, tag, scale, n, ctx, refs, old, new)
    out = {name: np.full_like(old, np.nan) for name in (*FITTED, *FIXED)}
    counts = np.zeros_like(old, dtype=np.int8)
    facts = dict(catalogue=tag, scale=scale, models=n)
    receipts = []
    for role, base, candidate, owner in panels(root, results, tag, scale, n, ctx, refs):
        k, ix, te = role.testfold, role.panel, role.test
        for j, d in enumerate(DURATIONS):
            identity = dict(**facts, fold=k, seconds=d, source=owner)
            path = folder/f"f{k}_{d}.json"
            values, rows = procedure(path, identity, t, (base[:, j], candidate[:, j], y[ix], role.weights),
                                     (old[te, j], new[te, j]))
            receipts.extend(rows)
            for key, val in values.items():
                out[key][te, j] = val
            counts[te, j] += 1
        print(tag, scale, n, k, "verified", round(monotonic()-start, 2), flush=True)
    if np.any(counts != 1) or any(not np.isfinite(z).all() for z in out.values()):
        raise ValueError("Incomplete predictions")
    high = y >= t
    if any((abs(z[high]-y[high, None]) > abs(old[high]-y[high, None])).any()
           for z in out.values()):
        raise ArithmeticError("A high-label observation was harmed")
    gaps = [dict(**facts, **row) for row in hindsight(out, old, new, y, t)]
    if len(gaps) != len(out)*len(DURATIONS):
        raise AssertionError("Missing constant comparison")
    save(folder, "predictions", **{k: out[k] for k in ("P122", "short", "flat")})
    report(tag, scale, ctx, rivals, out, dict.fromkeys(out, n), dest, MAIN)
    for key, table in (("design", receipts), ("oracle", gaps)):
        pd.DataFrame(table).to_csv(dest/(tag+"_"+key+".csv"), index=False, float_format="%.17g")
    print(tag, scale, n, "complete", round(monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=(*THRESHOLDS, "ceed_local"))
    parser.add_argument("--scale", choices=("archive", "pilot", "full"), required=True)
    parser.add_argument("--models", type=int, choices=(5, 15), required=True)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        for dataset in args.tags:
            run(args.root, args.results, dataset, args.scale, args.models)
