"""P266. Compare retrained tree baselines and previous forecasts on identical rows."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import tree_reference as tr
from experiments.metrics import event_avg, jackknife
from experiments.radial_line import direct, reconstruct
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.step_policy import DIRECT
from experiments.transport_inputs import discrepancy, studies


OTHERS = ("mix", "pool", "quarter", "prior", "P153", DIRECT)


def inputs(root, tag):
    target, batches = studies(root, tag, "pilot")
    digests = pd.read_csv(tr.DEST/f"{tag}_forecasts.csv").set_index(
        ["fold", "seconds"], verify_integrity=True)
    def iterator():
        for k, j, ix, te, w, grid, cal, test in batches:
            additional, held = tr.read(root, tag, k, DURATIONS[j], ix, te, w, digests)
            yield k, j, ix, te, w, grid, {**cal, **additional}, {**test, **held}
    return target, iterator()


def forecasts(root, tag):
    target, batches = inputs(root, tag)
    prev = direct(tag, "pilot")
    t, y = target.threshold, target.y
    results = {name:np.full((len(y), 3), np.nan) for name in (*OTHERS, *tr.MODELS)}
    with np.load(root/"predictable_risk"/"pilot"/tag/"predictions.npz") as z:
        results["P153"] = z["P153"].astype(float)
    seen = np.zeros((len(y), 3), int)
    for k, j, ix, te, w, grid, cal, test in batches:
        for name in (*tr.MODELS, "mix", "pool", "quarter", "prior"):
            results[name][te, j] = test[name]
        results[DIRECT][te, j] = reconstruct(prev.loc[k, DURATIONS[j]], test, grid, t)
        np.add.at(seen[:, j], te, 1)
    if np.any(seen != 1) or any(a.shape != seen.shape or not np.isfinite(a).all()
                               for a in results.values()):
        raise ArithmeticError("Incomplete matched pilot estimates")
    log = pd.read_csv(Path("results/predictable_risk/pilot")/f"{tag}_ledger.csv",
                      float_precision="round_trip").set_index("seconds", verify_integrity=True)
    raw = pd.read_csv(Path("results/radial_fit/pilot")/f"{tag}_scores.csv", float_precision="round_trip")
    main = raw[raw.reference == "mix"].set_index(["method", "seconds"], verify_integrity=True)
    tree = pd.read_csv(tr.DEST/f"{tag}_checks.csv", float_precision="round_trip").set_index(
        ["method", "seconds"], verify_integrity=True)
    for j, sec in enumerate(DURATIONS):
        for name, values in results.items():
            err = abs(values[:, j]-y)
            if name == "P153":
                expected = log.loc[sec, ["MAE", "tail_MAE"]].to_numpy(float)
            elif name in tr.MODELS:
                expected = tree.loc[(name, sec), ["mae", "mae_high"]].to_numpy(float)
            elif name == "mix":
                expected = main.loc[(DIRECT, sec), ["base", "base_high"]].to_numpy(float)
            elif name == "pool":
                row = raw[(raw.method == DIRECT) & (raw.seconds == sec) & (raw.reference == name)]
                expected = row[["base", "base_high"]].to_numpy(float).reshape(2)
            else:
                expected = main.loc[(name, sec), ["mae", "mae_high"]].to_numpy(float)
            discrepancy([err.mean(), err[y >= t].mean()], expected)
    return target, results


def compare(target, results, candidates=OTHERS, references=tr.MODELS):
    y, high = target.y, target.y >= target.threshold
    group, event = target.group, target.event
    rows = []
    for j, sec in enumerate(DURATIONS):
        for name in candidates:
            loss = abs(results[name][:, j]-y)
            for ref in references:
                if ref == name:
                    continue
                base = abs(results[ref][:, j]-y)
                d = loss-base
                a, h = jackknife(d, group), jackknife(d[high], group[high])
                da, dh = d.mean(), d[high].mean()
                rows.append(dict(catalogue=target.tag, seconds=sec, threshold=target.threshold,
                    method=name, reference=ref, n=len(y), high=int(high.sum()),
                    groups=a["groups"], groups_high=h["groups"], mae=loss.mean(),
                    high_mae=loss[high].mean(), base=base.mean(), high_base=base[high].mean(),
                    delta=da, delta_high=dh, paired=bool(da <= 0. and dh < 0.),
                    below=d[~high].mean(), event=event_avg(d, event),
                    event_high=event_avg(d[high], event[high]),
                    leave=a["leave_max"], leave_high=h["leave_max"],
                    upper=a["upper_family"], upper_high=h["upper_family"],
                    harmed=int((d[high] > 1.e-9).sum()), improved=int((d[high] < -1.e-9).sum())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+", choices=tuple(THRESHOLDS))
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for tag in args.tags:
            table = compare(*forecasts(args.root, tag))
            table.to_csv(tr.DEST/f"{tag}_paired.csv", index=False, float_format="%.17g")
            print(tag, table.groupby("method").paired.sum().to_dict(), flush=True)
