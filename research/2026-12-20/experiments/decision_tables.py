"""Aggregate decisions without pooling different physical units or changing the test family."""
from __future__ import annotations

import argparse
from itertools import product

import numpy as np
import pandas as pd

from experiments import decision_evaluate as ev, decision_store as store
from experiments import decision_data as data, decision_earth as earth
from experiments.decision_metrics import passes
from experiments.replay import DURATIONS, THRESHOLDS


INDEX = ["task", "seconds"]


def read_stage(stage):
    tasks = tuple(THRESHOLDS) if stage == earth.STAGE else tuple(data.SOURCES)
    seconds = DURATIONS if stage == earth.STAGE else (0,)
    path = store.DEST/stage
    def read(suffix):
        return pd.concat([ev.read(path/f"{task}_{suffix}.csv") for task in tasks], ignore_index=True)
    support, scores, pairs = map(read, ("support", "scores", "pairs"))
    methods = store.names(stage)
    cells = set(product(tasks, seconds))
    for frame, keys, size in ((support, [], 1), (scores, ["method"], len(methods)),
                              (pairs, ["method", "reference"], len(ev.pairs(methods)))):
        if (frame.duplicated(INDEX+keys).any() or not (frame.stage == stage).all()
                or set(frame.groupby(INDEX).size().index) != cells
                or not (frame.groupby(INDEX).size() == size).all()):
            raise ArithmeticError("Incomplete or repeated metric rows")
    checks = []
    for item in tasks if stage == earth.STAGE else ["shift"]:
        checks.append(ev.read(store.DEST/"verification"/(item+".csv")))
    independent = pd.concat(checks, ignore_index=True)
    independent = independent[independent.stage == stage]
    if (set(independent.groupby(INDEX).size().index) != cells
            or len(independent) != len(cells) or not (independent.methods == len(methods)).all()
            or not (independent.comparisons == 8).all() or not (independent.changed == 0).all()):
        raise ArithmeticError("Need independent verification before reporting")
    pairs = pairs.merge(support[INDEX+["n", "high"]], on=INDEX, validate="many_to_one")
    for df in (pairs, scores):
        if set(df.method) != set(methods):
            raise ArithmeticError("Missing comparator")
    flags = (pairs.delta <= 0.) & (pairs.delta_high < 0.)
    if not np.array_equal(pairs.paired, flags):
        raise ValueError("Inconsistent stored decision")
    return support, scores, pairs


def percentage(part, suffix=""):
    w = part.high if suffix else part.n
    if np.any(w <= 0.):
        return np.nan
    base = np.sum(w*part["base"+suffix])
    if base <= 0.:
        return np.nan
    return float(100.*np.sum(w*part["delta"+suffix])/base)


def comparison(stage, sub):
    """Each subtable concerns one method pair. Also count switches in basic arithmetic."""
    p = sub.paired
    values = dict(cells=len(p), supported=int((sub.high > 0).sum()), passes=int(p.sum()),
                  all_nonincrease=int((sub.delta <= 0.).sum()), high_better=int((sub.delta_high < 0.).sum()),
                  survives=int(sub.survives.sum()), family=int(sub.family_pass.sum()),
                  blocks=int(((sub.equal <= 0.) & (sub.equal_high < 0.)).sum()),
                  finite_precision_changes=int((sub.f32_pass != p).sum()),
                  different_means_changes=int((sub.different_means != p).sum()),
                  compensated_changes=int((sub.compensated != p).sum()))
    for tail in ("", "_high"):
        v = sub["percent"+tail].to_numpy(float)
        values["mean_pct"+tail] = v.mean()
        values["median_pct"+tail] = np.median(v)
        if stage == earth.STAGE:
            values["pooled_pct"+tail] = percentage(sub, tail)
    if stage == earth.STAGE:
        values["events"] = int(((sub.event <= 0.) & (sub.event_high < 0.)).sum())
    return values


def decisions(stage, pairs):
    rows = []
    for (task, sec, name), a in pairs[pairs.method.isin(ev.FINAL)].groupby([*INDEX, "method"]):
        part = a.set_index("reference", verify_integrity=True)
        bases = part.loc[list(ev.BASES)]
        without = ev.ABLATE[name]
        flags = bases.paired
        valid = bases.high.iloc[0] > 0.
        rows.append(dict(stage=stage, task=task, seconds=sec, method=name,
                         supported=valid, mae=bases.mae.iloc[0], mae_high=bases.mae_high.iloc[0],
                         both=bool(flags.iloc[:2].all()), principal=bool(flags.all()),
                         robust=bool(bases.survives.all()), family=bool(bases.family_pass.all()),
                         ablation=without, added=bool(part.at[without, "paired"]),
                         **{b:bool(flags[b]) for b in ev.BASES}))
    return pd.DataFrame(rows)


def simultaneous(frame):
    """Same selected method everywhere, with the thresholds set before the runs."""
    items = []
    for name in ev.FINAL:
        d = frame[frame.method == name]
        ec = d[d.stage == earth.STAGE]
        tc = d[d.stage == "time"]
        if (len(ec) != 15 or len(tc) != 4 or ec.duplicated(INDEX).any()
                or tc.duplicated(INDEX).any()):
            raise ValueError("Incomplete flagship or chronological evidence")
        controls = bool(ec.added.sum() >= 8 and tc.added.sum() >= 3)
        supported = bool(ec.supported.all() and tc.supported.all())
        primary = bool(ec.principal.all() and tc.principal.all())
        robust = bool(ec.robust.all() and tc.robust.all())
        items.append(dict(method=name, quake=int(ec.principal.sum()), time=int(tc.principal.sum()),
                          quake_added=int(ec.added.sum()), time_added=int(tc.added.sum()),
                          supported=supported, every_cell=primary, robust=robust,
                          component=controls, qualifies=supported and primary and robust and controls))
    return pd.DataFrame(items)


def summarize(stage):
    support, scores, pairs = read_stage(stage)
    summary = []
    for (method, ref), part in pairs.groupby(["method", "reference"]):
        summary.append(dict(stage=stage, method=method, reference=ref, **comparison(stage, part)))
    verdict = decisions(stage, pairs)
    if len(verdict) != len(support)*len(ev.FINAL):
        raise ArithmeticError("Missing finalist")
    # Independent arithmetic cannot redefine decisions using rounded differences.
    for row in pairs[pairs.method.isin(ev.FINAL)].itertuples():
        if passes(row.delta, row.delta_high) != row.paired:
            raise ValueError("Paired sign changed")
    keys = ["stage", "task", "seconds", "method", "reference", "mae", "mae_high",
            "base", "base_high", "delta", "delta_high", "percent", "percent_high",
            "paired", "survives", "family_pass", "harmed", "helped", "unchanged"]
    take = pairs.method.isin(ev.FINAL) & pairs.reference.isin([*ev.BASES, *ev.ABLATE.values(), "P268"])
    main = pairs.loc[take, keys]
    directory = store.DEST/"tables"
    for k, df in (("support", support), ("summary", pd.DataFrame(summary)), ("decision", verdict),
                  ("headline", main), ("metrics", scores)):
        ev.write(df, directory/f"{stage}_{k}.csv")
    return verdict


def joint():
    paths = [store.DEST/"tables"/f"{stage}_decision.csv" for stage in (earth.STAGE, "time")]
    return simultaneous(pd.concat([ev.read(p) for p in paths], ignore_index=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+", choices=(*store.MODES, "joint"))
    args = parser.parse_args()
    for mode in args.stages:
        if mode == "joint":
            result = joint()
            ev.write(result, store.DEST/"tables"/"joint.csv")
            print(result.to_string(index=False))
        else:
            frame = summarize(mode)
            print(mode, frame.groupby("method")[["both", "principal", "robust", "added"]].sum())
