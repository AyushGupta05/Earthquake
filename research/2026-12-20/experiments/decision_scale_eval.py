"""Score the secondary scale comparison and verify it from independently assembled arrays."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import decision_evaluate as ev, decision_scale as fit, decision_verify as dv
from experiments import decision_store as store
from experiments.decision_earth import label
from experiments.decision_metrics import Sample
from experiments.metrics import metadata
from experiments.replay import DURATIONS, THRESHOLDS


STAGE = fit.STAGE


def evaluate(tag, sec, sample, points):
    names = fit.methods(tag)
    if set(names) != set(points):
        raise ValueError("Incomplete scale evaluations")
    keys = dict(stage=STAGE, task=tag, seconds=sec)
    scores = [dict(**keys, method=k, **sample.summary(points[k])) for k in names]
    pairs = [dict(**keys, method=a, reference=b, **sample.paired(points[a], points[b]))
             for a, b in ev.pairs(names)]
    return dict(support=[dict(**keys, **sample.support())], scores=scores, pairs=pairs, checks=[])


def score(root, tag):
    fit.replay_ok(root)
    roles, trained, uid, old, _, _ = fit.sources(root, tag)
    heads = {r.testfold:fit.load_heads(trained, uid, r, tag)[1] for r in roles}
    y, _, event, group = metadata(root/tag, tag)
    sample = Sample(y, THRESHOLDS[tag], group, event, 30)
    cells = []
    for j, sec in enumerate(DURATIONS):
        out = {k:np.full(len(y), np.nan) for k in fit.methods(tag)}
        seen = np.zeros(len(y), dtype=int)
        for role in roles:
            key = label(tag, role.testfold, sec)
            part = fit.read(key, fit.identity(tag, role, sec, uid, heads[role.testfold]), role.test)
            if tag == "geofon":
                fit.compare_pilot(tag, key, role.test, part, False)
            for k, v in part.items():
                out[k][role.test] = v
            np.add.at(seen, role.test, 1)
        if not (seen == 1).all():
            raise ArithmeticError("Missing or overlapping test forecasts")
        for k in old:
            alias = {v:name for name, v in fit.ORIGINAL.items()}.get(k, k)
            np.testing.assert_array_equal(old[k][:, j], out[alias])
        cells.append(evaluate(tag, sec, sample, out))
        print(tag, sec, "compared", flush=True)
    ev.export(STAGE, tag, cells)


def arithmetic(tag, sec, frame, checks):
    """Record either sign crossing, even if the joint decision is unchanged."""
    cell = frame[(frame.task == tag) & (frame.seconds == sec)]
    data = cell.set_index(["method", "reference"], verify_integrity=True)
    rows = []
    for pair, result in checks.items():
        values = dict(task=tag, seconds=sec, method=pair[0], reference=pair[1])
        for key in ("delta", "delta_high"):
            a, b = data.at[pair, key], result[key]
            if not np.isfinite([a, b]).all():
                raise ArithmeticError("Undefined principal contrast")
            values.update({key:a, key+"_second":b, key+"_changed":np.sign(a) != np.sign(b)})
        rows.append(values)
    return rows


def verify(root, tag):
    with np.load(root/tag/"meta.npz", allow_pickle=False) as m:
        y, fold, group = m["mag"].astype(float), m["fold"], m["cluster"]
    records, changes = [], []
    saved = ev.read(store.DEST/STAGE/f"{tag}_pairs.csv")
    for sec in (1, 3, 5):
        arrays = {k:np.full(len(y), np.nan) for k in fit.methods(tag)}
        for k in range(5):
            rows = np.flatnonzero(fold == k)
            for key, pred in dv.predictions(STAGE, f"{tag}_f{k}_s{sec}", rows):
                arrays[key][rows] = pred
        if any(not np.isfinite(v).all() for v in arrays.values()):
            raise ValueError("Partial scale coverage")
        stats = dv.independent(y, dv.EARTH[tag], group, arrays.items(), 30)
        rows = arithmetic(tag, sec, saved, stats[1])
        changes.extend(rows)
        ev.write(pd.DataFrame(changes), store.DEST/STAGE/f"{tag}_arithmetic.csv")
        record = dv.reconcile(STAGE, tag, sec, y, dv.EARTH[tag], group, *stats)
        record["sign_changes"] = sum(r["delta_changed"]+int(r["delta_high_changed"]) for r in rows)
        records.append(record)
    ev.write(pd.DataFrame(records), store.DEST/"verification"/f"scale_{tag}.csv")
    print(tag, "independent scale verification complete", flush=True)


def contrast(pilot, larger, tag):
    """Track every contrast shared by both sizes, including zero crossings."""
    keys = ["task", "seconds", "method", "reference"]
    fields = [*keys, "delta", "delta_high", "paired", "survives"]
    pilots = pilot[fields]
    match = larger[fields].merge(pilots, on=keys, how="inner", suffixes=("", "_pilot"),
                                 validate="one_to_one")
    required = set(ev.pairs([k for k in fit.methods(tag) if k not in ("eqdgr", "free15")]))
    for sec in DURATIONS:
        one = match[match.seconds == sec]
        if set(zip(one.method, one.reference)) != required or not (one.task == tag).all():
            raise ValueError("Inconsistent pilot comparisons")
    if len(match) != len(required)*len(DURATIONS):
        raise ValueError("Missing or repeated deadlines")
    for suffix in ("", "_pilot"):
        d, h = match["delta"+suffix], match["delta_high"+suffix]
        if (not np.isfinite([d, h]).all()
                or not np.array_equal((d <= 0.) & (h < 0.), match["paired"+suffix])):
            raise ArithmeticError("Unmatched paired signs")
    for field in ("delta", "delta_high"):
        match[field+"_sign_change"] = np.sign(match[field]) != np.sign(match[field+"_pilot"])
    match["decision_change"] = match.paired != match.paired_pilot
    decisions = []
    for method in ev.FINAL:
        for sec in DURATIONS:
            part = match[(match.method == method) & (match.seconds == sec)].set_index("reference")
            refs = part.loc[list(ev.BASES)]
            row = dict(task=tag, method=method, seconds=sec, ablation=ev.ABLATE[method])
            for suffix in ("", "_pilot"):
                row["all_three"+suffix] = bool(refs["paired"+suffix].all())
                row["robust"+suffix] = bool(refs["survives"+suffix].all())
                row["both"+suffix] = bool(refs["paired"+suffix].iloc[:2].all())
                row["added"+suffix] = bool(part.at[ev.ABLATE[method], "paired"+suffix])
            decisions.append(row)
    return match, pd.DataFrame(decisions)


def check_contrasts(tag, sec, sample, forecasts, frame):
    """Recompute every field used to report a change, including deletion outcomes."""
    keys = ["method", "reference"]
    one = frame[(frame.task == tag) & (frame.seconds == sec)].set_index(keys, verify_integrity=True)
    for a, b in ev.pairs(list(forecasts)):
        row = sample.paired(forecasts[a], forecasts[b])
        for key in ("delta", "delta_high", "paired", "survives"):
            if one.at[(a, b), key] != row[key]:
                raise ArithmeticError(f"Stale comparison for {a} and {b} at {sec} s")


def changes(root, tag):
    path = store.DEST
    checked = ev.read(path/"verification"/(tag+".csv"))
    if (len(checked) != 3 or set(checked.seconds) != set(DURATIONS) or not (checked.task == tag).all()
            or not (checked.stage == "earthquake").all() or not (checked.changed == 0).all()):
        raise ValueError("Require prior pilot validation")
    for key in ("n", "high", "threshold", "blocks", "high_blocks", "events", "high_events"):
        prior, large = [ev.read(path/folder/f"{tag}_support.csv").set_index("seconds")[key]
                        for folder in ("earthquake", STAGE)]
        pd.testing.assert_series_equal(prior.sort_index(), large.sort_index())
    pilot = ev.read(path/"earthquake"/f"{tag}_pairs.csv")
    larger = ev.read(path/STAGE/f"{tag}_pairs.csv")
    names = [k for k in fit.methods(tag) if k not in ("eqdgr", "free15")]
    for sec, sample, forecasts in ev.load_earth(root, tag, requested=names):
        check_contrasts(tag, sec, sample, forecasts, pilot)
    signs, joint = contrast(pilot, larger, tag)
    ev.write(signs, path/STAGE/f"{tag}_contrasts.csv")
    ev.write(joint, path/STAGE/f"{tag}_joint.csv")
    print(tag, joint.groupby("method")[["both", "all_three", "robust", "added"]].sum(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=fit.TAGS)
    args = parser.parse_args()
    folder = Path(".cache")
    score(folder, args.tag)
    verify(folder, args.tag)
    changes(folder, args.tag)
