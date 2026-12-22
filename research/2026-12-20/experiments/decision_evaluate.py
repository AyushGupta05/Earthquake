"""Score sealed predictions without choosing a different model for a dataset or deadline."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import decision_data as data
from experiments import decision_earth as earth, decision_store as store
from experiments import label_panels, tree_reference as tr
from experiments.decision_metrics import Sample
from experiments.metrics import metadata
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.replay_identity import file_id


FINAL = ("P248", "P274")
ABLATE = {"P248":"quarter", "P274":"P274_crps"}
BASES = ("mix", "pool", "catExpandedMAE")
FIELDS = ("support", "scores", "pairs", "checks")


def pairs(names):
    """Every direct challenge to a finalist plus the performance of the fixed controls."""
    if len(set(names)) != len(names) or not set((*FINAL, *BASES, *ABLATE.values())).issubset(names):
        raise ValueError("Missing or duplicate methods")
    return [(a, b) for a in names for b in names
            if a != b and (a in FINAL or b in BASES)]


def write(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    frame.to_csv(tmp, index=False, float_format="%.17g")
    tmp.replace(path)


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def prior(tag, sec, support, scores, paired):
    """Verify earlier aggregate records for both candidates and the matched controls."""
    table = store.DEST/"previous.csv"
    if file_id(table) != tr.ORIGINAL:
        raise ValueError("Changed comparison ledger")
    past = read(table).set_index(["tag", "seconds", "method"], verify_integrity=True)
    comparisons = []
    for method in (*tr.MODELS, *store.WAVE):
        row = past.loc[tag, sec, method]
        if row["records"] != support["n"] or row["high"] != support["high"]:
            raise ArithmeticError("Prior sample mismatch")
        comparisons.append((method, "literature", ("mae", "mae_high"), (row["overall"], row["tail"])))
    for folder, methods in [("mean_stack", ("P268", "anchor", "up16")),
                            ("distance_score", ("P274", "P274_brier", "P274_crps", "P274_signed"))]:
        ref = read(Path("results")/folder/f"{tag}_paired.csv").set_index(
            ["method", "reference", "seconds"], verify_integrity=True)
        for method in methods:
            row = ref.loc[method, "pool", sec]
            if row["n"] != support["n"] or row["high"] != support["high"]:
                raise ArithmeticError("Earlier sample mismatch")
            comparisons.append((method, folder, ("mae", "mae_high"), (row["mae"], row["high_mae"])))
    for name in ("mix", "pool", "quarter"):
        old = name if name != "quarter" else label_panels.SIMPLE
        earlier = label_panels.previous(tag, "pilot")[old, sec]
        comparisons.append(("P248", name, ("delta", "delta_high"), earlier))
    logs = []
    for name, origin, fields, expected in comparisons:
        row = scores[name] if fields[0] == "mae" else paired[name, origin]
        error = np.max(abs(np.array([row[k] for k in fields])-np.asarray(expected, float)))
        if not error <= 1.e-9:
            raise ArithmeticError(f"Earlier result not reproduced: {tag}, {sec}, {name}, {error}")
        logs.append(dict(method=name, ledger=origin, error=error))
    return logs


def evaluate(stage, task, sec, sample, predictions):
    if set(predictions) != set(store.names(stage)):
        raise ValueError("Unmatched forecasts")
    names = store.names(stage)
    key = dict(stage=stage, task=task, seconds=sec)
    support = dict(**key, **sample.support())
    scores = {k:dict(**key, method=k, **sample.summary(predictions[k])) for k in names}
    matched = {(a,b):dict(**key, method=a, reference=b, **sample.paired(predictions[a], predictions[b]))
               for a, b in pairs(names)}
    checks = (prior(task, sec, support, scores, matched) if stage == earth.STAGE else [])
    return dict(support=[support], scores=list(scores.values()), pairs=list(matched.values()),
                checks=[dict(**key, **v) for v in checks])


def export(stage, task, cells):
    for key in FIELDS:
        items = [row for block in cells for row in block[key]]
        if items:
            write(pd.DataFrame(items), store.DEST/stage/f"{task}_{key}.csv")


def load_earth(root, task, requested=None):
    roles, _, _ = earth.fresh_split.prepare(root, task, "pilot")
    uid = earth.fresh.check(root/"fresh"/"pilot"/task, task, "pilot", roles, root/task)
    y, fold, event, group = metadata(root/task, task)
    sample = Sample(y, THRESHOLDS[task], group, event, 30)
    for sec in DURATIONS:
        points = {k:np.full(len(y), np.nan)
                  for k in (store.names(earth.STAGE) if requested is None else requested)}
        seen = np.zeros(len(y), dtype=int)
        for role in roles:
            te = role.test
            np.testing.assert_array_equal(te, np.flatnonzero(fold == role.testfold))
            identity = earth.identity(task, role, sec, uid)
            arrays = store.read(earth.STAGE, earth.label(task, role.testfold, sec), te, identity,
                                requested=requested)
            for k, v in arrays.items():
                points[k][te] = v
            np.add.at(seen, te, 1)
            del arrays
        if np.any(seen != 1):
            raise ValueError("Missing or repeated records")
        yield sec, sample, points
        del points


def earthquakes(root, task):
    cells = []
    for sec, sample, points in load_earth(root, task):
        cells.append(evaluate(earth.STAGE, task, sec, sample, points))
        print(task, sec, "checked", flush=True)
        del points
    export(earth.STAGE, task, cells)


def shift():
    store.seal("shuffle")
    for stage in data.STAGES:
        for task in data.SOURCES:
            a = data.load(task, stage)
            points = store.read(stage, task, a.source_rows[a.test], a.pins())
            s = Sample(a.y[a.test], a.threshold, a.groups[a.test], family=8)
            cell = evaluate(stage, task, 0, s, points)
            for key in ("fit", "cal"):
                ix = getattr(a, key)
                high = a.y[ix] >= a.threshold
                cell["support"][0].update({key+"_n":len(ix), key+"_high":int(high.sum()),
                                            key+"_prevalence":float(high.mean()),
                                            key+"_blocks":len(np.unique(a.groups[ix])),
                                            key+"_high_blocks":len(np.unique(a.groups[ix][high]))})
            export(stage, task, [cell])
            print(stage, task, "checked", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="+", choices=("shift", *THRESHOLDS))
    parser.add_argument("--root", type=Path, default=Path(".cache"), help="Earthquake inputs")
    args = parser.parse_args()
    for name in args.tasks:
        if name == "shift":
            shift()
        else:
            earthquakes(args.root, name)
