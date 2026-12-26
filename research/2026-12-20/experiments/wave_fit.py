"""Fold-local training only. Scoring and model choice are not available here."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

from experiments import wave_design as wd, wave_store as ws, wave_heads as wh
from experiments import wave_features as wf, wave_pairs as wp
from experiments import decision_verify as prior
from experiments.local_fit import digest_array

RAW = ("X", "F")
PRIMARY = (*wd.ARMS, "center", *RAW)
HISTORICAL = ("catExpandedMAE", "catExpandedRMSE", "mix", "pool", "P248", "P274")


def check_history(identity, tag, role, sec):
    expected = dict(task=tag, stage="earthquake", seconds=int(sec), fold=int(role.testfold),
                    threshold=float(wd.THRESHOLDS[tag]), fit=digest_array(role.train),
                    cal=digest_array(role.panel), weights=digest_array(role.weights),
                    test=digest_array(role.test))
    if any(identity.get(k) != v for k, v in expected.items()):
        raise ValueError("Historical baseline role, weight or threshold mismatch")


def historical(tag, role, sec):
    key = f"{tag}_f{role.testfold}_s{sec}"
    meta = prior.read(prior.PUBLIC / "earthquake" / (key + ".json"))
    check_history(meta["identity"], tag, role, sec)
    saved = dict(prior.predictions("earthquake", key, role.test, set(HISTORICAL)))
    if set(saved) != set(HISTORICAL):
        raise ValueError("Incomplete historical comparisons")
    return saved


def arrays(view, s, mode, extra):
    """Construct training matrix and stream the validation-free outer queries."""
    train = s.train
    x = view.features(train, mode)
    if extra is not None:
        if extra.ndim != 2 or len(extra) != len(train)+len(s.t) or not np.isfinite(extra).all():
            raise ValueError("Malformed cross-fit values")
        x = np.column_stack((x, extra[:len(train)]))

    def batches():
        for i in range(0, len(s.t), 16384):
            v = view.features(s.t[i:i+16384], mode)
            if extra is not None:
                j = len(train)+i
                v = np.column_stack((v, extra[j:j+len(v)]))
            yield v
    return x, batches()


def finish(path, settings, pred, log, start):
    result = ws.save(path, settings, pred, log, start)
    print("saved", settings["tag"], settings["fold"], settings["seconds"], settings["lane"],
          round(result["elapsed"], 2), result["sha256"][:12], flush=True)
    return pred, result


def existing(path, settings):
    # The first pilot and one raw job started before the launcher's historical
    # identity guard. All 75 archive identities were independently rechecked.
    # Only those two launcher hashes are interchangeable. Inputs, model code,
    # rows, weights, features and private file hashes must still match exactly.
    if (path / "record.json").exists():
        current = settings["source"]["wave_fit"]
        previous = json.loads((path / "record.json").read_text())["identity"]["source"]["wave_fit"]
        if current != previous:
            versions = json.loads(Path("results/wave/launchers.json").read_text())
            early = settings["lane"].startswith(("embed_", "pilot_")) or (
                settings["tag"] == "geofon" and settings["lane"] in ("A_X", "A_F"))
            if early and previous == versions["initial"] and current == versions["checked"]:
                settings = {**settings, "source": {**settings["source"], "wave_fit": previous}}
    return ws.start_run(path, settings)


def embedding(out, data, f, view, s, plan, arm, code):
    lane = "embed_" + s.budget + "_" + arm
    path = ws.location(out, data.tag, f, view.sec, lane)
    settings = ws.identity(data, f, view, s, lane, code)
    settings["pair_ids"] = {str(key): [digest_array(v.rows), digest_array(v.ids(arm))]
                            for key, v in plan.items()}
    done = existing(path, settings)
    if done is None:
        start = monotonic()
        z, logs = wp.encode(view, s, plan, arm, path)
        done = finish(path, settings, dict(z=z), logs, start)
    arrays, meta = done
    return arrays["z"], meta["sha256"]


def head(out, data, f, view, s, arm, extra, dependency, code, pilot):
    if pilot and arm not in wd.ARMS:
        raise ValueError("Pilot outside matched arms")
    lane = ("pilot_" + s.budget + "_" if pilot else "A_") + arm
    path = ws.location(out, data.tag, f, view.sec, lane)
    settings = ws.identity(data, f, view, s, lane, code)
    settings["dependency"] = dependency
    old = historical(data.tag, data.roles[f], view.sec) if arm == "X" else None
    cached = existing(path, settings)
    if cached is not None:
        if old is not None:
            for field in ("mae", "rmse"):
                np.testing.assert_array_equal(cached[0][field], old["catExpanded"+field.upper()])
        return
    start = monotonic()
    mode = "X" if arm == "X" else "F"
    fields = ("pilot",) if pilot else (wh.PART if arm == "center" else wh.FULL)
    if arm == "X":
        # X has exactly the same 4201 models in the archived expanded panel.
        # Refit both once per catalogue at 1 s as an additional identity check.
        if f or view.sec != 1:
            fields = ("repeat", "tilt")
    x, batches = arrays(view, s, mode, extra)
    pred, log = wh.readout(x, data.y[s.train], s.weights, data.threshold, batches, path, fields)
    if old is not None:
        for field in ("mae", "rmse"):
            original = old["catExpanded"+field.upper()]
            if field in pred:
                np.testing.assert_array_equal(pred[field], original)
            pred[field] = original
        log["refit_4201"] = bool(not f and view.sec == 1)
    if any(a.shape != s.t.shape for a in pred.values()):
        raise ArithmeticError("Mismatch in held-out counts")
    finish(path, settings, pred, log, start)


def run(data, out, f, v, s, stage, code):
    if s.budget != "full" and stage != "pilot":
        raise ValueError("Reduced budget only for the controlled scarcity study")
    if stage == "raw":
        for arm in RAW:
            head(out, data, f, v, s, arm, None, None, code, False)
        return
    plan = wd.plan(data, s)
    for arm in wd.ARMS:
        z, key = embedding(out, data, f, v, s, plan, arm, code)
        head(out, data, f, v, s, arm, z, key, code, stage == "pilot")
        if stage == "primary" and arm == "pair":
            head(out, data, f, v, s, "center", z[:, :2], key, code, False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=wd.SPLITS)
    parser.add_argument("--root", type=Path, default=wf.ROOT)
    parser.add_argument("--out", type=Path, default=wf.OUT)
    parser.add_argument("--study", type=Path, default=Path("../../tailrisk"))
    parser.add_argument("--stage", required=True, choices=("pilot", "raw", "primary"))
    parser.add_argument("--budgets", nargs="+", choices=wd.BUDGETS, default=["full"])
    parser.add_argument("--folds", nargs="+", type=int, choices=range(5), default=list(range(5)))
    parser.add_argument("--seconds", nargs="+", type=int, choices=(1, 3, 5), default=[1, 3, 5])
    args = parser.parse_args()
    files = wf.sources(args.root, args.tag, args.study)
    data = wd.dataset(args.root, args.tag)
    code = ws.signature(("wave_pairs", "wave_fit"))
    for view in ws.views(data, args.root, args.out, files, args.seconds):
        for budget in args.budgets:
            for f in args.folds:
                s = wd.sample(data, f, budget)
                run(data, args.out, f, view, s, args.stage, code)


if __name__ == "__main__":
    main()
