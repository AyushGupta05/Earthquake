"""P90. Single-prefix minimax residual study with sequence-level splits."""
import argparse
import gzip
import json
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.compact import keys, write
from experiments.cost_audit import save
from experiments.coverage_audit import study_sample
from experiments.cut_residual import Calibrator, calibrate, covariates, evaluate
from experiments.decision import CUTOFF
from experiments.peer import motion
from experiments.progress_audit import endpoints, score
from experiments.prox_audit import predictor
from experiments.replay import DURATIONS, THRESHOLDS
from experiments.replay_identity import file_id
from experiments.time_audit import STAGES, assignments, bank_data, triplet


def verify_split(ctx, role):
    ix, te, fold = role.panel, role.test, role.testfold
    if (not len(ix) or not len(te) or np.any(ctx["fold"][te] != fold)
            or np.any(ctx["fold"][ix] == fold) or np.unique(te).size != len(te)
            or np.unique(ix).size != len(ix)
            or np.intersect1d(ctx["seq"][ix], ctx["seq"][te]).size):
        raise ValueError("Incorrect evaluation fold or calibration sequence leakage")


def load_model(file, tag, stage, fold, seconds, owner, fast=False):
    with gzip.open(file, "rt") as source:
        saved = json.load(source)
    if (saved["catalogue"], saved["stage"], saved["fold"], saved["seconds"],
            saved["owner"]) != (tag, stage, fold, seconds, owner):
        raise ValueError("P90 model does not match this bank, fold and deadline")
    return Calibrator.restore(saved["decision"], fast)


def run(root, original, dest, tag, stage):
    start = monotonic()
    ctx, refs, ctrl = endpoints(root, tag, stage)
    t = CUTOFF[tag]
    three = stage.startswith("three-")
    scale = stage.removeprefix("three-")
    scale = "archive" if scale == "prefix" else scale
    roles, uid = assignments(root, tag, ctx, t, scale)
    path = root/tag
    folder = path/("mixgame_"+stage)
    folder.mkdir(exist_ok=True)
    spec, static = study_sample(tag, root, ctx)
    src = root/tag.split("_")[0]
    extra, _ = motion(src, len(static))
    with np.load(src/"meta.npz") as z:
        sites = keys(z["station"], z["family"])
    with np.load(path/("deadline_"+stage)/"predictions.npz") as z:
        np.testing.assert_array_equal(z["mix"], refs["mix"])
        refs.update(P82=z["P82"], P78=z["prior"])
    out, records = {}, []
    counts = np.zeros_like(refs["mix"], dtype=np.int16)
    for role in roles:
        verify_split(ctx, role)
        ix, te, k = role.panel, role.test, role.testfold
        training, held = (triplet(root, tag, scale, role) if three else
                    bank_data(root, tag, role, scale, refs["mix"], refs["eqdgr"], uid))
        policy, owner = predictor(root, original, tag, stage, k)
        train_p, _, train_r, train_e = training
        test_p, test_r, test_e = held
        if not three:
            np.testing.assert_array_equal(test_e, refs["eqdgr"][te])
        for j, d in enumerate(DURATIONS):
            result = policy.epochs[d].estimate(train_p[:, j], train_r[:, j], static[ix],
                        spec[ix, j], extra[ix, j], sites[ix], policy.g, True)
            a = result["P58"]
            x = covariates(a, result["P58_anchor"], result["P58_tilt"], train_r[:, j],
                        train_e[:, j], train_p[:, j], t, static[ix], spec[ix, j], extra[ix, j])
            frozen, plain, methods, fits, info = calibrate(a, x, ctx["y"][ix], role.weights,
                                                            ctx["seq"][ix], t)
            label = dict(catalogue=tag, stage=stage, fold=k, seconds=d, owner=owner)
            file = folder/f"f{k}_{d}.json.gz"
            write(file, dict(**label, decision=frozen))
            replay = load_model(file, tag, stage, k, d, owner, False)
            # Apply the learned objects to this one prefix, without test labels.
            baseline = ctrl["full"][te, j]
            z = covariates(baseline, ctrl["anchor"][te, j], ctrl["tilt"][te, j],
                         test_r[:, j], test_e[:, j], test_p[:, j], t,
                         static[te], spec[te, j], extra[te, j])
            forecasts, checks = evaluate(baseline, z, frozen, plain, methods, True)
            sample = np.linspace(0, len(te)-1, min(len(te), 12), dtype=int)
            direct = np.array([replay.predict(baseline[i:i+1], z[i:i+1])[0] for i in sample])
            diff = float(np.max(abs(direct-forecasts["P90"][sample])))
            if not np.isfinite(diff) or diff > 1.e-10:
                raise ArithmeticError("Single-row decision does not match the batch")
            for name, values in forecasts.items():
                if name not in out:
                    out[name] = np.full_like(refs["mix"], np.nan, dtype=float)
                out[name][te, j] = values
            counts[te, j] += 1
            facts = dict(**label, **info, **checks, test=len(te), single=diff,
                         sha256=file_id(file))
            for name, line in fits.items():
                records.append(dict(**facts, method=name, **line))
            print(tag, stage, k, d, round(fits["P90"]["gap"], 6), round(monotonic()-start, 2),
                  flush=True)
        del train_p, train_r, train_e, test_p, test_r, test_e, training, held
    if (counts != 1).any():
        raise ValueError("Incomplete evaluation")
    save(folder, "predictions", mix=refs["mix"], base=ctrl["full"], P90=out["P90"])
    score(tag, stage, ctx, refs, out, dest/stage, ("P90",))
    pd.DataFrame(records).to_csv(dest/stage/f"{tag}_design.csv", index=False, float_format="%.16g")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags", nargs="+", choices=(*THRESHOLDS, "ceed_local"))
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--original", type=Path, default=Path("results"))
    p.add_argument("--dest", type=Path, default=Path("results/mixgame"))
    p.add_argument("--stage", choices=STAGES, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        for catalogue in args.tags:
            run(args.root, args.original, args.dest, catalogue, args.stage)
