"""P251. From prepared P67 inputs to P248 with a single command."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from experiments.fresh_fit import read, token, write
from experiments.fresh_pipeline import commands, preflight
from experiments.fresh_split import BUDGETS
from experiments.fresh_summary import DATASETS
from experiments.grid_model import BASES, TARGETS
from experiments.replay import DURATIONS
from experiments.replay_identity import file_id


def jobs(a, tag, dest, models):
    if a.trained is None:
        train, _, _ = commands(a, tag)
        train[train.index("--phase")+1] = "primary" if a.primary_only else "both"
        yield train
    score = [sys.executable, "-m", "experiments.grid_eval", tag, "--scale", a.scale,
             "--root", str(a.root), "--study", str(a.study), "--checkpoints", str(models),
             "--dest", str(dest), "--samples", str(a.samples)]
    if a.primary_only:
        score.append("--primary-only")
    if a.verify_from:
        score.extend(("--verify-from", str(a.verify_from)))
    yield score


def validate(a, tag, loc, models, plan):
    info = read(loc/"status.json")
    cfg = read(models/a.scale/tag/"run.json")
    n = sum(r["test"] for r in plan)
    if (not info["complete"] or info["tag"] != tag or info["scale"] != a.scale
            or info["matched"] != (not a.primary_only) or info["rows"] != n
            or cfg["assignment"] != plan or info["run"] != token(cfg)
            or info["predictions"] != file_id(loc/"points.npz")):
        raise ValueError("Run or prediction manifest mismatch")
    expected = {"station.csv", "checks.csv", *(f"rule_{k}.json.gz" for k in range(5))}
    if a.verify_from:
        expected.add("agreement.csv")
    if a.scale != "smoke":
        expected.add("scores.csv")
    if set(info["outputs"]) != expected or any(
            file_id(loc/k) != info["outputs"][k] for k in expected):
        raise ValueError("Output manifest mismatch")
    stats = pd.read_csv(loc/"station.csv")
    count = stats.groupby(["fold", "seconds"]).size()
    if (len(count) != 15 or not (count == a.samples).all()
            or set(stats.fold) != set(range(5)) or set(stats.seconds) != set(DURATIONS)
            or not np.isfinite(stats[[*TARGETS, "mix", "pool", "ms"]]).all().all()):
        raise ValueError("Incomplete station checks")
    return info


def summarize(scores, tags, matched):
    bases = (*BASES, "free15") if matched else BASES
    rows = scores[(scores.method == TARGETS[0]) & scores.reference.isin(bases)]
    expected = {(tag, d, b) for tag in tags for d in DURATIONS for b in bases}
    current = list(zip(rows.catalogue, rows.seconds, rows.reference, strict=True))
    if len(rows) != len(expected) or set(current) != expected:
        raise ValueError("Missing or repeated test")
    if (not np.isfinite(rows[["d_MAE", "d_tail", "MAE", "tail_MAE"]]).all().all()
            or not np.array_equal(rows.point_pass, (rows.d_MAE <= 0.) & (rows.d_tail < 0.))):
        raise ValueError("Invalid paired decision")
    out = rows[["catalogue", "seconds", "MAE", "tail_MAE", "reference", "d_MAE",
                "d_tail", "point_pass", "family_pass", "band_pass"]].copy()
    core = out[out.reference.isin(("mix", "pool"))]
    joint = core.groupby(["catalogue", "seconds"]).point_pass.all()
    return out, dict(passes=int(joint.sum()), comparisons=len(joint),
                     all_five_pass=bool(set(tags) == set(DATASETS) and joint.all()))


def run(a):
    if a.verify_from and a.scale == "smoke":
        raise ValueError("Smoke runs do not validate earlier benchmark results")
    if not a.tags or not set(a.tags) <= set(DATASETS) or len(set(a.tags)) != len(a.tags):
        raise ValueError("Use distinct known datasets")
    if a.check_only:
        preflight(a)
        return
    models = a.trained if a.trained is not None else a.work/"checkpoints"
    stage = "primary" if a.primary_only else "matched"
    dest = a.work/"grid"/a.scale/stage/"-".join(a.tags)
    dest.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", PYTHONUNBUFFERED="1")
    status = dict(complete=False, protocol=251, scale=a.scale, stage=stage,
                  tags=list(a.tags), forecasts={}, verified_prior=bool(a.verify_from))
    marker = dest/"status.json"
    with (a.work/".pipeline").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(marker, status)
        plan = preflight(a)
        scores = []
        for tag in a.tags:
            for command in jobs(a, tag, dest, models):
                print(tag, command[2], flush=True)
                subprocess.run(command, check=True, env=env)
            status["forecasts"][tag] = validate(a, tag, dest/tag, models, plan[tag])
            write(marker, status)
            if a.scale != "smoke":
                scores.append(pd.read_csv(dest/tag/"scores.csv", float_precision="round_trip"))
        if scores:
            frame, report = summarize(pd.concat(scores, ignore_index=True), a.tags,
                                      not a.primary_only)
            frame.to_csv(dest/"comparison.csv", index=False, float_format="%.17g")
            status["comparison"] = file_id(dest/"comparison.csv")
            status.update(report)
            print(frame.to_string(index=False), flush=True)
            print(report, flush=True)
        status["complete"] = True
        write(marker, status)
        print("Complete", marker, flush=True)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=Path("../../tailrisk"))
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--work", type=Path, default=Path(".cache/reproduction"))
    p.add_argument("--scale", choices=tuple(BUDGETS), required=True)
    p.add_argument("--tags", choices=DATASETS, nargs="+", default=DATASETS)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--host", action="store_true")
    p.add_argument("--check-only", action="store_true", help="Check sources, inputs and splits")
    p.add_argument("--primary-only", action="store_true", help="Omit the extra free mixture fits")
    p.add_argument("--trained", type=Path, help="Already trained P67 root. Skip neural training")
    p.add_argument("--verify-from", type=Path, help="Optional prior P248 root, for verification only")
    return p.parse_args()


if __name__ == "__main__":
    run(arguments())
