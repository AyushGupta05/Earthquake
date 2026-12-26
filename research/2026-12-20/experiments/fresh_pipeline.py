"""One-command P67 training, matched controls, single-station replay and strict summary."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from experiments.fresh_files import constants, inventory
from experiments.fresh_fit import read, token, write
from experiments.fresh_split import BUDGETS, prepare
from experiments.fresh_summary import DATASETS, screen
from experiments.manifest import fingerprint
from experiments.replay_identity import file_id


def commands(a, tag):
    base = ["--scale", a.scale, "--root", str(a.root), "--out", str(a.work/"checkpoints")]
    result = [*base, "--dest", str(a.work/"reports")]
    match = [sys.executable, "-m"]
    train = [*match, "experiments.fresh_fit", str(a.study), tag, *base, "--phase", "both",
             "--device", a.device, "--threads", str(a.threads)]
    if a.host:
        train.append("--host")
    score = [*match, "experiments.fresh_score", tag, *result]
    station = [*match, "experiments.fresh_station", str(a.study), tag, *result,
               "--samples", str(a.samples)]
    return train, score, station


def sources(study, results):
    with (results/"archive_manifest.csv").open(newline="") as f:
        pins = {r["relative_path"]: r for r in csv.DictReader(f) if r["kind"] == "implementation"}
    for name in ("common.py", "models.py"):
        record = pins[name]
        if fingerprint(study/name) != dict(sha256=record["sha256"], size=int(record["size"])):
            raise ValueError("Different study source "+name)
    constants(study, read(results/"source_hashes.json"))


def roles(root, results, tag, scale, samples):
    split, df, _ = prepare(root, tag, scale)
    if scale != "smoke":
        locked = results/"fresh"/f"{tag}_{scale}_splits.csv"
        if df.to_csv(index=False) != locked.read_text():
            raise ValueError("Different split specification for "+tag)
    if not 1 <= samples <= min(len(role.test) for role in split):
        raise ValueError("Requested station sample exceeds a test fold")
    return [r.describe() for r in split]


def preflight(a):
    if (not a.tags or len(a.tags) != len(set(a.tags)) or not set(a.tags) <= set(DATASETS)
            or a.scale not in BUDGETS or a.threads < 1 or a.samples < 1):
        raise ValueError("Check dataset list, scale, CPU threads and sample count")
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if a.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable")
    results = Path(__file__).resolve().parents[1]/"results"
    sources(a.study, results)
    inputs = inventory(a.root, a.tags, read(results/"fresh/inputs.json"))
    plans = {t: roles(a.root, results, t, a.scale, a.samples) for t in a.tags}
    print("Verified", len(inputs), "input files and", 5*len(a.tags), "split assignments", flush=True)
    return plans


def validate_outputs(path, tag, scale, plan):
    cfg = read(path/"run.json")
    if (cfg["tag"], cfg["scale"], cfg["protocol"], cfg["assignment"]) != (tag, scale, 67, plan):
        raise ValueError("Inconsistent training assignment")
    uid = token(cfg)
    for i in range(5):
        folder = path/f"fold{i}"
        station = read(folder/"station.json")
        if (station["run"] != uid or station["fold"] != i or station["catalogue"] != tag or
                station["scale"] != scale or station["rule"] != file_id(folder/"compact.json.gz")):
            raise ValueError("Wrong single-station export")
    target = path/"forecasts_matched.npz"
    required = ("P58", "P66", "mix", "pool", "ordinary", "eqdgr", "mixdgr", "free15")
    n = sum(r["test"] for r in plan)
    with np.load(target) as data:
        mask = None
        for key in required:
            x = data[key]
            if x.ndim != 2 or x.shape[1] != 3:
                raise ValueError("Expected all three forecast horizons")
            use = np.isfinite(x).all(axis=1)
            if (use.sum() != n or (mask is not None and not np.array_equal(mask, use))
                    or (scale != "smoke" and not use.all()) or not np.isnan(x[~use]).all()):
                raise ValueError("Missing or inconsistent predictions for "+tag)
            mask = use
    return dict(run=uid, predictions=file_id(target), rows=n)


def run(a):
    plans = preflight(a)
    if a.check_only:
        return
    a.work.mkdir(exist_ok=True, parents=True)
    folder = a.work/"runs"/a.scale/"-".join(a.tags)
    folder.mkdir(exist_ok=True, parents=True)
    marker = folder/"status.json"
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", PYTHONUNBUFFERED="1")
    status = dict(complete=False, protocol=67, tags=list(a.tags), scale=a.scale,
                  device=a.device, smoke=a.scale == "smoke", forecasts={})
    with (a.work/".pipeline").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(marker, status)
        for tag in a.tags:
            for command in commands(a, tag):
                print(tag, command[2], flush=True)
                subprocess.run(command, check=True, env=env)
            path = a.work/"checkpoints"/a.scale/tag
            status["forecasts"][tag] = validate_outputs(path, tag, a.scale, plans[tag])
            write(marker, status)
        if a.scale != "smoke":
            table, overview = screen(a.work/"reports", a.tags, a.scale)
            for name, frame in (("comparisons", table), ("overview", overview)):
                out = folder/(name+".csv")
                frame.to_csv(out, index=False, float_format="%.17g")
                status[name] = file_id(out)
            print(overview.to_string(index=False), flush=True)
        else:
            print("Smoke test only. No performance claim.", flush=True)
        status["complete"] = True
        write(marker, status)
        print(json.dumps(status, indent=2))


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=Path("../../tailrisk"))
    p.add_argument("--scale", choices=tuple(BUDGETS), required=True)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    p.add_argument("--tags", choices=DATASETS, nargs="+", default=DATASETS)
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--work", type=Path, default=Path(".cache/reproduction"))
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--host", action="store_true")
    p.add_argument("--check-only", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run(arguments())
