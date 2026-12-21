"""P93. Recover training inputs for a pair of overlapping three-network forecasts."""
import argparse
from copy import copy
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from experiments.compact import keys
from experiments.cost_audit import save
from experiments.coverage_audit import study_sample
from experiments.fresh_fit import read, token, write
from experiments.ledger import context
from experiments.mixture_audit import verify_split
from experiments.peer import motion
from experiments.prefix_check import provider
from experiments.replay import DURATIONS, THRESHOLDS, median, pmf
from experiments.replay_identity import file_id
from experiments.station_export import raw_features
from experiments.three_station import checkout
from experiments.time_audit import triplet
from experiments.triplet import HOMOGENEOUS, ORDERS, Three
from experiments.triplet_run import identity, models, verify


BEFORE = "11419cc2bd8271ff59f5f339e0145ae24d2bb7264560481670176733188210e0"
AFTER = "862e776a5d95da97487c0d18eb1ab850f56496b0f032095e2f7d086984465d40"


def compatible(earlier, actual):
    """The newer flat-CDF guard differs only on a formerly fatal input."""
    if token(earlier) == token(actual):
        return True
    if (earlier["program"]["bin_repair.py"], actual["program"]["bin_repair.py"]) != (BEFORE, AFTER):
        return False
    expected = {**earlier, "program": {**earlier["program"], "bin_repair.py": AFTER}}
    return token(expected) == token(actual)


def check_run(a, ctx, cfg):
    trial = copy(a)
    with TemporaryDirectory() as tmp:
        trial.out = Path(tmp)
        roles, uid, _ = identity(trial, ctx)
        actual = read(trial.out/a.scale/a.tag/"run.json")
    if not compatible(cfg, actual):
        raise ValueError("Different P69 configuration")
    return roles, uid, token(cfg)


def batches(panel, total, size):
    """Repeat the final panel record to match the original batch width."""
    if panel.ndim != 1 or not len(panel) or total < len(panel) or size < 1:
        raise ValueError("Invalid panel or batch")
    for start in range(0, len(panel), size):
        part = slice(start, min(start+size, len(panel)))
        ids = panel[part]
        target = min(size, total-start)
        yield part, np.pad(ids, (0, target-len(ids)), mode="edge")


@torch.inference_mode()
def recover(a, role, uid, station, load, factor, transform, shared):
    n = len(role.panel)
    if shared.shape != (n, 3, 101) or shared.dtype != np.float32:
        raise ValueError("Unknown common member")
    train = station[role.train]
    st = ((station-train.mean(0))/train.std(0).clamp_min(.001)).clamp(-10., 10.)
    nets, means = models(a, role, station.shape[1], uid)
    edges = torch.arange(-5, 97, dtype=torch.float32, device=a.device)/10.-.05
    x = np.empty((n, 3, 3, 101), dtype="f4")
    for sl, ix in batches(role.panel, n+len(role.test), a.batch):
        z = st[ix].to(a.device)
        for j, d in enumerate(DURATIONS):
            wave = torch.from_numpy(load(ix, d)).float()
            signal = (wave-wave.mean(-1, keepdim=True))*factor[ix, :, None]
            if a.scale == "archive":
                signal = signal.to(a.device)
            inputs = [v.to(a.device) for v in transform(signal)]
            period = torch.full((len(ix),), j, dtype=torch.long, device=a.device)
            mass = torch.stack([pmf([nets["mix", k]], *inputs, z, period, edges)
                                for k in range(3)], dim=1).cpu().numpy()
            x[sl, j] = mass[:sl.stop-sl.start]
    np.testing.assert_array_equal(x[:, :, 0], shared)
    joint = x.mean(axis=2, dtype="f4")
    gap = None
    if "mix" in means:
        gap = float(np.max(abs(means["mix"][:n]-joint)))
        if not np.isfinite(gap) or gap > 1.e-6:
            raise ArithmeticError("Unexpected discrepancy in free histograms")
    return x, median(joint), gap


def panel(folder, run, role):
    k = role.testfold
    name = f"f{k}"
    path = folder/(name+".npz")
    meta = read(folder/(name+".json"))
    if (meta["run"] != run or meta["fold"] != k or meta["source"] != file_id(Path(__file__))
            or meta["sha256"] != file_id(path)):
        raise ValueError("Different calibration inputs or implementation")
    with np.load(path) as z:
        np.testing.assert_array_equal(z["ix"], role.panel)
        values = [z[key] for key in ("m", "u", "v")]
    if any(z.shape != (len(role.panel), 3) or not np.isfinite(z).all() for z in values):
        raise ValueError("Incomplete paired forecasts")
    return values, meta


def run(a):
    src = a.root/a.tag
    root = a.out/a.scale/a.tag
    folder = a.destination/a.scale/a.tag
    folder.mkdir(parents=True, exist_ok=True)
    cfg = read(root/"run.json")
    a.batch, a.device = cfg["batch"], cfg["device"]
    transform, _ = checkout(a.study, a.tag, a.scale, cfg["network_files"])
    ctx = context(a.tag, a.root)
    roles, uid, rid = check_run(a, ctx, cfg)
    spec, station = study_sample(a.tag, a.root, ctx)
    wave, _ = motion(src, len(station))
    load = provider(src, a.tag, a.study.resolve(), False)
    raw = raw_features(src)
    with np.load(src/"meta.npz") as f:
        sites = keys(ctx["station"], f["family"])
        factor = torch.from_numpy(f["phys_factor"].astype("f4"))
    start = monotonic()
    for role in roles:
        k, ix = role.testfold, role.panel
        name = f"f{k}"
        verify_split(ctx, role)
        base = root/f"fold{k}"
        verify(base, rid, k)
        if (folder/(name+".json")).is_file():
            panel(folder, rid, role)
            print(a.tag, a.scale, k, "checked")
            continue
        (p, common, r, _), _ = triplet(a.root, a.tag, a.scale, role)
        free, m, gap = recover(a, role, uid, raw, load, factor, transform, common)
        np.testing.assert_array_equal(median(common), r)
        values = {}
        for order, key in ((HOMOGENEOUS, "u"), (ORDERS[0], "v")):
            with gzip.open(base/f"policy_{order}.json.gz", "rt") as source:
                op = Three.restore(json.load(source), a.tag, k, order, True)
            output = []
            for j, d in enumerate(DURATIONS):
                inputs = station[ix], spec[ix, j], wave[ix, j], sites[ix]
                if order == HOMOGENEOUS:
                    point = op.correct(free[:, j], d, *inputs)["P69"]
                else:
                    point = op.epochs[d].estimate(p[:, j], r[:, j], *inputs, op.g, True)["P58"]
                output.append(point)
            values[key] = np.column_stack(output)
        save(folder, name, ix=ix, m=m, **values)
        write(folder/(name+".json"), dict(run=rid, fold=k, source=file_id(Path(__file__)),
              sha256=file_id(folder/(name+".npz")), max_mass=gap))
        panel(folder, rid, role)
        print(a.tag, a.scale, k, len(ix), gap, round(monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("tag", choices=tuple(THRESHOLDS))
    parser.add_argument("--scale", choices=("archive", "pilot", "full"), required=True)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--out", type=Path, default=Path(".cache/three"))
    parser.add_argument("--fresh", type=Path, default=Path(".cache/fresh"))
    parser.add_argument("--original", type=Path, default=Path("results"))
    parser.add_argument("--destination", type=Path, default=Path(".cache/five"))
    parser.add_argument("--weights", type=Path, default=os.getenv("EEW_WEIGHTS", "checkpoints_backup"))
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run(parser.parse_args())
