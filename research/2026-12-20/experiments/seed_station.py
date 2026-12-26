"""P111. Reproduce the fixed order at one station with exactly three neural states."""
import gzip
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.five_panel import check_run
from experiments.fresh_fit import artifact, read, write
from experiments.fresh_split import BUDGETS
from experiments.ledger import context
from experiments.local_fit import PRIMARY
from experiments.matched_rule import Rule
from experiments.paired_seeds import arguments, existing, layout, parent
from experiments.peer import motion
from experiments.replay import DURATIONS, pmf
from experiments.replay_identity import file_id
from experiments.spectral import descriptors
from experiments.station import check_input
from experiments.station_example import examples
from experiments.station_export import raw_features
from experiments.station_policy import site_name
from experiments.three_station import checkout
from experiments.triplet_run import verify
from experiments.weak_motion import describe


def manifest(a, role, uid):
    items = []
    for head, j in layout("012").values():
        if a.scale == "archive":
            folder = Path(a.tag)/(head+"_nll"+("", "_s2", "_s3")[j])
            k = int(read(a.weights/folder/"record.json")["args"]["k"])
            path = folder/f"fold{role.testfold}_model.pt"
            width, source = 1., a.weights
        else:
            folder = Path(a.scale)/a.tag/f"fold{role.testfold}"
            artifact(a.fresh/folder, head, uid, len(role.output()), PRIMARY)
            path = folder/f"{head}_{PRIMARY[j]}.pt"
            width, k, source = BUDGETS[a.scale].width, 6, a.fresh
        items.append(dict(head=head, j=j, path=str(path), sha256=file_id(source/path), k=k, width=width))
    return items


def validate(header, tag, scale, k, digest):
    if ((header["version"], header["tag"], header["scale"], header["fold"]) != (111, tag, scale, k)
            or header["policy"] != digest or len(header["states"]) != 3
            or [(s["head"], s["j"]) for s in header["states"]] != list(layout("012").values())
            or len({s["sha256"] for s in header["states"]}) != 3):
        raise ValueError("Expected precisely the primary two ordinary states and the specialist")
    mean, std = [torch.tensor(header[x], dtype=torch.float32) for x in ("mean", "std")]
    if (mean.ndim != 1 or not len(mean) or std.shape != mean.shape or not torch.isfinite(mean).all()
            or not torch.isfinite(std).all() or torch.any(std <= 0.)):
        raise ValueError("Invalid station normalization")
    return mean, std


class Station:
    """Trusted study files, three checkpoints, a small JSON header and one policy."""
    def __init__(self, study, source, folder, tag, scale, k):
        cfg = read(folder/"station.json")
        rule = folder/"012.json.gz"
        self.mean, self.std = validate(cfg, tag, scale, k, file_id(rule))
        self.amplitude, model = checkout(study, tag, scale, cfg["study"])
        with gzip.open(rule, "rt") as file:
            self.policy = Rule(json.load(file), tag, k, "ABE")
        self.nets = {}
        for letter, state in zip("ABE", cfg["states"]):
            path = source/state["path"]
            if state["sha256"] != file_id(path):
                raise ValueError("Different weights")
            net = model(state["head"], len(self.mean), k=state["k"], width_mult=state["width"])
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
            self.nets[letter] = net.eval()
        self.edges = torch.arange(-5, 97, dtype=torch.float32)/10.-.05

    @torch.inference_mode()
    def forecast(self, wave, factors, station, seconds, accelerometer, site=None):
        if not isinstance(accelerometer, (bool, np.bool_)):
            raise ValueError("Supply the sensor type")
        x, f, s = check_input(wave, factors, station, len(self.mean), seconds)
        z = ((s-self.mean)/self.std).clamp(-10., 10.)[None]
        phys = (x-x.mean(-1, keepdim=True))*f[:, None]
        inputs = self.amplitude(phys[None])
        d = torch.tensor([DURATIONS.index(seconds)], dtype=torch.long)
        bank = {key: pmf([m], *inputs, z, d, self.edges).numpy() for key, m in self.nets.items()}
        pulse = x.numpy()[None].astype(float)*f.numpy()[None, :, None]
        spectrum = descriptors(pulse, seconds).astype("f4")
        particles = describe(pulse, np.array([accelerometer])).astype("f4")
        place = "" if site is None else site_name(*site)
        points = self.policy.predict(bank, seconds, s.numpy()[None], spectrum, particles, [place])
        return {key: float(v[0]) for key, v in points.items()}


def run(a):
    if a.samples < 1:
        raise ValueError("At least one example per fold")
    tag, scale = a.tag, a.scale
    base, original = a.root/tag, a.out/scale/tag
    cfg = read(original/"run.json")
    a.batch, a.device = cfg["batch"], cfg["device"]
    roles, uid, rid = check_run(a, context(tag, a.root), cfg)
    checkout(a.study, tag, scale, cfg["network_files"])
    raw = raw_features(base)
    fold, one = examples(tag, a.study, a.root)
    _, acc = motion(base, len(fold))
    with np.load(base/"meta.npz") as z:
        site, family = z["station"], z["family"]
    logs = []
    for role in roles:
        k = role.testfold
        verify(original/f"fold{k}", rid, k)
        folder = a.root/"seeds"/scale/tag/f"fold{k}"
        points, info = existing(folder, role, *parent(a, role, uid, rid))
        x = raw[role.train]
        header = dict(version=111, tag=tag, fold=k, scale=scale, mean=x.mean(0).tolist(),
                      std=x.std(0).clamp_min(.001).tolist(), states=manifest(a, role, uid),
                      study=cfg["network_files"], policy=info["models"]["012"]["sha256"])
        write(folder/"station.json", header)
        source = a.weights if scale == "archive" else a.fresh
        start = perf_counter_ns()
        op = Station(a.study, source, folder, tag, scale, k)
        load_ms = (perf_counter_ns()-start)*1.e-6
        panel = np.random.default_rng(20169+k).choice(len(role.test), a.samples, replace=False)
        for j, d in enumerate(DURATIONS):
            for pos in panel:
                i = role.test[pos]
                if fold[i] != k:
                    raise ValueError("Wrong test fold")
                args = (*one(i, d), acc[i], (site[i], family[i]))
                start = perf_counter_ns()
                values = op.forecast(*args)
                ms = (perf_counter_ns()-start)*1.e-6
                delta = {a: abs(values[a]-points[b][pos, j])
                         for a, b in (("ABE", "S012"), ("ABE_pool", "S012_pool"))}
                if not np.isfinite(list(delta.values())).all():
                    raise ArithmeticError("Invalid single-record prediction")
                logs.append(dict(catalogue=tag, scale=scale, fold=k, seconds=d,
                                 elapsed_ms=ms, load_ms=load_ms, **delta))
    table = pd.DataFrame(logs)
    print(table.groupby("seconds").agg(typical_ms=("elapsed_ms", "median"),
          worst=("ABE", "max"), pool=("ABE_pool", "max")))
    dest = a.dest/scale
    dest.mkdir(parents=True, exist_ok=True)
    table.to_csv(dest/f"{tag}_station.csv", index=False)


if __name__ == "__main__":
    p = arguments()
    p.add_argument("--dest", type=Path, default=Path("results/seeds"))
    p.add_argument("--samples", type=int, default=16)
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run(p.parse_args())
