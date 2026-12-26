"""P99. Replay a fold, checking designated members and pooled distributions exactly."""
import argparse
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from experiments.compact import keys, write as dump
from experiments.cost_audit import save
from experiments.coverage_audit import study_sample
from experiments.five_panel import check_run, panel
from experiments.fresh_fit import artifact, read, write
from experiments.fresh_split import BUDGETS
from experiments.ledger import context
from experiments.local_fit import build
from experiments.matched_rule import Rule, combine, configurations, fit
from experiments.mixture_audit import verify_split
from experiments.peer import motion
from experiments.prefix_check import provider
from experiments.replay import DURATIONS, THRESHOLDS, median, pmf
from experiments.replay_identity import file_id
from experiments.station_export import raw_features
from experiments.three_station import checkout
from experiments.time_audit import triplet
from experiments.triplet_run import models, verify


SOURCES = {"A": ("mix", 0), "B": ("mix", 1), "C": ("mix", 2),
           "D": ("mixdgr", 1), "E": ("eqdgr", 2)}


def extra_weights(a, role, uid):
    if a.scale == "archive":
        return {}
    folder = a.fresh/a.scale/a.tag/f"fold{role.testfold}"
    budget = BUDGETS[a.scale]
    _, info = artifact(folder, "free15", uid, len(role.output()), budget.seeds+budget.more)
    return {key: dict(seed=s, sha256=info["models"][str(s)]["sha256"])
            for key, s in zip("FG", budget.more[:2])}


def network_set(a, role, width, uid, additional):
    source, _ = models(a, role, width, uid)
    nets = {letter: source[key] for letter, key in SOURCES.items()}
    for key, spec in additional.items():
        folder = a.fresh/a.scale/a.tag/f"fold{role.testfold}"
        model = build("mix", width, BUDGETS[a.scale].width)
        state = folder/("mix_"+str(spec["seed"])+".pt")
        if file_id(state) != spec["sha256"]:
            raise ValueError("Different additional free member")
        model.load_state_dict(torch.load(state, weights_only=True, map_location="cpu"))
        nets[key] = model.eval().to(a.device)
    return nets


@torch.inference_mode()
def reconstitute(a, role, uid, additional, station, load, transform, factor, work):
    ids = role.output()
    train = station[role.train]
    st = ((station-train.mean(0))/train.std(0).clamp_min(.001)).clamp(-10., 10.)
    nets = network_set(a, role, station.shape[1], uid, additional)
    edges = torch.arange(-5, 97, dtype=torch.float32, device=a.device)/10.-.05
    bank = {key: np.lib.format.open_memmap(work/(key+".npy"), mode="w+", dtype="<f4",
            shape=(len(ids), 3, 101)) for key in nets}
    for start in range(0, len(ids), a.batch):
        part = slice(start, start+a.batch)
        ix = ids[part]
        static = st[ix].to(a.device)
        for j, d in enumerate(DURATIONS):
            x = torch.from_numpy(load(ix, d)).float()
            if x.shape != (len(ix), 3, 100*d):
                raise ValueError("Different time window")
            signal = (x-x.mean(-1, keepdim=True))*factor[ix, :, None]
            if a.scale == "archive":
                signal = signal.to(a.device)
            channels = [v.to(a.device) for v in transform(signal)]
            period = torch.full((len(ix),), j, dtype=torch.long, device=a.device)
            items = [pmf([net], *channels, static, period, edges) for net in nets.values()]
            values = torch.stack(items).cpu().numpy()
            if (not np.isfinite(values).all() or (values < 0.).any()
                    or (values.sum(2) <= 0.).any()):
                raise ArithmeticError("Invalid member posterior")
            for key, value in zip(nets, values):
                bank[key][part, j] = value
    return bank


def check_existing(bank, expected, dual, pool):
    """The calibration and held-out populations have been concatenated in that order."""
    count = len(dual)
    if len(expected) != count or count != len(pool):
        raise ValueError("Different replay lengths")
    for start in range(0, count, 8192):
        sl = slice(start, start+8192)
        for j in range(3):
            q = {k: v[sl, j] for k, v in bank.items()}
            np.testing.assert_array_equal(combine(q, "ADE"), pool[sl, j])
            np.testing.assert_array_equal(median(q["A"]), dual[sl, j, 0])
            np.testing.assert_array_equal(median(q["E"]), dual[sl, j, 1])
            np.testing.assert_array_equal(median(combine(q, "ABC", True)), expected[sl, j])


def verify_original(a, role, rid, bank):
    path = a.out/a.scale/a.tag/f"fold{role.testfold}"
    (p, common, r, e), (test, held_r, held_e) = triplet(a.root, a.tag, a.scale, role)
    (base, _, _), _ = panel(a.root/"five"/a.scale/a.tag, rid, role)
    np.testing.assert_array_equal(bank["A"][:len(base)], common)
    with np.load(path/"test.npz") as f:
        m = f["mix"]
    for sl, target, old, last, pooled in ((slice(len(base)), base, r, e, p),
                                          (slice(len(base), None), m, held_r, held_e, test)):
        check_existing({k: v[sl] for k, v in bank.items()}, target,
                       np.stack([old, last], axis=-1), pooled)


def submit(tag, scale, role, bank, ctx, features, folder):
    k, ix, te = role.testfold, role.panel, role.test
    site, station, spec, wave = features
    y, w = ctx["y"][ix], role.weights
    n = len(ix)
    data = (y, w, ctx["seq"][ix], ctx["ev"][ix], site[ix],
            station[ix], spec[ix], wave[ix])
    out, profiles = {}, {}
    for name in configurations(scale):
        info = fit(tag, k, name, {key: bank[key][:n] for key in name}, *data)
        file = folder/(name+".json.gz")
        dump(file, info)
        with gzip.open(file, "rt") as fp:
            model = Rule(json.load(fp), tag, k, name, True)
        profiles[name] = dict(g=model.g, sha256=file_id(file))
        for start in range(0, len(te), 8192):
            rows = slice(start, start+8192)
            block = slice(n+start, n+start+8192)
            ids = te[rows]
            for j, d in enumerate(DURATIONS):
                values = model.predict({key: bank[key][block, j] for key in name}, d,
                                       station[ids], spec[ids, j], wave[ids, j], site[ids])
                for key, v in values.items():
                    if key not in out:
                        out[key] = np.full((len(te), 3), np.nan)
                    out[key][rows, j] = v
    if any(not np.isfinite(v).all() for v in out.values()):
        raise ArithmeticError("Missing predictions")
    save(folder, "points", rows=te, **out)
    return profiles


def label(tag, scale, role, rid, extra):
    files = ("matched_rule.py", "matched_replay.py", "compact.py", "bin_repair.py")
    return dict(protocol=99, tag=tag, scale=scale, role=role.describe(), run=rid,
                extras=extra, code={f: file_id(Path(__file__).with_name(f)) for f in files})


def validate(folder, identity, role):
    state = read(folder/"summary.json")
    names = configurations(identity["scale"])
    if (state["identity"] != identity or file_id(folder/"points.npz") != state["hash"]
            or set(state["models"]) != set(names)
            or any(file_id(folder/(key+".json.gz")) != state["models"][key]["sha256"]
                   for key in names)):
        raise ValueError("Different matched comparison or stale state")
    expected = {k+tail for k in names for tail in ("", "_pool")}
    expected.update(k+"_mean" for k in names if len(k) == 5)
    with np.load(folder/"points.npz") as z:
        np.testing.assert_array_equal(z["rows"], role.test)
        if set(z.files) != expected | {"rows"}:
            raise ValueError("Missing matched comparison")
        out = {k: z[k] for k in expected}
    if any(x.shape != (len(role.test), 3) or not np.isfinite(x).all() for x in out.values()):
        raise ArithmeticError("Bad matched estimate")
    return out, state


def run(a):
    base = a.root/a.tag
    original = a.out/a.scale/a.tag
    cfg = read(original/"run.json")
    a.batch, a.device = cfg["batch"], cfg["device"]
    transform, _ = checkout(a.study, a.tag, a.scale, cfg["network_files"])
    ctx = context(a.tag, a.root)
    roles, uid, rid = check_run(a, ctx, cfg)
    spec, station = study_sample(a.tag, a.root, ctx)
    wave, _ = motion(base, len(station))
    raw = raw_features(base)
    load = provider(base, a.tag, a.study.resolve(), False)
    with np.load(base/"meta.npz") as z:
        site = keys(ctx["station"], z["family"])
        factor = torch.from_numpy(z["phys_factor"].astype("f4"))
    start = monotonic()
    for role in roles:
        k = role.testfold
        if k not in a.folds:
            continue
        verify_split(ctx, role)
        verify(original/f"fold{k}", rid, k)
        extra = extra_weights(a, role, uid)
        identity = label(a.tag, a.scale, role, rid, extra)
        folder = a.root/"matched"/a.scale/a.tag/f"fold{k}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder/"summary.json"
        if not path.exists():
            print(a.tag, a.scale, k, "replaying", flush=True)
            with TemporaryDirectory(dir=folder) as tmp:
                bank = reconstitute(a, role, uid, extra, raw, load, transform, factor, Path(tmp))
                verify_original(a, role, rid, bank)
                profiles = submit(a.tag, a.scale, role, bank, ctx, (site, station, spec, wave), folder)
                del bank
            write(path, dict(identity=identity, models=profiles, hash=file_id(folder/"points.npz")))
        validate(folder, identity, role)
        print(a.tag, a.scale, k, "verified", len(role.test), round(monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("tag", choices=tuple(THRESHOLDS))
    parser.add_argument("--scale", choices=("archive", "pilot", "full"), required=True)
    parser.add_argument("--root", type=Path, default=Path(".cache"))
    parser.add_argument("--out", type=Path, default=Path(".cache/three"))
    parser.add_argument("--fresh", type=Path, default=Path(".cache/fresh"))
    parser.add_argument("--original", type=Path, default=Path("results"))
    parser.add_argument("--weights", type=Path, default=os.getenv("EEW_WEIGHTS", "checkpoints_backup"))
    parser.add_argument("--folds", type=int, choices=range(5), nargs="+", default=list(range(5)))
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run(parser.parse_args())
