"""P255. Reconstruct head forecasts from native historical prefixes on the Mac."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

from experiments.fresh_fit import read, token, write
from experiments.prefix_check import provider
from experiments.replay import DURATIONS, THRESHOLDS, load_models, pmf
from experiments.replay_identity import file_id
from experiments.screen import HEADS


NAMES = ("q25", "q75", "expectation", "near", "above")
PINS = Path("results/hull/inputs")


def head_features(prob, threshold):
    """Median in double precision and summary features for later fitted controls."""
    mass = np.asarray(prob, float)
    if (mass.ndim != 2 or mass.shape[1] != 101 or not np.isfinite(mass).all()
            or np.any(mass < 0.) or len(mass) == 0 or not 1. <= threshold <= 9.):
        raise ValueError("Invalid head distributions")
    c = np.cumsum(mass, axis=1)
    total = c[:, -1]
    if np.any(total <= 0.):
        raise ValueError("Vanishing probability")
    def quantile(p):
        target = total*p
        k = np.sum(c < target[:, None], axis=1)
        row = np.arange(len(k))
        over = (c[row, k]-target)/mass[row, k]
        return -.55+.1*(k+1.-np.clip(over, 0., 1.))
    mean = np.einsum("ij,j->i", mass, np.arange(-5, 96)/10.)/total
    def tail(t):
        # Uniform histogram within each bin, threshold through a bin center.
        j = int(t*10)+5
        return np.clip((total-c[:, j]+mass[:, j]/2.)/total, 0., 1.)
    return quantile(.5), np.column_stack((quantile(.25), quantile(.75), mean,
                                          tail(threshold-1.), tail(threshold))).astype("f4")


def static_data(folder):
    with np.load(folder/"meta.npz") as data:
        static = np.column_stack([data["static"], data["sta_lat"], data["sta_lon"]])
        return (torch.from_numpy(np.nan_to_num(static.astype("f4"))), data["fold"].astype(int),
                torch.from_numpy(data["phys_factor"].astype("f4")))


def input_ids(folder, study, weights, tag):
    files = {k:file_id(study/k) for k in ("models.py", "common.py", "../train_std_full.npy")}
    for name in ("meta.npz", "check_prefix_extended.npz", "check_mix_prefix.npy", "check_pool_prefix.npy"):
        files[name] = file_id(folder/name)
    for name, info in read(Path("results/fresh/inputs.json")).items():
        owner, path = name.split("/")
        if owner == tag and path in ("meta.npz", "raw5.npy", "native.npy", "raw_pick.npy", "raw_rows.npy"):
            files[path] = file_id(folder/path)
            if files[path] != info["sha256"]:
                raise ValueError(f"Changed prefix inputs {tag} {path}")
    models = {}
    for head in HEADS:
        for suf in ("", "_s2", "_s3"):
            name = head+"_nll"+suf
            for sub in ("record.json", *(f"fold{j}_model.pt" for j in range(5))):
                models[name+"/"+sub] = file_id(weights/tag/name/sub)
    return dict(files=files, models=token(models), count=15*5)


def checked_output(root, tag):
    data = root/"hull"/tag
    info = read(data/"run.json")
    pins = read(PINS/(tag+".json"))
    if (info != pins or info["tag"] != tag or info["protocol"] != 255
            or info["fields"] != list(NAMES) or info["heads"] != list(HEADS)
            or info["inputs"]["files"]["meta.npz"] != file_id(root/tag/"meta.npz")):
        raise ValueError("Incomplete historical features")
    result = {}
    for key in ("medians", "features"):
        path = data/(key+".npy")
        if file_id(path) != info[key]:
            raise ValueError("Unrecognized head archive")
        result[key] = np.load(path, mmap_mode="r")
    return result["medians"], result["features"]


def evaluate(families, parts, threshold):
    med, pack = zip(*(head_features(x, threshold) for x in families), strict=True)
    for x, key in zip((med, pack), ("medians", "features"), strict=True):
        parts[key] = np.stack(x, axis=1)


@torch.inference_mode()
def run(args, tag):
    sys.path.insert(0, str(args.study.resolve()))
    from common import amplitude_features
    folder = args.root/tag
    raw = provider(folder, tag, args.study, False)
    static, fold, factor = static_data(folder)
    m = len(static)
    out = args.root/"hull"/tag
    mix = np.load(folder/"check_mix_prefix.npy", mmap_mode="r")
    pool = np.load(folder/"check_pool_prefix.npy", mmap_mode="r")
    with np.load(folder/"check_prefix_extended.npz") as z:
        old = {key:z[key] for key in ("mix", "eqdgr")}
    meta = dict(protocol=255, tag=tag, heads=list(HEADS), fields=list(NAMES), device=args.device,
                batch=args.batch, threads=torch.get_num_threads(), rows=m, torch=str(torch.__version__))
    if not args.check_only:
        meta["inputs"] = input_ids(folder, args.study, args.weights, tag)
        out.mkdir(parents=True, exist_ok=True)
        if (out/"run.json").exists():
            checked_output(args.root, tag)
            if any(read(out/"run.json")[k] != v for k, v in meta.items()):
                raise ValueError("Existing run differs")
            print(tag, "verified existing", flush=True)
            return
        store = {}
        for name, dtype, suffix in (("medians", "f8", ()), ("features", "f4", (len(NAMES),))):
            store[name] = np.lib.format.open_memmap(out/(name+".part.npy"), "w+", dtype,
                                                 (m, 3, len(HEADS), *suffix))
    edges = torch.arange(-5, 97, dtype=torch.float32, device=args.device)/10-.05
    digest = sha256()
    start = monotonic()
    count = 0
    if set(fold) != set(range(5)) or args.batch < 1:
        raise ValueError("Need a five-fold assignment and positive batch size")
    for k in range(5):
        train = static[fold != k]
        sta = ((static-train.mean(0))/train.std(0).clamp_min(1.e-3)).clamp(-10., 10.)
        models = [load_models(args.study, args.weights/tag, h, sta.shape[1], k, args.device)
                  for h in HEADS]
        idx = np.flatnonzero(fold == k)
        for i in range(0, len(idx), args.batch):
            ix = idx[i:i+args.batch]
            station = sta[ix].to(args.device)
            for j, d in enumerate(DURATIONS):
                x = torch.from_numpy(raw(ix, d)).float()
                if x.shape != (len(ix), 3, 100*d):
                    raise ValueError("Invalid strict prefix")
                phys = (x-x.mean(-1, keepdim=True))*factor[ix, :, None]
                shape, amp, inv = amplitude_features(phys.to(args.device))
                dur = torch.full((len(ix),), j, dtype=torch.long, device=args.device)
                bank = torch.stack([pmf(net, shape, amp, inv, station, dur, edges)
                                    for net in models]).cpu().numpy().astype("f2")
                np.testing.assert_array_equal(bank[0], mix[ix, j])
                np.testing.assert_array_equal(bank.mean(axis=0, dtype=float), pool[ix, j])
                values = {}
                evaluate(bank, values, THRESHOLDS[tag])
                for key, truth in old.items():
                    np.testing.assert_array_equal(values["medians"][:, HEADS.index(key)].astype("f4"),
                                                  truth[ix, j])
                if not args.check_only:
                    for key, a in values.items():
                        store[key][ix, j] = a
                digest.update(np.ascontiguousarray(bank).view("u1"))
            count += len(ix)
            if args.check_only:
                break
        del models
        print(tag, k, count, "checked", round(monotonic()-start, 1), flush=True)
    if args.check_only:
        return
    if count != m:
        raise ValueError("Incomplete replay")
    meta["bank"] = digest.hexdigest()
    for key in store:
        store[key].flush()
        temp = out/(key+".part.npy")
        meta[key] = file_id(temp)
    del store
    target = PINS/(tag+".json")
    if target.exists():
        if meta != read(target):
            raise ValueError("Replay does not match public receipt")
    elif not args.record:
        raise FileNotFoundError(target)
    else:
        PINS.mkdir(exist_ok=True, parents=True)
        write(target, meta)
    for key in ("medians", "features"):
        (out/(key+".part.npy")).replace(out/(key+".npy"))
    write(out/"run.json", meta)
    checked_output(args.root, tag)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("tags", choices=THRESHOLDS, nargs="+")
    p.add_argument("--root", type=Path, default=Path(".cache"))
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--device", choices=("mps", "cuda", "cpu"), default="cpu")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    for tag in args.tags:
        run(args, tag)
