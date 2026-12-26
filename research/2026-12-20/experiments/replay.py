"""Recompute historical out-of-fold probability vectors locally. Use no labels for predictions."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from experiments.bin_repair import exportable

DURATIONS = (1, 3, 5)
THRESHOLDS = {"chile": 6, "geofon": 7, "instance": 5, "stead": 5, "cwa": 5}


def median(p, lo=-0.55, step=.1):
    shape = p.shape[:-1]
    p = p.reshape(-1, p.shape[-1])
    output = np.empty(len(p), dtype=np.float32)
    for s in range(0, len(p), 32768):
        v = p[s:s+32768].astype(np.float64)
        f = np.cumsum(v, axis=1)
        q = f[:, -1] / 2
        if not (np.isfinite(f).all() and (q > 0).all() and (v >= 0).all()):
            raise ValueError("Invalid probability vector")
        k = (f < q[:, None]).sum(1)
        rows = np.arange(len(k))
        frac = (f[rows, k] - q) / np.maximum(v[rows, k], 1e-30)
        output[s:s+len(k)] = lo + step * (k + 1 - np.clip(frac, 0, 1))
    return output.reshape(shape)


def load_models(study, weights, head, n_static, fold, device):
    sys.path.insert(0, str(study))
    from models import MagnitudeModel
    net = []
    for suffix in ("", "_s2", "_s3"):
        folder = weights / (head + "_nll" + suffix)
        record = json.loads((folder / "record.json").read_text())
        args = record["args"]
        if args["mode"] != "cv" or args["head"] != head or args["epochs"] != 10:
            raise ValueError("Use the three default CV models only")
        model = MagnitudeModel(head, n_static, k=args["k"])
        state = torch.load(folder / f"fold{fold}_model.pt", weights_only=True, map_location="cpu")
        model.load_state_dict(state, strict=True)
        net.append(model.eval().to(device))
    return net


def inputs(folder):
    with np.load(folder / "meta.npz", allow_pickle=False) as data:
        static = np.column_stack([data["static"], data["sta_lat"], data["sta_lon"]])
        static = torch.from_numpy(np.nan_to_num(static.astype("f4")))
        fold = data["fold"].astype(int)
        factor = torch.from_numpy(data["phys_factor"].astype("f4"))
    return (np.load(folder / "wave16.npy", mmap_mode="r"),
            torch.from_numpy(np.load(folder / "scale.npy")), static, fold, factor)


def transform(x, name):
    if name == "polarity":
        return -x
    if name == "h180":
        return torch.cat([-x[:, :2], x[:, 2:]], 1)
    if name == "h90":
        return torch.stack([-x[:, 1], x[:, 0], x[:, 2]], 1)
    if name == "h270":
        return torch.stack([x[:, 1], -x[:, 0], x[:, 2]], 1)
    if name == "identity":
        return x
    raise ValueError(name)


def physical_prefix(wave, factor, seconds, mode):
    """Calibrate channels in their native order before changing the coordinate frame."""
    h = wave[:, :, :seconds*100]
    phys = (h-h.mean(-1, keepdim=True))*factor[:, :, None]
    return transform(phys, mode)


def pmf(models, shape, amp, inv, station, dur, edges):
    parts, endpoints = [], []
    for model in models:
        dist = model(shape, amp, inv, station, dur)
        cdf = dist.cdf(edges)
        parts.append((cdf[:, 1:] - cdf[:, :-1]).clamp_min(0))
        endpoints.append(torch.stack((cdf[:,0],cdf[:,-1])))
    left,end = torch.stack(endpoints).mean(0)
    return exportable(torch.stack(parts).mean(0),left,end)


@torch.inference_mode()
def run(args, head, mode):
    from common import amplitude_features
    x, scale, static, fold, factor = inputs(args.folder)
    n = len(x)
    print(f"Replaying {head} {args.catalogue} {mode}, {n} recordings on {args.device}")
    if set(fold) != set(range(5)):
        raise ValueError("Incomplete fold coverage")
    edges = torch.arange(-5, 97, dtype=torch.float32, device=args.device) / 10 - .05
    output = args.folder / f"{head}_{mode}.npy"
    if output.exists():
        raise FileExistsError(output)
    tmp = output.with_suffix(".part.npy")
    pred = np.lib.format.open_memmap(tmp, mode="w+", dtype="f2", shape=(n, 3, len(edges)-1))
    start = time.time()
    for f in range(5):
        idx = np.flatnonzero(fold == f)
        train = static[fold != f]
        sta = ((static - train.mean(0)) / train.std(0).clamp_min(1e-3)).clamp(-10, 10)
        nets = load_models(args.study, args.weights / args.catalogue, head, sta.shape[1], f, args.device)
        for start_i in range(0, len(idx), args.batch):
            rows = idx[start_i:start_i+args.batch]
            wave = torch.from_numpy(x[rows]).float() * scale[rows, None, None]
            station = sta[rows].to(args.device)
            post = []
            for d_i, secs in enumerate(DURATIONS):
                phys = physical_prefix(wave, factor[rows], secs, mode)
                shape, a, inv = amplitude_features(phys.to(args.device))
                dur = torch.full((len(wave),), d_i, dtype=torch.long, device=args.device)
                post.append(pmf(nets, shape, a, inv, station, dur, edges))
            p = torch.stack(post, 1).cpu().numpy()
            if not np.isfinite(p).all() or p.sum(-1).min() <= 0:
                raise ValueError("Invalid posterior")
            pred[rows] = p
        print("fold", f, "done after", round(time.time() - start, 1), "s", flush=True)
    pred.flush()
    pred_med = median(pred)
    del pred
    tmp.replace(output)
    with np.load(args.folder / "meta.npz", allow_pickle=False) as meta:
        y = meta["mag"]
    tail = y >= THRESHOLDS[args.catalogue]
    error = np.abs(pred_med - y[:, None])
    print(head, mode, "bulk", error.mean(0, dtype=float), "tail", error[tail].mean(0, dtype=float))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("catalogue", choices=THRESHOLDS)
    p.add_argument("--heads", nargs="+", default=["mix", "eqdgr"], choices=["mix", "eqgr", "eqdgr", "mixdgr", "mixgr"])
    p.add_argument("--transform", nargs="+", default=["identity"],
                   choices=["identity", "polarity", "h180", "h90", "h270"])
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    sys.path.insert(0, str(args.study))
    for mode in args.transform:
        for head in args.heads:
            run(args, head, mode)


if __name__ == "__main__":
    main()
