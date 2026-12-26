"""Estimate a decision price using only each checkpoint's *training* inputs.

Build a small, stratified panel in the complement of each outer fold. Save the
same reference and pooled histograms as for deployment. These are in-sample
predictions. They are appropriate for setting a label-free model-implied price,
never for making a generalization claim or for calibrating actual errors.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

from experiments.replay import THRESHOLDS, DURATIONS, inputs, load_models, pmf, median
from experiments.replay_identity import signature, ensure
from experiments.screen import HEADS


def stratify(training_rows, mag_train, t, n, seed):
    """Stratified sample in the training partition with design weights."""
    if not len(training_rows) or len(training_rows) != len(mag_train) or n < 4:
        raise ValueError("Invalid panel")
    rng = np.random.default_rng(seed)
    g = np.digitize(mag_train, [t-1, t])
    order = (2, 1, 0)
    indices, weights = [], []
    left = n
    for k in order:
        available = training_rows[g == k]
        count = min(len(available), left if k == 0 else n//4)
        if count == 0:
            continue
        indices.append(rng.choice(available, count, replace=False))
        weights.append(np.full(count, len(available)/count))
        left -= count
    ix = np.concatenate(indices)
    o = ix.argsort()
    return ix[o], np.concatenate(weights)[o]


@torch.inference_mode()
def extract(study, weights, folder, cat, device, n, batch):
    sys.path.insert(0, str(study))
    from common import amplitude_features
    wave, scale, static, fold, factor = inputs(folder)
    with np.load(folder / "meta.npz") as data:
        y = data["mag"]
    t = THRESHOLDS[cat]
    out = folder / "pricing"
    key = signature(study,weights,folder,cat,HEADS,device,batch,"pricing",n)
    ensure(out,key,[out/f"panel{f}.npz" for f in range(5)])
    start = time.monotonic()
    edges = torch.arange(-5, 97, dtype=torch.float32, device=device)/10-.05
    for f in range(5):
        dest = out / f"panel{f}.npz"
        train = np.flatnonzero(fold != f)
        subset, weight = stratify(train, y[train], t, n, 88243+f)
        if dest.exists():
            with np.load(dest) as panel:
                if ("inputs" not in panel or str(panel["inputs"])!=key
                        or not np.array_equal(panel["ix"], subset) or not np.array_equal(panel["weight"], weight)):
                    raise ValueError("Panel definition changed")
            continue
        if (fold[subset] == f).any() or not np.isclose(weight.sum(), len(train)):
            raise ValueError("Panel overlaps test data or weights are invalid")
        s = static[train]
        sta = ((static[subset]-s.mean(0))/s.std(0).clamp_min(1e-3)).clamp(-10, 10)
        models = [load_models(study, weights/cat, h, sta.shape[1], f, device) for h in HEADS]
        r = np.empty((len(subset), 3), "f4")
        p = np.empty((len(subset), 3, 101), "f4")
        for j in range(0, len(subset), batch):
            sl = slice(j, min(j+batch, len(subset)))
            rows = subset[sl]
            x = torch.from_numpy(wave[rows]).float()*scale[rows, None, None]
            st = sta[sl].to(device)
            for di, secs in enumerate(DURATIONS):
                w = x[:, :, :secs*100]
                phys = (w-w.mean(-1, keepdim=True))*factor[rows, :, None]
                shape, a, inv = amplitude_features(phys.to(device))
                dur = torch.full((len(rows),), di, dtype=torch.long, device=device)
                q = torch.stack([pmf(m, shape, a, inv, st, dur, edges) for m in models]).cpu().numpy().astype("f2")
                r[sl, di] = median(q[0])
                p[sl, di] = q.mean(0, dtype=float)
        del models
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp, ix=subset, weight=weight, r=r, p=p, inputs=key)
        tmp.replace(dest)
        print(cat, "fold", f, "train", len(train), "panel", len(subset), "elapsed", round(time.monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study", type=Path)
    ap.add_argument("weights", type=Path)
    ap.add_argument("root", type=Path)
    ap.add_argument("catalogues", choices=THRESHOLDS, nargs="+")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", type=int, default=24000)
    ap.add_argument("--batch", type=int, default=896)
    args = ap.parse_args()
    for cat in args.catalogues:
        extract(args.study, args.weights, args.root/cat, cat, args.device, args.n, args.batch)
