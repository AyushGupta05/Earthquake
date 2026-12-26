"""Paired frozen-weight sensitivity to prefix truncation, scaling and pick latency."""
import argparse
from hashlib import sha256
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly

from experiments.decision import load_decision
from experiments.guard_audit import cvar_band
from experiments.metrics import metadata, summarize
from experiments.replay import DURATIONS, THRESHOLDS, inputs, load_models, median, pmf
from experiments.replay_identity import file_id
from experiments.projection import UniformBins
from experiments.residual import weighted
from experiments.screen import HEADS


def resample_prefix(x, hz, seconds):
    """Resampling sees no samples beyond this particular deadline."""
    out = np.empty((len(x), 3, 100*seconds), dtype="f4")
    for rate in np.unique(hz):
        ids = np.flatnonzero(hz == rate)
        n = int(round(rate*seconds))
        ratio = Fraction(100/float(rate)).limit_denominator(200)
        # Select samples first, and pad only from this prefix if needed.
        wave = x[:, :, :n][ids].astype(np.float64)
        if wave.shape[-1] < n:
            raise ValueError("Short trace")
        arr = resample_poly(wave, ratio.numerator, ratio.denominator, axis=-1)
        pad = max(0, out.shape[2]-arr.shape[2])
        out[ids] = np.pad(arr, ((0, 0), (0, 0), (0, pad)), mode="edge")[:, :, :out.shape[2]]
    return out


def provider(folder, cat, study, trigger):
    if cat == "geofon":
        native = np.load(folder/"native.npy", mmap_mode="r")
        rate = np.load(folder/"meta.npz")["rate"]
        return lambda ix, d: resample_prefix(native[ix, :, :int(d*rate[ix].max())], rate[ix], d)
    if cat == "chile":
        raw = np.load(folder/("raw_trigger1.npy" if trigger else "raw_pick.npy"), mmap_mode="r")
        # A slice of a read-only memmap is still read-only. Materialize a
        # writable prefix for torch.from_numpy even for contiguous batches.
        return lambda ix, d: raw[:, :, :d*100][ix].copy()
    raw = np.load(folder/"raw5.npy", mmap_mode="r")
    ind = np.load(folder/"raw_rows.npy")
    if cat == "instance":
        std = np.load(study.parent/"train_std_full.npy").astype("f4")[None, :, None]
        # phys_factor multiplies by std/gain after demeaning, so avoid future scaling.
        return lambda ix, d: raw[:, :, :d*100][ind[ix]].astype("f4")/std
    return lambda ix, d: raw[:, :, :d*100][ind[ix]].astype("f4")


def completed(signature, check, distance_path):
    """Bind both prediction artifacts to an exact replay of the inputs."""
    if not (check.is_file() and distance_path.is_file()):
        raise ValueError("Incomplete replay. Rerun all prefix predictions.")
    return " ".join([signature,file_id(check),file_id(distance_path)])+"\n"


@torch.inference_mode()
def sensitivity(args, cat, trigger=False):
    sys.path.insert(0, str(args.study.resolve()))
    from common import amplitude_features
    folder = args.root/cat
    load_prefix = provider(folder, cat, args.study, trigger)
    _, _, static, fold, factor = inputs(folder)
    y, _, ev, group = metadata(folder, cat)
    stage = "trigger" if trigger else "prefix"
    t = THRESHOLDS[cat]
    indices = list(range(1 if trigger else 3))
    names = ("mix", "P2", "P3", "P4", "P5", "free_no_price", "P5_margin_both", "eqdgr")
    only_pool=getattr(args,"pool_only",False)
    # Bind an optional pool refresh to the exact inputs and all five
    # probability tensors. A matching mixture median alone is insufficient.
    check = folder/f"check_{stage}_extended.npz"
    distance_path = folder/f"distance_w3_{stage}.npy"
    sidecar = check.with_suffix(".sha256")
    digest = sha256(repr((cat,stage,args.batch,str(args.device),HEADS)).encode())
    if only_pool:
        if not (check.exists() and sidecar.is_file() and distance_path.is_file()):
            raise ValueError("No signed full replay. Run the full prefix comparison first.")
        names=("mix",)
    pool_path=folder/f"check_pool_{stage}.npy"
    pending=pool_path.with_suffix(".part.npy")
    store=np.lib.format.open_memmap(pending,"w+","f8",(len(y),len(indices),101))
    mix_path=folder/f"check_mix_{stage}.npy"
    mix_pending=mix_path.with_suffix(".part.npy")
    mix_store=np.lib.format.open_memmap(mix_pending,"w+","f2",store.shape)
    result = {m: np.full((len(y), len(indices)), np.nan) for m in names}
    # Retain a single additional point per deadline for the nine-model control.
    # None of the decisions evaluated here use this array.
    distance = np.full((len(y), len(indices)), np.nan)
    start = time.monotonic()
    edges = torch.arange(-5, 97, dtype=torch.float32, device=args.device)/10-.05
    for f in range(5):
        decisions = {} if only_pool else {j: load_decision(args.dest, cat, f, DURATIONS[j]) for j in indices}
        train = static[fold != f]
        sta = ((static-train.mean(0))/train.std(0).clamp_min(1.e-3)).clamp(-10, 10)
        nets = {h: load_models(args.study, args.weights/cat, h, sta.shape[1], f, args.device) for h in HEADS}
        idx = np.flatnonzero(fold == f)
        for i in range(0, len(idx), args.batch):
            ix = idx[i:i+args.batch]
            station = sta[ix].to(args.device)
            for di in indices:
                x = torch.from_numpy(load_prefix(ix, DURATIONS[di])).float()
                if x.shape[-1] != DURATIONS[di]*100:
                    raise ValueError("Prefix length")
                phys = (x-x.mean(-1, keepdim=True))*factor[ix, :, None]
                shape, amp, inv = amplitude_features(phys.to(args.device))
                duration = torch.full((len(ix),), di, dtype=torch.long, device=args.device)
                p = torch.stack([pmf(net, shape, amp, inv, station, duration, edges)
                                 for net in nets.values()]).cpu().numpy().astype("f2")
                for part in (ix,phys.numpy(),p):
                    digest.update(np.ascontiguousarray(part).view("u1"))
                store[ix,di] = p.mean(0,dtype=float)
                mix_store[ix,di] = p[HEADS.index("mix")]
                if only_pool:
                    result["mix"][ix,di]=median(p[0])
                    continue
                for method, v in decisions[di](dict(zip(nets, p))).items():
                    result[method][ix, di] = v
                result["eqdgr"][ix, di] = median(p[-1])
                distance[ix, di] = weighted(UniformBins(p[HEADS.index("mixdgr")]),t,3.)
        del nets
        print(cat, stage, f, "elapsed", round(time.monotonic()-start, 1), flush=True)
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Incomplete prediction table")
    if not only_pool and not np.isfinite(distance).all():
        raise ValueError("Missing distance prediction")
    store.flush()
    del store
    np.testing.assert_array_equal(median(mix_store),result["mix"])
    mix_store.flush()
    del mix_store
    if only_pool:
        if sidecar.read_text()!=completed(digest.hexdigest(),check,distance_path):
            raise ValueError("Prefix inputs, model outputs or earlier results differ. Run the full replay.")
        with np.load(check) as old:
            np.testing.assert_array_equal(old["mix"],result["mix"])
        mix_pending.replace(mix_path)
        pending.replace(pool_path)
        return
    check_pending = check.with_suffix(".part.npz")
    distance_pending = distance_path.with_suffix(".part.npy")
    np.savez(check_pending, **result)
    np.save(distance_pending,distance)
    signature = completed(digest.hexdigest(),check_pending,distance_pending)
    sidecar.unlink(missing_ok=True)
    mix_pending.replace(mix_path)
    pending.replace(pool_path)
    check_pending.replace(check)
    distance_pending.replace(distance_path)
    sidecar.write_text(signature)
    historical = np.load(folder/"actions2.npz")["mix"]
    rows = []
    for di in indices:
        for name, action in result.items():
            subsets = {"full": np.ones(len(y), bool)}
            if cat == "chile" and not trigger and di == 0:
                subsets["pick_available"] = np.load(folder/"trigger_lag.npy") <= 0
            if cat == "geofon":
                subsets["native_100hz"] = np.load(folder/"meta.npz")["rate"] == 100.
            for subset, s in subsets.items():
                a = action[s, di]
                r = result["mix"][s, di]
                if np.unique(group[s & (y >= t)]).size < 2:
                    continue
                metrics = summarize(y[s], ev[s], group[s], t, a, r)
                if name != "eqdgr" and (metrics["alert_flips"] or metrics["tail_harmed"]):
                    raise ValueError("Protection failure at the new prefix")
                rows.append(dict(stage=stage, subset=subset, catalogue=cat, seconds=DURATIONS[di], method=name,
                                 mean_abs_reference_move=np.abs(historical[s, di]-r).mean(), **metrics,
                                 **cvar_band(np.abs(a-y[s]), np.abs(r-y[s]))))
    scores = pd.DataFrame(rows)
    scores.to_csv(args.dest/f"check_{stage}_extended_{cat}.csv", index=False, float_format="%.12g")
    print(scores[scores.method=="P2"][["subset","seconds","MAE","d_MAE","d_tail","mean_abs_reference_move"]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study", type=Path)
    ap.add_argument("weights", type=Path)
    ap.add_argument("catalogues", nargs="+", choices=THRESHOLDS)
    ap.add_argument("--root", type=Path, default=Path(".cache"))
    ap.add_argument("--dest", type=Path, default=Path("results"))
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--pool-only",action="store_true",help="Add a missing probability pool to an earlier replay")
    args = ap.parse_args()
    for cat in args.catalogues:
        sensitivity(args, cat)
        if cat == "chile":
            sensitivity(args, cat, True)
