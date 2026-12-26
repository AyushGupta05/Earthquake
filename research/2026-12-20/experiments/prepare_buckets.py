"""Stream only P..P+5 s from the public contiguous SeisBench archives.

Reads are resumable. Limit concurrency to a few connections. The raw file is kept
for independent prefix extraction (before any scale-dependent f16 rounding).
"""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.public_windows import MIRROR, fetch
from experiments.pin_windows import expected, verify


def bucket_offsets(lookup, index, dtype):
    buckets, rows, picks = [lookup[k] for k in ("bucket", "row", "pick")]
    base = np.zeros(int(max(buckets)) + 1, dtype="i8")
    size = base.copy()
    nrows = base.copy()
    for b in np.unique(buckets):
        a, (n, c, length), fmt = index[f"bucket{b}"]
        if c != 3 or dtype != fmt or a < 0:
            raise ValueError("Unexpected layout")
        base[b], size[b], nrows[b] = a, length, n
    length = size[buckets]
    if not ((picks >= 0) & (picks+500 <= length) & (rows >= 0) & (rows < nrows[buckets])).all():
        raise ValueError("Invalid window")
    offset = base[buckets] + np.dtype(dtype).itemsize * (rows * 3 * length + picks)
    return offset, np.dtype(dtype).itemsize * length


def batches(url, folder, offset, stride, dtype, workers=2, block=64, reverse=True):
    """Store validated segments in ENZ order, marking progress after flushing."""
    n = len(offset)
    path = folder / "raw5.npy"
    checkpoint = folder / "raw5.json"
    order_tag = b"" if reverse else b"ENZ"
    sig = hashlib.sha256(order_tag + url.encode() + dtype.encode() + offset.tobytes() + stride.tobytes()).hexdigest()
    pinned = expected(sig)
    start = 0
    if checkpoint.exists():
        meta = json.loads(checkpoint.read_text())
        if meta["sig"] != sig or not path.is_file():
            raise ValueError("Refusing to combine different data")
        start = meta["completed"]
        if not isinstance(start,int) or not 0<=start<=n:
            raise ValueError("Invalid completed window count")
    raw = np.lib.format.open_memmap(path, "r+" if start else "w+", dtype, (n, 3, 500))
    if raw.shape != (n, 3, 500) or raw.dtype != dtype:
        raise ValueError("Incorrect file shape or type")
    order = np.argsort(offset, kind="stable")
    width = 500 * raw.dtype.itemsize
    def read(i):
        ix = order[i:min(i+block, n)]
        addr = (offset[ix, None] + np.arange(3) * stride[ix, None]).ravel()
        spans = [(int(a), int(a)+width) for a in addr]
        parts = fetch(url, spans)
        x = np.frombuffer(b"".join(parts[s] for s in spans), dtype).reshape(len(ix), 3, 500)
        raw[ix] = x[:, ::-1] if reverse else x
        return len(ix)
    t0 = time.monotonic()
    print("Windows", n, "resuming at", start, "connections", workers)
    with ThreadPoolExecutor(workers) as pool:
        # Bound the number of pending requests even when a response times out.
        for pos in range(start, n, block * 48):
            end = min(n, pos + block * 48)
            downloaded = sum(pool.map(read, range(pos, end, block)))
            if downloaded != end-pos:
                raise ValueError("Unexpected batch length")
            raw.flush()
            tmp = checkpoint.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(sig=sig, completed=end)))
            tmp.replace(checkpoint)
            sec = time.monotonic() - t0
            print(f"{end}/{n}  {(end-start)/sec:.1f} windows/s  eta {sec*(n-end)/(end-start)/60:.1f} min", flush=True)
    verify(raw,pinned)
    return raw


def compact(raw, folder, standard=None, lengths=None):
    """Reproduce the old preprocessing, excluding missing or nonfinite sensors."""
    scale = np.empty(len(raw), "f4")
    live = np.empty((len(raw), 3), bool)
    keep = np.empty(len(raw), bool)
    for j in range(0, len(raw), 10000):
        sl = slice(j, j+10000)
        block = raw[sl].astype("f4")
        if standard is not None:
            mean, std = standard
            block = (block - mean) / (std + 1e-8)
        peak = np.abs(block).max(-1)
        live[sl] = peak > 0
        scale[sl] = peak.max(-1)
        keep[sl] = np.isfinite(scale[sl])
        if standard is None:
            keep[sl] &= live[sl, 2]
        else:
            if not keep[sl].all():
                raise ValueError("Nonfinite count")
            scale[sl] = np.maximum(scale[sl], np.where(scale[sl] > 0, 0, 1))
    if lengths is not None:
        keep &= lengths
    indices = np.flatnonzero(keep)
    wave = np.lib.format.open_memmap(folder / "wave16.npy", "w+", "f2", (len(indices), 3, 500))
    for j in range(0, len(indices), 10000):
        ix = indices[j:j+10000]
        block = raw[ix].astype("f4")
        if standard is not None:
            block = (block - mean) / (std + 1e-8)
        wave[j:j+len(ix)] = block / scale[ix, None, None]
    wave.flush()
    np.save(folder / "raw_rows.npy", indices)
    return scale[keep], live[keep], keep


def prepare(study, folder, dataset, workers):
    fmt = "<i4" if dataset == "instance" else "<f4"
    url = MIRROR + ("instancecounts" if dataset == "instance" else "stead") + "/waveforms.hdf5"
    if dataset == "instance":
        lookup = np.load(folder / "lookup.npz")
        standard = tuple(np.load(study.parent / f"train_{stat}_full.npy").reshape(1, 3, 1).astype("f4")
                         for stat in ("mean", "std"))
    else:
        # Produced locally by the original stead_prep.py --stop-after select.
        frame, counts = pd.read_pickle(folder / "selected.pkl")
        lookup = dict(bucket=frame.bnum.to_numpy(int), row=frame.row.to_numpy(int),
                      pick=frame.trace_p_arrival_sample.round().to_numpy(int))
        standard = None
    offset, stride = bucket_offsets(lookup, json.loads((folder / "index.json").read_text()), fmt)
    raw = batches(url, folder, offset, stride, fmt, workers)
    scale, live, keep = compact(raw, folder, standard)
    if dataset == "instance":
        if not keep.all() or len(keep) != 1159249:
            raise ValueError("Check Italian rows")
        np.save(folder / "scale.npy", scale)
        if not (folder / "meta.npz").exists():
            os.link(folder / "full.npz", folder / "meta.npz")
        elif not os.path.samefile(folder / "full.npz", folder / "meta.npz"):
            raise ValueError("Conflicting metadata")
    else:
        sys.path.insert(0, str(study.resolve()))
        import stead_prep as prep
        prep.OUT = prep.DEST = folder
        counts["dropped_bad_waveform"] = int((~keep).sum())
        prep.write_meta(frame[keep].reset_index(drop=True), scale, live, counts, 5)
        with np.load(folder / "meta.npz") as data:
            t = data["mag"] >= 5
            stats = [len(scale), len(np.unique(data["event"])), int(t.sum()), len(np.unique(data["cluster"][t]))]
            if stats != [996894, 435893, 1676, 456]:
                raise ValueError(f"STEAD sample changed, do not score old models: {stats}")
    print(dataset, len(scale), "valid")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("datasets", nargs="+", choices=("instance", "stead"))
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    args = p.parse_args()
    for name in args.datasets:
        prepare(args.study, args.root / name, name, args.workers)
