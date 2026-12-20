"""Audit how much post-pick time the original station-pick refinement requires.

Rebuild both raw P windows and raw 1 s windows relative to the trigger. The
trigger-aligned test remains conditional on the original retrospective cohort.
"""
import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.signal import lfilter


def first_trigger(z, p):
    x = lfilter(p.B, p.A, z-z[:, :p.PRE].mean(1, keepdims=True), axis=-1)
    cs = np.concatenate([np.zeros((len(z), 1)), np.cumsum(x*x, axis=1)], axis=1)
    # i=LTA..n-1 is exactly the scan in chile_prep.pick.
    sta = (cs[:, p.LTA+1:] - cs[:, p.LTA+1-p.STA:-p.STA])/p.STA
    lta = (cs[:, p.LTA+1-p.STA:-p.STA]-cs[:, 1:-p.LTA])/(p.LTA-p.STA)+1.e-30
    trigger = (sta/lta >= 4.)
    if not trigger.any(1).all():
        raise ValueError("A selected station did not trigger")
    return trigger.argmax(1)+p.LTA


def prepare(study, folder, source):
    sys.path.insert(0, str(study.resolve()))
    import chile_prep as prep
    ev = pd.read_csv(folder / "events.csv")
    with np.load(folder/"meta.npz") as data:
        e, pick, y = data["event"], data["p_sample"].astype(int), data["mag"]
        lat, lon = data["sta_lat"], data["sta_lon"]
    if (np.diff(e) < 0).any() or not np.array_equal(np.bincount(e), ev.records):
        raise ValueError("Unexpected record order")
    wave = np.load(folder/"wave16.npy", mmap_mode="r")
    scale = np.load(folder/"scale.npy")
    n = len(y)
    all_pick = np.lib.format.open_memmap(folder/"raw_pick.npy", "w+", "f4", (n, 3, 500))
    all_trigger = np.lib.format.open_memmap(folder/"raw_trigger1.npy", "w+", "f4", (n, 3, 100))
    triggers = np.empty(n, int)
    pos = 0
    with h5py.File(source, "r") as h:
        for i, row in enumerate(ev.itertuples()):
            g = h["data"][row.source_id]
            stations = g["coords"][:, :2].astype("f4")
            w = g["waveforms"][:]
            ix = []
            for j in range(pos, pos+row.records):
                cand = np.flatnonzero((stations[:, 0] == lat[j]) & (stations[:, 1] == lon[j]))
                for s in cand:
                    a = w[s, pick[j]:pick[j]+500].T.astype("f4")
                    if np.array_equal((a/scale[j]).astype("f2"), wave[j]):
                        ix.append(s)
                        all_pick[j] = a
                        break
                else:
                    raise ValueError(f"Waveform mismatch at {i}, {j}")
            sl = slice(pos, pos+row.records)
            onsets = first_trigger(w[ix, :, 2].astype(float), prep)
            triggers[sl] = onsets
            for k, s in enumerate(ix):
                all_trigger[pos+k] = w[s, onsets[k]:onsets[k]+100].T
            pos += row.records
            if i % 10000 == 0:
                print("events", i, "records", pos, flush=True)
    all_pick.flush()
    all_trigger.flush()
    lag = (triggers-pick)/100
    np.save(folder/"trigger_lag.npy", lag)
    rows = []
    for name, mask in [("all", np.ones(n, bool)), ("M6+", y >= 6)]:
        d = lag[mask]
        rows.append(dict(group=name, records=len(d), later_than_one_second=int((d > 0).sum()),
                         fraction=float((d > 0).mean()), median_lag=float(np.median(d)),
                         p95_lag=float(np.quantile(d, .95)), max_lag=float(d.max())))
    report = pd.DataFrame(rows)
    report.to_csv("results/chile_pick_latency.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("source", type=Path)
    args = p.parse_args()
    prepare(args.study, args.folder, args.source)
