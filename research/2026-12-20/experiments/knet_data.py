"""P130. Build the Japanese test without restoring a MongoDB database.

Input is the untouched version 1 Mendeley ZIP. Never extract archive paths.
Private outputs stay under the cache. Publish only the count and hash summary.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

from experiments.replay_identity import file_id


DOI = "10.17632/s7rk7bj3zn.1"
ZIP_HASH = "e65f4ea9b3a0d9d54575e026ba64de4de09039de03469932d83067a3284cdca8"
ROOT = "s7rk7bj3zn-1/knet_1530/"
CHANNELS = ("EW", "NS", "UD")
PRIMARY = ("1997-2002", "2003-04", "2005-06")
PRIVATE = ("meta.npz", "prefix.npy")


def records(src, name):
    import bson  # the pymongo package, only needed to build the cache
    with src.open(ROOT + name + ".bson") as f:
        yield from bson.decode_file_iter(f)


def check_headers(h):
    if (not h.index.is_unique or h.empty or h.isna().any().any()
            or (h.StationCode + h.EventName != h.index).any()
            or (h.EventName != h.OriginTime.dt.strftime("%y%m%d%H%M")).any()
            or (h.Year != h.OriginTime.dt.year).any() or not h.Year.between(1997, 2006).all()
            or not h.SamplingRate_Hz.isin([100, 200]).all()
            or (h.pIndex.ge(0) != h.p).any() or not h.p.any()
            or (h.pIndex % 1 != 0).any()):
        raise ValueError("Unexpected release schema or ambiguous trace ID")
    source = ["Latitude", "Longitude", "Magnitude", "Depth_km", "OriginTime"]
    if h.groupby("EventName")[source].nunique().ne(1).any().any():
        raise ValueError("Multiple earthquakes have the same release key")
    v = h.loc[h.p]
    delta = (v.pTime-v.RecordTime).dt.total_seconds()*v.SamplingRate_Hz-v.pIndex
    if delta.abs().max() > 1.000001:
        raise ValueError("P time and sample index differ by more than one native sample")
    return dict(headers=len(h), events_raw=h.EventName.nunique(), missing_p=int((~h.p).sum()),
                p_exact=int((delta.abs()<1.e-6).sum()), p_within_one=len(v),
                rate200=int(v.SamplingRate_Hz.eq(200).sum()))


def crop(x, start, hz, seconds=5):
    """Start at the supplied sample, average adjacent pairs at 200 Hz, Gal to SI."""
    if (hz not in (100, 200) or int(start) != start or start < 0 or seconds not in (1, 3, 5)
            or x.ndim != 1 or start + seconds*hz > len(x)):
        raise ValueError("Invalid waveform or incomplete observation window")
    a = np.asarray(x[int(start):int(start)+hz*seconds], dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite sample")
    if hz == 200:
        a = a.reshape(-1, 2).mean(1)
    return (a*.01).astype("f4")


def decode(h, wave):
    """Validate all source components independently of whether the P pick exists."""
    full = {s:i for i, s in enumerate(h.index)}
    hertz = h.SamplingRate_Hz.to_numpy(int)
    length = (hertz*h.Duration_s).to_numpy(int)
    scale = h.ScaleFactor.to_numpy(float)
    samples = h.pIndex.to_numpy(int)
    good = h.p.to_numpy(bool)
    where = np.cumsum(good)-1
    seen = np.zeros((len(h), 3), bool)
    peak = np.zeros(len(h))
    raw = np.empty((int(good.sum()), 3, 500), "f4")
    for count, row in enumerate(wave, 1):
        name, channel = row["_id"].rsplit(".", 1)
        i, c = full[name], CHANNELS.index(channel)
        x = np.asarray(row["accelerogram"], dtype=np.float64)
        if (seen[i,c] or x.shape != (length[i],) or not np.isfinite(x).all()
                or not np.isfinite(scale[i]) or scale[i] <= 0):
            raise ValueError("Duplicate, incomplete or invalid accelerogram")
        # Full-record quantities are data checks only. No PGA, mean, or scale
        # computed from the waveform is used to transform the model input.
        ticks = x/scale[i]
        if np.max(np.abs(ticks-np.rint(ticks))) > .001:
            raise ValueError("Input not in the expected physical scaling")
        peak[i] = max(peak[i], np.max(np.abs(x-x.mean())))
        if good[i]:
            raw[where[i], c] = crop(x, samples[i], int(hertz[i]))
        seen[i,c] = True
        if count % 10000 == 0:
            print("components", count, flush=True)
    if not seen.all():
        raise ValueError("Missing station component")
    audit = dict(components=int(seen.sum()),
                 pga_close=int((np.abs(peak-h.PGA_gal.to_numpy(float)) < .001).sum()))
    return raw, audit


def link(events, index, raw):
    """Unite whole sequences when two model prefixes are byte-identical.

    Also check the prefixes after separately removing the mean. A transitive
    component is never split, even when the original sequence IDs differ.
    """
    group = events.cluster.to_numpy(int)
    parent = np.arange(int(group.max())+1)
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    totals = {}
    for s in (1, 3, 5):
        first, pairs = {}, set()
        for row, g in enumerate(group[index]):
            x = raw[row, :, :s*100]
            for typ, buf in enumerate((x, x-x.mean(-1, keepdims=True))):
                code = (typ, hashlib.sha256(buf.tobytes()).digest())
                other = first.setdefault(code, row)
                if other != row:
                    pairs.add((other, row))
                    left, right = find(g), find(group[index[other]])
                    parent[max(left, right)] = min(left, right)
        totals[str(s)] = len(pairs)
    merged = np.array([find(g) for g in group], int)
    return merged, totals


def periods(year, sequence):
    """Remove earlier assignments of every sequence present in a later role."""
    period = np.searchsorted([2002, 2004], year)
    latest = pd.Series(period).groupby(sequence).transform("max").to_numpy()
    return np.where(period == latest, period, -1)


def table(meta):
    counts = []
    for key, ids, names in (("period", meta["period"], ("excluded", *PRIMARY)),
                            ("fold", meta["fold"], range(5))):
        for value, name in enumerate(names, -1 if key == "period" else 0):
            for t in (0, 5, 6, 7):
                idx = (ids == value) & (meta["mag"] >= t)
                counts.append(dict(split=key, role=name, threshold=t, rows=int(idx.sum()),
                    events=len(np.unique(meta["event"][idx])),
                    sequences=len(np.unique(meta["cluster"][idx])),
                    stations=len(np.unique(meta["station"][idx]))))
    return pd.DataFrame(counts)


def metadata(h, raw, study):
    sys.path.insert(0, str(study.resolve()))
    from prep_data import sequence_clusters, assign_folds
    h = h.copy()
    # Origin times are minute resolution. A common timezone shift has no
    # effect on intervals. Use the printed Japanese year for every boundary.
    h["time"] = (h.OriginTime - pd.Timestamp("1970-01-01")).dt.total_seconds()
    ev = h.groupby("EventName", sort=True).agg(
        t=("time","first"), lat=("Latitude","first"), lon=("Longitude","first"),
        mag=("Magnitude","first"), records=("Magnitude","size"))
    ev["m4"], ev["m5"] = ev.mag.ge(4).astype(int), ev.mag.ge(5).astype(int)
    ev["cluster"] = sequence_clusters(ev, .25)
    before = ev.cluster.nunique()
    index = ev.index.get_indexer(h.EventName)
    if (index < 0).any():
        raise ValueError("Unknown earthquake")
    ev["cluster"], duplicates = link(ev, index, raw)
    ev["fold"] = assign_folds(ev, 5)
    seq = ev.cluster.to_numpy()[index]
    year = h.Year.to_numpy(int)
    # Distance is an auxiliary target. None of the source fields enters static.
    hyp = np.hypot(h.Distance, h.Depth_km).to_numpy("f4")
    static = np.column_stack((np.ones(len(h)), h.StationHeight_m/1000,
                              h.StationLat, h.StationLong)).astype("f4")
    if not (np.isfinite(hyp).all() and np.isfinite(static).all()):
        raise ValueError("Bad training labels or site information")
    meta = dict(event=index, cluster=seq, year=year, period=periods(year,seq),
                fold=ev.fold.to_numpy(int)[index], station=np.unique(h.StationCode,return_inverse=True)[1],
                mag=h.Magnitude.to_numpy("f4"), hyp_km=hyp, static=static,
                family=np.full(len(h),"KNET"))
    return meta, dict(initial_sequences=int(before), linked_sequences=ev.cluster.nunique(),
                      duplicate_links=duplicates, rows=len(h), events=len(ev),
                      quiet_1s=int((np.ptp(raw[:, :, :100],axis=2)==0).all(1).sum()))


def verified(folder):
    audit = json.loads((folder/"source.json").read_text())
    if (audit["zip"] != ZIP_HASH or audit["cache"] != {k:file_id(folder/k) for k in PRIVATE}):
        raise ValueError("Unverified Japanese cache")
    return audit


def run(source, folder, study, dest):
    if file_id(source) != ZIP_HASH:
        raise ValueError("Expected the original K-NET release ZIP")
    if any((folder/key).exists() for key in (*PRIVATE,"source.json")):
        raise FileExistsError("Select an empty output directory")
    audit = dict(doi=DOI, zip=ZIP_HASH, preparation=file_id(Path(__file__)),
                 linker=file_id(study/"prep_data.py"))
    with zipfile.ZipFile(source) as z:
        h = pd.DataFrame(records(z, "header")).set_index("_id").sort_index()
        audit.update(check_headers(h))
        raw, checks = decode(h, records(z, "accelerogram"))
    audit.update(checks)
    meta, details = metadata(h.loc[h.p], raw, study)
    audit.update(details)
    folder.mkdir(exist_ok=True, parents=True)
    np.save(folder/"prefix.npy", raw)
    np.savez(folder/"meta.npz", **meta)
    audit["cache"] = {k:file_id(folder/k) for k in PRIVATE}
    stamp = json.dumps(audit, sort_keys=True, indent=2)+"\n"
    (folder/"source.json").write_text(stamp)
    assert verified(folder) == audit
    dest.mkdir(exist_ok=True, parents=True)
    (dest/"source.json").write_text(stamp)
    counts = table(meta)
    counts.to_csv(dest/"allocation.csv", index=False)
    print(stamp, counts.loc[counts.threshold.isin([0,6])].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("--source", type=Path, default=Path(".cache/knet/japan.zip"))
    parser.add_argument("--folder", type=Path, default=Path(".cache/knet/data"))
    parser.add_argument("--dest", type=Path, default=Path("results/knet"))
    opts = parser.parse_args()
    run(opts.source, opts.folder, opts.study, opts.dest)
