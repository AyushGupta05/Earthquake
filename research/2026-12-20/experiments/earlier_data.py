"""P252. Freeze earlier inputs, checking both origins and repeated waveforms."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from experiments import earlier_windows as w, mla_complete as late
from experiments import mla_data as prep
from experiments.fresh_fit import read, write
from experiments.mla_fit import load
from experiments.replay import DURATIONS
from experiments.replay_identity import file_id


KEY = ["station_network_code", "station_code"]


def original(root, prior, public):
    record = read(public/"windows.json")
    with w.dates():
        selected, expected = w.selected(root, prior)
    if expected != read(public/"selection.json"):
        raise ValueError("Metadata or exclusions changed")
    out, data = [], []
    for m, z in selected.items():
        actual = w.windows(root, m, z, expected["months"][m], True)
        x = np.load(root/"native"/(m+".npy"), mmap_mode="r")
        expected["months"][m] = actual
        ok = w.source.valid(x)
        out.append(z.loc[ok])
        data.append(x[ok])
    if record != expected:
        raise ValueError("Windows changed")
    df, x = pd.concat(out, ignore_index=True), np.concatenate(data)
    if (len(df) != len(x) or df.duplicated(["month", "trace_name"]).any()
            or df.duplicated(["source_id", *KEY]).any()):
        raise ValueError("Incomplete or duplicate sources")
    return df, x


def digest(x):
    """Preserve data precision. Positive and negative zero have the same meaning."""
    z = np.ascontiguousarray(x).copy()
    z[z == 0.] = 0.
    return sha256(z.view("u1")).digest()


def wave_keys(a):
    for row in a:
        yield digest(row), digest(row-row.mean(-1, keepdims=True))


def collisions(x, other):
    if (x.dtype != other.dtype or x.shape[1:] != other.shape[1:] or x.ndim != 3
            or not np.isfinite(x).all() or not np.isfinite(other).all()):
        raise ValueError("Waveform shapes, data types or finiteness disagree")
    raw, centered = set(), set()
    for a, b in wave_keys(other):
        raw.add(a)
        centered.add(b)
    return np.array([(a in raw, b in centered) for a, b in wave_keys(x)], bool)


def earlier_mask(event, native, prefix, future_raw, future_prefix):
    """Exclude the entire earlier event on any exact same-deadline copy."""
    if (len(event) != len(native) or native.shape[1:] != (3, 200)
            or len(prefix) != len(DURATIONS) or len(future_prefix) != len(prefix)):
        raise ValueError("Missing earlier arrivals")
    excluded, details = np.zeros(len(event), bool), []
    for k, sec in enumerate(DURATIONS):
        for label, x, z in (("native", native[:, :, :40*sec], future_raw[:, :, :40*sec]),
                            ("model", prefix[k], future_prefix[k])):
            if len(x) != len(event) or len(z) != len(future_raw):
                raise ValueError("Missing aligned rows")
            hits = collisions(x, z)
            excluded |= hits.any(1)
            details.append(dict(data=label, seconds=sec, raw=int(hits[:, 0].sum()),
                                centered=int(hits[:, 1].sum())))
    return ~np.isin(event, np.unique(event[excluded])), details


def later(prior):
    """Recover original station names and raw counts in verified P142 order."""
    folder = prior/late.MODEL.name/"data"
    _, meta, role = load(folder, late.EXTRA)
    pairs = list(late.blocks(prior/w.source.ROOT.name, late.EXTRA))
    h = pd.concat((z[0] for z in pairs), ignore_index=True)
    x = np.concatenate([z[1] for z in pairs])
    stations = pd.MultiIndex.from_frame(h[KEY])
    np.testing.assert_array_equal(pd.factorize(stations, sort=False)[0], meta["station"])
    np.testing.assert_array_equal(h.source_magnitude, meta["mag"])
    np.testing.assert_array_equal(h.month.astype(int), meta["month"])
    both = np.r_[role.train, role.panel]
    prefix = []
    for d in DURATIONS:
        a = np.load(folder/f"prefix{d}.npy", mmap_mode="r")
        for lo in range(0, len(a), 8192):
            sl = slice(lo, lo+8192)
            np.testing.assert_array_equal(prep.resample(x[sl], d), a[sl])
        prefix.append(a[both])
    return stations[role.train].unique(), x[both], prefix, float(h.time.iloc[both].min())


def group_records(h, prefix, trained, cluster):
    events, index = prep.catalogue(h)
    labels = cluster(events, .25)
    groups, links = prep.linked(labels, index, prefix)
    # Also treat signed zeros as equivalent when joining records.
    extra = prep.Groups(len(events))
    extra.connect(groups)
    for a in prefix:
        earlier = {}
        for i, pair in enumerate(wave_keys(a)):
            for j, key in enumerate(pair):
                extra.link(index[i], earlier.setdefault((j, key), index[i]))
    stations = pd.MultiIndex.from_frame(h[KEY])
    known = stations.isin(trained)
    net = h.trace_channel
    static = np.column_stack((net == "HH", net == "HN", h.station_elevation_m/1000.,
                              h.station_latitude_deg, h.station_longitude_deg)).astype("f4")
    seq = extra.values()[index]
    meta = dict(event=index, cluster=seq, station=pd.factorize(stations, sort=False)[0],
                known=known, static=static, family=net.to_numpy(str), month=h.month.to_numpy(int),
                mag=h.source_magnitude.to_numpy(float), typ=h.source_magnitude_type.to_numpy(str),
                strict=h.strict.to_numpy(bool), phase=h.phase.to_numpy(str))
    stats = dict(events=len(events), groups=len(np.unique(seq)), rows=len(index),
                 original_groups=len(np.unique(labels)), links=links, known=int(known.sum()))
    return meta, stats


def prepare(root, prior, study, public):
    sys.path.insert(0, str(study.resolve()))
    import prep_data
    code = (study/"prep_data.py").resolve()
    if (Path(prep_data.__file__).resolve() != code
            or file_id(code) != read(prior/late.MODEL.name/"data/source.json")["grouping"]):
        raise ValueError("Unrecognized sequence algorithm")
    h, raw = original(root, prior, public)
    trained, future, far, origin = later(prior)
    gap = (origin-h.time.max())/86400.
    if gap <= 1120:
        raise ValueError("Insufficient gap from model development period")
    early = [prep.resample(raw, d) for d in DURATIONS]
    use, duplicates = earlier_mask(h.source_id.to_numpy(), raw, early, future, far)
    if not use.any():
        raise ValueError("No new events")
    prefix = [a[use] for a in early]
    meta, stats = group_records(h.loc[use].reset_index(drop=True), prefix, trained,
                                prep_data.sequence_clusters)
    stats.update(duplicates=duplicates, removed=int((~use).sum()), minimum_days=float(gap))
    out = root/"data"
    out.mkdir(exist_ok=True, parents=True)
    np.savez(out/"meta.npz", **meta)
    for d, a in zip(DURATIONS, prefix, strict=True):
        np.save(out/f"prefix{d}.npy", a, allow_pickle=False)
    return dict(protocol=252, grouping=file_id(code), stats=stats,
                windows=file_id(public/"windows.json"),
                inputs={name:file_id(out/name) for name in prep.BASENAMES})


def verified(root, public):
    expected = read(public/"inputs.json")
    if (expected["windows"] != file_id(public/"windows.json") or expected["protocol"] != 252
            or expected["inputs"] != {k:file_id(root/"data"/k) for k in prep.BASENAMES}):
        raise ValueError("Input digest mismatch")
    with np.load(root/"data/meta.npz") as z:
        return {k:z[k] for k in z.files}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=w.ROOT)
    p.add_argument("--prior", type=Path, default=Path(".cache"))
    p.add_argument("--dest", type=Path, default=w.PUBLIC)
    p.add_argument("--study", type=Path, default=Path("../../tailrisk"))
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    target = args.dest/"inputs.json"
    if args.record and target.exists():
        raise FileExistsError("Choose a new directory to record a different cohort")
    info = prepare(args.root, args.prior, args.study, args.dest)
    if args.record:
        write(target, info)
    if read(target) != info:
        raise ValueError("Cohort differs from recorded inputs")
    print(info["stats"])
