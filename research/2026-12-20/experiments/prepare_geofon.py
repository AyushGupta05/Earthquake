"""Recreate the study's GEOFON sample via small public range reads. Cache the native P windows."""
import argparse
from hashlib import sha256
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.public_windows import MIRROR, fetch, scan

URL = MIRROR + "geofon/waveforms.hdf5"
# Selected physical source spans in increasing byte-address order, before conversion.
SOURCE_DIGEST = "e3455f2e46a4ab64b810576d348d39cf4853e4c7e64b5adef18270b15eef674a"


def windows(offsets, frame):
    for row in frame.itertuples():
        start, (n, c, length), dtype = offsets[row.bucket]
        p = int(round(row.trace_P_arrival_sample))
        size = int(round(5 * row.trace_sampling_rate_hz))
        if not (0 <= p <= length-size and dtype == "<f8" and 0 <= row.row < n and c == 3):
            raise ValueError(f"Unexpected row {row.trace_name}")
        for comp in range(3):
            a = start + ((row.row * 3 + comp) * length + p) * 8
            yield a, a + size * 8


def retrieve(spans, dest, workers, block=80):
    # Write validated ordered chunks. An interrupted download need not start over.
    dest.mkdir(exist_ok=True)
    spans = sorted(set(spans))
    chunks = [spans[j:j+block] for j in range(0, len(spans), block)]

    def job(pair):
        j, sub = pair
        path = dest / f"{j:04d}.npz"
        if path.is_file():
            with np.load(path) as data:
                if np.array_equal(data["spans"], sub):
                    return
        res = fetch(URL, sub)
        buf = b"".join(res[s] for s in sub)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, spans=sub, data=np.frombuffer(buf, dtype="u1"))
        tmp.replace(path)

    with ThreadPoolExecutor(workers) as pool:
        for j, _ in enumerate(pool.map(job, enumerate(chunks))):
            if j % 50 == 0:
                print("fetched", j + 1, "of", len(chunks), flush=True)
    result = {}
    digest = sha256()
    for j, sub in enumerate(chunks):
        with np.load(dest / f"{j:04d}.npz") as data:
            raw = data["data"]
            if raw.dtype!=np.uint8 or not np.array_equal(data["spans"],sub):
                raise ValueError("Unexpected span or storage type")
            digest.update(raw)
        pos = 0
        for a, b in sub:
            result[a, b] = raw[pos:pos+b-a].view("<f8")
            pos += b - a
        if pos != len(raw):
            raise ValueError("Cached byte count mismatch")
    if digest.hexdigest()!=SOURCE_DIGEST:
        raise ValueError("GEOFON window contents differ from the pinned sample")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    sys.path.insert(0, str(args.study.resolve()))
    import geofon_prep as geo
    out = args.folder
    out.mkdir(exist_ok=True, parents=True)
    frame = geo.select(pd.read_csv(out / "metadata.csv", low_memory=False), 2000)
    idx = out / "index.json"
    if not idx.exists():
        offsets = scan(URL, sorted(set(frame.bucket)))
        idx.write_text(json.dumps(offsets))
    spans = list(windows(json.loads(idx.read_text()), frame))
    print("target bytes", sum(b-a for a, b in spans))
    data = retrieve(spans, out / "windows", args.workers)
    # Match the original implementation, including the historical sampling-rate conversion.
    # Save native samples too so a causal version can process each prefix independently.
    rates = frame.trace_sampling_rate_hz.to_numpy(float)
    n = len(frame)
    raw = np.zeros((n, 3, int(np.rint(rates.max()*5))), np.float32)
    wave = np.empty((n, 3, 500), np.float32)
    for j, row in enumerate(frame.itertuples()):
        w = np.stack([data[spans[3*j+c]] for c in (2, 1, 0)]) / row.station_sensitivity_counts_spm
        if not np.isfinite(w).all():
            raise ValueError(f"Nonfinite row {row.trace_name}")
        raw[j, :, :w.shape[-1]] = w
        wave[j] = geo.to_100hz(w, float(rates[j]))
    np.save(out / "native.npy", raw)
    scale = np.max(np.abs(wave), axis=(1, 2))
    scale[scale == 0] = 1
    np.save(out / "wave16.npy", (wave / scale[:, None, None]).astype(np.float16))
    np.save(out / "scale.npy", scale)
    origin = pd.to_datetime(frame.source_origin_time, utc=True, format="ISO8601")
    frame["t"] = (origin - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    ev = frame.groupby("source_id", sort=False).agg(
        t=("t", "first"), lat=("source_latitude_deg", "first"), lon=("source_longitude_deg", "first"),
        depth=("source_depth_km", "first"), mag=("source_magnitude", "first"),
        records=("trace_name", "size")).reset_index()
    ev["m4"], ev["m5"] = ev.mag.ge(6).astype(int), ev.mag.ge(7).astype(int)
    ev["cluster"] = geo.sequence_clusters(ev, .25)
    ev["fold"] = geo.assign_folds(ev, 5)
    ref = json.loads((args.study / "results/geofon_folds.json").read_text())
    for k, part in ev.groupby("fold"):
        f = ref["folds"][str(k)]
        if (len(part), part.records.sum(), part.m4.sum(), part.m5.sum()) != (
                f["events"], f["records"], f["M>=6 events"], f["M>=7 events"]):
            raise ValueError("Fold counts do not match")
    ev.to_csv(out / "events.csv", index=False)
    ei = frame.source_id.map(dict(zip(ev.source_id, ev.index))).to_numpy(dtype=int)
    sta = frame.station_network_code.astype(str) + "." + frame.station_code.astype(str)
    sensors = frame.trace_channel.astype(str).to_numpy()
    static = np.stack([np.log10(frame.station_sensitivity_counts_spm.to_numpy(float))]
                      + [(sensors == f).astype(float) for f in geo.FAMILIES]
                      + [np.log10(rates), frame.station_elevation_m.fillna(0).to_numpy() / 1000], 1)
    np.savez(out / "meta.npz", event=ei, station=np.unique(sta, return_inverse=True)[1],
             mag=frame.source_magnitude.to_numpy(np.float32), fold=ev.fold.to_numpy()[ei],
             cluster=ev.cluster.to_numpy()[ei], static=static.astype(np.float32),
             phys_factor=np.ones((n, 3), np.float32), sta_lat=frame.station_latitude_deg.to_numpy(np.float32),
             sta_lon=frame.station_longitude_deg.to_numpy(np.float32), rate=rates,
             hyp_km=np.hypot(frame.epi_km, frame.source_depth_km.fillna(10).clip(lower=0)), family=sensors.astype("U"),
             mag_type=frame.source_magnitude_type.to_numpy(str))
    print(n, "traces, historical fold counts match")


if __name__ == "__main__":
    main()
