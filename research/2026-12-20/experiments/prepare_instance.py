"""Join the historical Italian splits to the matching public INSTANCE counts waveform index."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("responses", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.study.resolve()))
    import prep_data as p
    from common import fallback_gains

    out = args.folder
    key = ["source_id", "station_network_code", "station_code", "station_channels", "trace_start_time"]
    frames = []
    for split in ("train", "val", "test"):
        cols = p.STRING + p.NUMERIC
        f = pd.read_csv(p.CSV[split], usecols=cols, dtype={c: str for c in p.STRING},
                        keep_default_na=False, na_values={c: [""] for c in p.NUMERIC})
        frames.append(f)
    frame = pd.concat(frames, ignore_index=True)
    del frames
    cols = key + ["trace_name", "trace_P_arrival_sample", "source_magnitude"]
    public = pd.read_csv(out / "metadata.csv", usecols=cols, dtype={k: str for k in key}, keep_default_na=False)
    joined = frame[key].merge(public, on=key, how="left", sort=False, validate="1:1")
    if len(frame) != len(public) or joined.trace_name.isna().any():
        raise ValueError("Unmatched trace index")
    for col in ("trace_P_arrival_sample", "source_magnitude"):
        if not np.array_equal(joined[col].to_numpy(float), frame[col].to_numpy(float)):
            raise ValueError(f"{col} mismatch")
    print("Matched", len(frame), "unique records, picks and magnitudes")
    parts = joined.trace_name.str.extract(r"^bucket(\d+)\$(\d+),:3,:(\d+)$").astype(int)
    np.savez(out / "lookup.npz", bucket=parts[0].to_numpy(), row=parts[1].to_numpy(),
             pick=joined.trace_P_arrival_sample.to_numpy(int), length=parts[2].to_numpy())
    del parts, public, joined
    frame["t"] = (pd.to_datetime(frame.source_origin_time, utc=True, format="ISO8601")
                  - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    ev = frame.groupby("source_id", sort=False).agg(
        t=("t", "first"), lat=("source_latitude_deg", "first"), lon=("source_longitude_deg", "first"),
        depth=("source_depth_km", "first"), mag=("source_magnitude", "first"),
        records=("trace_name", "size")).reset_index()
    ev["m4"], ev["m5"] = ev.mag.ge(4).astype(int), ev.mag.ge(5).astype(int)
    ev["cluster"] = p.sequence_clusters(ev, .25)
    ev["fold"] = p.assign_folds(ev, 5)
    ref = json.loads((args.study / "results/folds.json").read_text())
    for k, part in ev.groupby("fold"):
        f = ref["folds"][str(k)]
        if (len(part), part.records.sum(), part.m4.sum(), part.m5.sum()) != (
                f["events"], f["records"], f["M>=4 events"], f["M>=5 events"]):
            raise ValueError("Fold counts do not match")
    ev.to_csv(out / "events.csv", index=False)
    print("Fold counts match; joining station responses")
    ei = frame.source_id.map(dict(zip(ev.source_id, ev.index))).to_numpy(dtype=int)
    sta = frame.station_network_code + "." + frame.station_code
    family = np.unique(frame.station_channels, return_inverse=True)[1]
    inv = p.Inventory.from_archive(str(args.responses))
    # Chunk the original station join to keep RAM bounded on laptops.
    pieces = []
    for i in range(0, len(frame), 50000):
        pieces.append(p.static_features(frame.iloc[i:i+50000], inv)[:3])
        print("joined", min(i+50000, len(frame)))
    features, gains, usable = [np.concatenate(c) for c in zip(*pieces)]
    gain = fallback_gains(dict(family=family, gains=gains, usable=usable))
    std = np.load(args.study.parent / "train_std_full.npy")
    np.savez(out / "full.npz", event=ei, station=np.unique(sta, return_inverse=True)[1],
             mag=frame.source_magnitude.to_numpy(np.float32), fold=ev.fold.to_numpy()[ei],
             cluster=ev.cluster.to_numpy()[ei], static=features, family=family,
             phys_factor=(std[None, :] / gain).astype(np.float32),
             sta_lat=frame.station_latitude_deg.to_numpy(np.float32),
             sta_lon=frame.station_longitude_deg.to_numpy(np.float32),
             hyp_km=frame.path_hyp_distance_km.to_numpy(np.float32),
             mag_type=frame.source_magnitude_type.to_numpy(str))


if __name__ == "__main__":
    main()
