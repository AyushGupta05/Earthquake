"""Prospective external case study, Northern California CEED via SeisBench.

Read the two levels of symbol tables in this specific HDF5 release, then only
the first five seconds after each manual P pick. No response files are needed.
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.prepare_buckets import batches
from experiments.prepare_cwa import records
from experiments.public_windows import MIRROR, fetch

YEARS = range(2019, 2024)
BASE = MIRROR + "ceed/"
KINDS = ("EH", "HH", "DP", "HN", "EP", "CN", "BH")


def descendants(url, trees, workers, folder):
    """Group all sibling node reads. Trees maps B-tree addresses to names."""
    pending = trees
    leaves = {}
    for level in range(7):
        children = {}
        for a, b in records(url, pending, 544, workers, folder / f"tree{level}"):
            if b[:5] != b"TREE\0" or not 1 <= (n := struct.unpack_from("<H", b, 6)[0]) <= 32:
                raise ValueError("Unrecognized index")
            target = leaves if b[5] == 0 else children
            for j in range(n):
                adr = struct.unpack_from("<Q", b, 32+j*16)[0]
                target[adr] = pending[a]
        pending = children
        if not pending:
            break
    if pending:
        raise ValueError("Unexpected tree depth")
    for a, b in records(url, leaves, 328, workers, folder / "symbols"):
        if b[:5] != b"SNOD\x01" or not 1 <= (n := struct.unpack_from("<H", b, 6)[0]) <= 8:
            raise ValueError("Unrecognized index leaf")
        for j in range(n):
            off, obj, kind, _, tree, heap = struct.unpack_from("<QQIIQQ", b, 8+40*j)
            yield leaves[a], off, obj, kind, tree, heap


def string_at(raw, index):
    name, sep, _ = raw[index:index+192].partition(b"\0")
    if not sep:
        raise ValueError("String outside the name heap")
    return name.decode("ascii")


def heaps(url, groups, workers, folder):
    result = {}
    extra = {}
    for a, b in records(url, groups, 120, workers, folder / "heap_heads"):
        if b[:4] != b"HEAP":
            raise ValueError("Bad name table")
        size, _, start = struct.unpack_from("<QQQ", b, 8)
        if not 0 < size < 1 << 20 or start >= 512 << 30:
            raise ValueError("Invalid heap")
        if a + 32 == start and size <= 88:
            result[groups[a]] = b[32:32+size]
        else:
            extra.setdefault(size, {})[start] = groups[a]
    for size, names in extra.items():
        for a, raw in records(url, names, size, workers, folder / f"heap{size}"):
            result[names[a]] = raw
    return result


def header_fields(buf, pos=0):
    """Read complete v1 messages. Ignore attributes after the core fields."""
    while pos+8 <= len(buf):
        tag, n, flags = struct.unpack_from("<HHB", buf, pos)
        pos += 8
        if pos+n > len(buf):
            break
        if tag in (1, 3, 8, 16):
            if flags & 2:
                raise ValueError("Unexpected shared header")
            yield tag, buf[pos:pos+n]
        pos += n


def dataset_offsets(url, addresses, folder, workers, by_address=None):
    offsets = {}
    types, shapes = set(), set()
    def accept(a, tag, val):
        if tag == 1:
            if val[:2] != bytes((1, 2)) or struct.unpack_from("<QQ", val, 8) != (3, 12000):
                raise ValueError("CEED waveform shape changed")
            shapes.add(a)
        elif tag == 3:
            if val[:8] != bytes((17, 32, 31, 0, 4, 0, 0, 0)):
                raise ValueError("Expected little-endian float32")
            types.add(a)
        elif tag == 8:
            pos, size = struct.unpack_from("<QQ", val, 2)
            if val[:2] != bytes((3, 1)) or pos >= 512 << 30 or size != 3*12000*4:
                raise ValueError("Expected contiguous layout")
            offsets[a] = pos
    def complete(a):
        return a in types and a in shapes and a in offsets
    blocks = {}
    for a, head in records(url, addresses, 152, workers, folder / "objects"):
        if head[:2] != bytes((1, 0)):
            raise ValueError("Unsupported object header")
        links = []
        for tag, val in header_fields(head, 16):
            if tag == 16:
                links.append(struct.unpack("<QQ", val))
            else:
                accept(a, tag, val)
        if not complete(a):
            for link, size in links:
                if not 32 <= size <= 1 << 20:
                    raise ValueError("Unexpected extension size")
                blocks[link] = (a, size)
    # When a field is moved to an extension it is usually its first message.
    for link, msg in records(url, blocks, 32, workers, folder / "types"):
        for tag, val in header_fields(msg):
            accept(blocks[link][0], tag, val)
    pending = {a for a in addresses if not complete(a)}
    if pending:
        print("Checking full extensions", len(pending), flush=True)
        for link, (a, size) in blocks.items():
            if a in pending:
                blob = fetch(url, [(link, link+size)])[link, link+size]
                for tag, val in header_fields(blob):
                    accept(a, tag, val)
    missing = [a for a in addresses if not complete(a)]
    if missing:
        # Some v1 object headers move required fields beyond the short prefix and
        # the first continuation messages. Resolve these by name with libhdf5.
        if by_address is None:
            raise ValueError(f"Missing fields at {missing[:3]}, total {len(missing)}")
        import h5py
        from experiments.public_windows import HeaderReader
        print("Checking extended headers by name", len(missing), flush=True)
        with h5py.File(HeaderReader(url, block=131072), "r") as h:
            for a in missing:
                name = by_address[a]
                ds = h[name]
                pos = ds.id.get_offset()
                if (h5py.h5o.get_info(ds.id).addr != a or ds.shape != (3,12000)
                        or ds.dtype != np.dtype("<f4") or pos is None
                        or ds.id.get_storage_size()!=144000 or not 0 <= pos < 512 << 30
                        or (a in offsets and offsets[a]!=pos)):
                    raise ValueError(f"Unexpected CEED layout at {name}")
                offsets[a] = pos
                print("Resolved", name, int(a), pos, flush=True)
        HeaderReader._block.cache_clear()
    return offsets


def index(url, folder, frame, workers):
    path = folder / "lookup.npz"
    if path.is_file():
        with np.load(path) as f:
            if np.array_equal(f["names"], frame.trace_name.to_numpy(str)):
                return f["offset"]
        raise ValueError("CEED row order changed")
    v = fetch(url, [(0, 760)])[0, 760]
    if v[:9] != b"\x89HDF\r\n\x1a\n\x00" or struct.unpack_from("<QQ", v, 120) != (136, 680):
        raise ValueError("Unrecognized archive layout")
    root = heaps(url, {680: ""}, workers, folder / "root")[""]
    need = set(frame.source_id)
    trees, groups = {}, {}
    for _, off, _, kind, tree, heap in descendants(url, {136: ""}, workers, folder / "root"):
        event = string_at(root, off)
        if kind == 1 and event in need:
            trees[tree] = event
            groups[heap] = event
    if set(trees.values()) != need:
        raise ValueError("Missing event groups")
    print(folder, "events", len(trees), flush=True)
    strings = heaps(url, groups, workers, folder / "events")
    obj = {}
    for event, off, a, kind, _, _ in descendants(url, trees, workers, folder / "events"):
        name = event + "/" + string_at(strings[event], off)
        if kind != 0 or name in obj:
            raise ValueError("Unexpected waveform link")
        obj[name] = a
    print(folder, "waveforms", len(obj), flush=True)
    arr = frame.trace_name.map(obj)
    if arr.isna().any():
        raise ValueError("Missing waveform keys")
    addresses = set(arr.to_numpy(int))
    offsets = dataset_offsets(url, addresses, folder, workers, {v:k for k,v in obj.items()})
    offset = arr.map(offsets).to_numpy(int)
    np.savez(path, names=frame.trace_name.to_numpy(str), offset=offset)
    return offset


def read_year(root, year):
    columns = ["source_origin_time", "source_latitude_deg", "source_longitude_deg",
               "source_depth_km", "source_magnitude", "source_magnitude_type",
               "trace_npts", "trace_sampling_rate_hz", "trace_component_order",
               "path_ep_distance_km", "station_elevation_m", "station_depth_km",
               "station_instrument", "station_network_code", "station_code", "trace_unit",
               "trace_p_status", "trace_p_arrival_sample", "trace_p_time", "trace_name"]
    df = pd.read_csv(root / f"metadatanc{year}.csv", usecols=columns, low_memory=False)
    df["source_id"] = df.trace_name.str.split("/", n=1).str[0]
    df["year"] = year
    keep = ((df.trace_sampling_rate_hz == 100) & (df.trace_component_order == "ENZ") &
            (df.trace_p_status == "manual") & df.trace_unit.isin(["1e-6m/s", "1e-6m/s**2"]) &
            (df.trace_npts == 12000) & df.trace_p_arrival_sample.between(0, 11500) &
            df.source_magnitude.between(-.5, 9.5))
    if not df.trace_name.is_unique or not (df.groupby("source_id").source_magnitude.nunique() == 1).all():
        raise ValueError("Inconsistent event labels or duplicate traces")
    return df[keep].reset_index(drop=True)


def assemble(root, study):
    sys.path.insert(0, str(study.resolve()))
    from prep_data import assign_folds, sequence_clusters
    dfs, blocks, rows = [], [], []
    for year in YEARS:
        folder = root / str(year)
        df = read_year(root, year)
        raw = np.load(folder / "raw5.npy", mmap_mode="r")
        if len(df) != len(raw) or json.loads((folder / "raw5.json").read_text())["completed"] != len(raw):
            raise ValueError("Incomplete waveform file")
        good = np.isfinite(raw).all((1, 2)) & (np.abs(raw[:, 2]).max(1) > 0)
        rows.append(np.flatnonzero(good))
        dfs.append(df[good].copy())
        blocks.append(raw)
    df = pd.concat(dfs, ignore_index=True)
    if not df.trace_name.is_unique:
        raise ValueError("Duplicate record between years")
    # Keep float32. There is no future-dependent scale factor on this test.
    d = np.lib.format.open_memmap(root / "prefix.npy", "w+", "f4", (len(df), 3, 500))
    pos = 0
    for raw, indices in zip(blocks, rows):
        for j in range(0, len(indices), 10000):
            part = raw[indices[j:j+10000]]
            d[pos:pos+len(part)] = part*1.e-6
            pos += len(part)
    d.flush()
    df["t"] = pd.to_datetime(df.source_origin_time, format="ISO8601", utc=True).astype("int64")/1.e9
    ev = df.groupby("source_id", sort=False).agg(
        t=("t", "first"), mag=("source_magnitude", "first"), lat=("source_latitude_deg", "first"),
        lon=("source_longitude_deg", "first"), depth=("source_depth_km", "first"),
        records=("trace_name", "size")).reset_index()
    ev["m4"], ev["m5"] = ev.mag.ge(4).astype(int), ev.mag.ge(5).astype(int)
    ev["cluster"] = sequence_clusters(ev, .25)
    ev["fold"] = assign_folds(ev, 5)
    ev.to_csv(root / "events.csv", index=False)
    ei = df.source_id.map(dict(zip(ev.source_id, ev.index))).to_numpy(int)
    station = df.station_network_code+"."+df.station_code
    st = np.column_stack([(df.trace_unit == "1e-6m/s**2").to_numpy(float),
                          df.station_elevation_m.fillna(0).to_numpy(float)/1000,
                          df.station_depth_km.fillna(0).to_numpy(float)] +
                         [(df.station_instrument == c).to_numpy(float) for c in KINDS])
    hyp = np.hypot(df.path_ep_distance_km, df.source_depth_km.fillna(10).clip(lower=0))
    np.savez(root / "meta.npz", event=ei, station=np.unique(station, return_inverse=True)[1],
             mag=df.source_magnitude.to_numpy("f4"), fold=ev.fold.to_numpy()[ei],
             cluster=ev.cluster.to_numpy()[ei], static=st.astype("f4"), hyp_km=hyp.to_numpy("f4"),
             family=df.station_instrument.to_numpy(str), mag_type=df.source_magnitude_type.to_numpy(str),
             year=df.year.to_numpy(int), time=pd.to_datetime(df.trace_p_time, utc=True, format="ISO8601").astype("int64"))
    print("CEED", len(df), "events", len(ev), "clusters", ev.cluster.nunique())
    print(ev.groupby("fold")[["records", "m4", "m5"]].sum().to_string())
    print("M5 sequences", ev.loc[ev.mag >= 5, "cluster"].nunique())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study", type=Path)
    ap.add_argument("root", type=Path)
    ap.add_argument("--workers", type=int, choices=(1, 2), default=1)
    ap.add_argument("--year", type=int, choices=YEARS)
    args = ap.parse_args()
    for year in YEARS:
        if args.year and args.year != year:
            continue
        root = args.root / str(year)
        root.mkdir(exist_ok=True, parents=True)
        frame = read_year(args.root, year)
        url = BASE + f"waveformsnc{year}.hdf5"
        offset = index(url, root, frame, args.workers)
        starts = offset + 4*frame.trace_p_arrival_sample.round().to_numpy(int)
        batches(url, root, starts, np.full(len(offset), 48000), "<f4", args.workers, reverse=False)
    if not args.year:
        assemble(args.root, args.study)
