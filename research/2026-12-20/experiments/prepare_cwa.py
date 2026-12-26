"""Reconstruct the Taiwan archive without downloading hundreds of GB.

Only supports the public CWA mirror's specific contiguous HDF5 layout. Inspect
group indexes in batches and retrieve exactly the P windows used in cwa_prep.py.
"""
import argparse
import json
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.prepare_buckets import batches, compact
from experiments.public_windows import MIRROR, fetch


def records(url, addresses, size, workers, cache=None):
    """Fetch fixed-size HDF5 metadata blocks in physical order."""
    a = sorted(set(addresses))
    if any(x < 0 or x > 512 << 30 for x in a) or len(a) > 500000:
        raise ValueError("Out-of-range metadata")
    if cache:
        cache.mkdir(exist_ok=True, parents=True)
    def job(i):
        addr = a[i:i+186]
        path = cache / f"{i}.npz" if cache else None
        if path and path.is_file():
            with np.load(path) as stored:
                if np.array_equal(stored["addr"], addr):
                    return stored["raw"].tobytes()
        parts = fetch(url, [(x, x+size) for x in addr])
        raw = b"".join(parts[x, x+size] for x in addr)
        if path:
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, addr=addr, raw=np.frombuffer(raw, "u1"))
            tmp.replace(path)
        return raw
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(a), 186*40):
            stop = min(start+186*40, len(a))
            idx = range(start, stop, 186)
            for i, buf in zip(idx, pool.map(job, idx)):
                if len(buf) != min(len(a)-i, 186)*size:
                    raise ValueError("Incorrect block size")
                for k, x in enumerate(a[i:i+186]):
                    yield x, buf[k*size:(k+1)*size]


def names(url, workers, folder):
    head = fetch(url, [(0, 1536)])[0, 1536]
    if head[:9] != b"\x89HDF\r\n\x1a\n\x00" or head[816:820] != b"\x11\0\x10\0":
        raise ValueError("Unexpected root")
    tree, heap = struct.unpack_from("<QQ", head, 824)
    if (tree, heap) != (840, 1384) or head[heap:heap+4] != b"HEAP":
        raise ValueError("Unrecognized symbol table")
    size, _, start = struct.unpack_from("<QQQ", head, heap+8)
    if not (0 < size < 1 << 26 and start < 512 << 30):
        raise ValueError("Invalid heap size")
    raw = fetch(url, [(start, start+size)])[start, start+size]
    level = head[tree+5]
    addresses = [tree]
    if level > 6:
        raise ValueError("Unexpected tree depth")
    while level >= 0:
        children = []
        for _, node in records(url, addresses, 544, workers):
            if node[:5] != b"TREE\0" or node[5] != level or not 0 < (count := struct.unpack_from("<H", node, 6)[0]) <= 32:
                raise ValueError("Unexpected index")
            children += [struct.unpack_from("<Q", node, 32+16*i)[0] for i in range(count)]
        level -= 1
        addresses = children
    found = {}
    for _, node in records(url, addresses, 328, workers, folder / "nodes"):
        if node[:5] != b"SNOD\x01" or not 0 < (count := struct.unpack_from("<H", node, 6)[0]) <= 8:
            raise ValueError("Invalid leaf")
        for i in range(count):
            off, addr = struct.unpack_from("<QQ", node, 8 + 40*i)
            if off >= len(raw) or b"\0" not in raw[off:off+256]:
                raise ValueError("Invalid name")
            key = raw[off:off+256].split(b"\0", 1)[0].decode("ascii")
            if key in found:
                raise ValueError("Duplicate name in archive")
            found[key] = addr
    return found


def layout(head):
    """Validate the v1 header, shape, float type and uncompressed location."""
    if head[:2] != b"\x01\0":
        raise ValueError("Unsupported dataset header")
    pos = 16
    dims = block = None
    for _ in range(struct.unpack_from("<H", head, 2)[0]):
        tag, length, flags = struct.unpack_from("<HHB", head, pos)
        pos += 8
        if tag == 0:
            break
        value = head[pos:pos+length]
        if len(value) != length or flags & 2:
            raise ValueError("Truncated or shared message")
        if tag == 1 and value[:2] == b"\x01\x02":
            dims = struct.unpack_from("<QQ", value, 8)
        elif tag == 3:
            if value[:8] != b"\x11\x20\x3f\0\x08\0\0\0":
                raise ValueError("Unexpected dtype")
        elif tag == 8 and value[:2] == b"\x03\x01":
            block = struct.unpack_from("<QQ", value, 2)
        pos += length
        if block and dims:
            break
    if not (dims and block and dims[0] == 3 and 0 < dims[1] <= 1000000 and
            0 < block[0] < 512 << 30 and block[1] == dims[1]*24):
        raise ValueError(f"Unsupported layout: {dims} {block}")
    return block[0], dims[1]


def index_year(folder, url, frame, workers):
    path = folder / "names.json"
    if not path.is_file():
        found = names(url, workers, folder)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(found))
        tmp.replace(path)
    found = json.loads(path.read_text())
    addr = frame.trace_name.map(found)
    print(folder, "indexed", len(found), "missing", addr.isna().sum(), flush=True)
    layouts = {a: layout(head) for a, head in records(url, addr.dropna().astype(int), 160, workers, folder / "objects")}
    offset = addr.map({a: v[0] for a, v in layouts.items()}).fillna(-1).to_numpy(int)
    length = addr.map({a: v[1] for a, v in layouts.items()}).fillna(0).to_numpy(int)
    pick = frame.trace_p_arrival_sample.round().to_numpy(int)
    valid = (offset > 0) & (pick >= 0) & (pick+500 <= length)
    print(folder, "length and lookup pass", valid.sum(), "/", len(frame), flush=True)
    np.savez(folder / "index.npz", offset=offset, length=length, pick=pick, valid=valid)
    return valid, offset[valid]+8*pick[valid], length[valid]*8


def align_years(frame, folder):
    """Keep the order within each year identical to the groupby used for extraction."""
    if frame.empty or frame.year.isna().any():
        raise ValueError("Expected nonempty selections with a year per row")
    if not frame.year.is_monotonic_increasing:
        frame = frame.sort_values("year", kind="stable").reset_index(drop=True)
    masks = {}
    for year, group in frame.groupby("year", sort=True):
        with np.load(folder / str(year) / "index.npz") as z:
            valid = z["valid"]
            if (valid.dtype!=bool or valid.shape!=(len(group),)
                    or not np.array_equal(z["pick"],group.trace_p_arrival_sample.round().to_numpy(int))):
                raise ValueError(f"Record order mismatch in {year}")
            masks[year] = valid
    return frame, masks


def combine(frame, counts, folder, prep, study):
    # Store one f32 window per row with a valid address. Filtering is applied only
    # after all years are joined, exactly as for the original archive.
    frame, masks = align_years(frame, folder)
    keep = np.concatenate(list(masks.values()))
    raw = np.lib.format.open_memmap(folder / "raw5.npy", "w+", "f4", (int(keep.sum()), 3, 500))
    pos = 0
    for year, mask in masks.items():
        if not mask.any():
            continue
        root = folder / str(year)
        arr = np.load(root / "raw5.npy", mmap_mode="r")
        if (arr.shape!=(int(mask.sum()),3,500)
                or json.loads((root / "raw5.json").read_text())["completed"] != len(arr)):
            raise ValueError("Incomplete year")
        for j in range(0, len(arr), 10000):
            part = arr[j:j+10000]
            raw[pos:pos+len(part)] = part
            pos += len(part)
    if pos != len(raw):
        raise ValueError("Size mismatch")
    raw.flush()
    scale, live, filtered = compact(raw, folder)
    keep[keep] = filtered
    counts["dropped_bad_waveform"] = int((~keep).sum())
    prep.OUT = folder
    prep.write_meta(frame[keep].reset_index(drop=True), scale, live, counts, 5)
    ref = json.loads((study / "results/cwa_folds.json").read_text())
    actual = json.loads((folder / "folds.json").read_text())
    for key in ["folds", "events", "clusters", "records"]:
        if actual[key] != ref[key]:
            raise ValueError(f"Unexpected {key}, do not replay before checking")
    print("Matched CWA sample and all original fold summaries.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--years", type=int, nargs="+")
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    p.add_argument("--index-only", action="store_true")
    args = p.parse_args()
    sys.path.insert(0, str(args.study.resolve()))
    import cwa_prep as prep
    path = args.folder / "selected.pkl"
    if not path.exists():
        pd.to_pickle(prep.select(args.folder), path)
    frame, counts = pd.read_pickle(path)
    for y, part in frame.groupby("year"):
        if args.years and y not in args.years:
            continue
        folder = args.folder / str(y)
        folder.mkdir(exist_ok=True)
        url = MIRROR + f"cwa/waveforms_{y}.hdf5"
        valid, offset, stride = index_year(folder, url, part, args.workers)
        if valid.any() and not args.index_only:
            batches(url, folder, offset, stride, "<f8", args.workers)
    if not args.years and not args.index_only:
        combine(frame, counts, args.folder, prep, args.study)


if __name__ == "__main__":
    main()
