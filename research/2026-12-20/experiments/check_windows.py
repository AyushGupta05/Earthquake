"""Cross-check selected cached ranges against independent h5py name-based indexing."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from experiments.prepare_buckets import bucket_offsets
from experiments.prepare_ceed import read_year
from experiments.public_windows import HeaderReader, MIRROR


def indices(folder, cat, year):
    if cat in ("instance", "stead"):
        name = "instancecounts" if cat=="instance" else cat
        url = MIRROR + name + "/waveforms.hdf5"
        if cat=="instance":
            with np.load(folder/"lookup.npz") as z:
                z = dict(z)
        else:
            frame = pd.read_pickle(folder/"selected.pkl")[0]
            z = dict(bucket=frame.bnum.to_numpy(int), row=frame.row.to_numpy(int),
                     pick=frame.trace_p_arrival_sample.round().to_numpy(int))
        index = json.loads((folder/"index.json").read_text())
        offset, stride = bucket_offsets(z,index,"<f4" if cat=="stead" else "<i4")
        def key(i):
            return "data/bucket"+str(z["bucket"][i]), int(z["row"][i]), int(z["pick"][i])
    elif cat=="ceed":
        url = MIRROR + f"ceed/waveformsnc{year}.hdf5"
        frame = read_year(folder.parent, year)
        with np.load(folder/"lookup.npz") as z:
            if not np.array_equal(z["names"], frame.trace_name.to_numpy(str)):
                raise ValueError("Trace metadata changed")
            offset = z["offset"]+4*frame.trace_p_arrival_sample.round().to_numpy(int)
        def key(i):
            row = frame.iloc[i]
            return row.trace_name, None, int(round(row.trace_p_arrival_sample))
    elif cat=="cwa":
        url = MIRROR + f"cwa/waveforms_{year}.hdf5"
        df = pd.read_pickle(folder.parent/"selected.pkl")[0]
        with np.load(folder/"index.npz") as z:
            frame = df[df.year==year][z["valid"]]
            offset = (z["offset"]+8*z["pick"])[z["valid"]]
        def key(i):
            row = frame.iloc[i]
            return "data/"+row.trace_name, None, int(round(row.trace_p_arrival_sample))
    else:
        raise ValueError(cat)
    return url, key, np.argsort(offset, kind="stable")


def check(folder, cat, year, count):
    checkpoint = json.loads((folder/"raw5.json").read_text())
    url, key, order = indices(folder,cat,year)
    raw = np.load(folder/"raw5.npy", mmap_mode="r")
    if len(raw)!=len(order) or not (0<checkpoint["completed"]<=len(raw)):
        raise ValueError("Invalid cache or checkpoint")
    ranks = np.unique(np.linspace(0,checkpoint["completed"]-1,count).astype(int))
    if cat=="ceed" and year==2023:
        # A layout message not present in the short header reader. Check the
        # resulting cached samples again by name, independent of the byte index.
        index = np.flatnonzero(order==9435)
        if index.size!=1 or key(9435)[0]!="nc73854486/BG.US1..DP":
            raise ValueError("Expected extended-header recording changed")
        if index[0]<checkpoint["completed"]:
            ranks = np.union1d(ranks,index)
    print(cat, year, "checking", len(ranks), "samples", flush=True)
    rows = []
    with h5py.File(HeaderReader(url, block=131072), "r") as h:
        for rank in ranks:
            i = order[rank]
            path, row, pick = key(i)
            ds = h[path]
            sl = slice(pick,pick+500)
            expected = ds[:,sl] if row is None else ds[row,:,sl]
            if cat!="ceed":
                expected = expected[::-1]
            if not np.array_equal(expected,raw[i],equal_nan=True):
                raise ValueError(f"Independent indexing mismatch at {path} row {i}")
            rows.append(dict(catalogue=cat, year=year or 0, row=i, pick=pick, samples=expected.size,
                             dtype=str(expected.dtype), same=True))
            print(cat,year,i,"passed",flush=True)
    HeaderReader._block.cache_clear()
    return rows


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",nargs="+",help="e.g. cwa2014 ceed2019 instance stead")
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results/window_checks.csv"))
    p.add_argument("--count",type=int,default=5)
    args=p.parse_args()
    results = pd.read_csv(args.dest).to_dict("records") if args.dest.exists() else []
    for name in args.archive:
        if name.startswith(("ceed","cwa")):
            cat,year = name[:-4],int(name[-4:])
        else:
            cat,year = name,None
        folder=args.root/cat/(str(year) if year else "")
        results.extend(check(folder,cat,year,args.count))
        pd.DataFrame(results).drop_duplicates(["catalogue","year","row"]).to_csv(args.dest,index=False)
