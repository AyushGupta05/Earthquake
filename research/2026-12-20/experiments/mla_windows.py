"""P138–139. Select regional MLAAPDE records, read only three native five-second spans.

No catalogue IDs or waveforms are exported to the report. Both the monthly
selection and the bytes of each downloaded array are fingerprinted. Remote
files are addressed only by the pre-specified months.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from time import sleep

import numpy as np
import pandas as pd

from experiments.public_windows import HeaderReader, MIRROR, fetch, session
from experiments.replay_identity import file_id


BASE = MIRROR + "mlaapde/"
ROOT = Path(".cache/mlaapde")
PINS = Path("results/mlaapde/windows.json")
MONTHS = tuple(str(y)+f"{m:02}" for y in range(2019,2023)
               for m in range(1,13) if y < 2022 or m <= 4)
PHASES = ("P","Pg","Pn")
BOXES = ((30,52,-135,-110),(30,52,0,24),(15,43,75,135))
CODES = ("source_id","station_network_code","station_code","trace_channel","trace_name",
         "source_magnitude_type","source_origin_time","trace_start_time")
NUM = ("source_magnitude","source_depth_km","source_latitude_deg","source_longitude_deg",
       "station_elevation_m","station_latitude_deg","station_longitude_deg",
       "trace_sampling_rate_hz","path_ep_distance_km")
FIELDS = CODES + NUM + tuple("trace_"+name+"_"+k for name in PHASES
                             for k in ("arrival_sample","status"))
SCHEMA = dict(component_order=b"ZNE", dimension_order=b"CW", sampling_rate=40,
              instrument_response=b"not response corrected",measurement=b"raw",units=b"counts")
LIMIT = 1024
LENGTH = 200


def path_of(root, month):
    if month not in MONTHS:
        raise ValueError("Unknown monthly file")
    return root/"metadata"/f"metadata_{month}.csv.gz"


def acquire_meta(root, month):
    target = path_of(root,month)
    if target.is_file():
        return
    target.parent.mkdir(exist_ok=True,parents=True)
    tmp = target.with_suffix(".part")
    for trial in range(4):
        try:
            with session().get(BASE+target.stem,stream=True,timeout=(10,100)) as r:
                r.raise_for_status()
                if r.status_code != 200:
                    raise ValueError("Expected a complete metadata response")
                count = 0
                with gzip.open(tmp,"wb",compresslevel=2) as out:
                    for data in r.iter_content(131072):
                        if not count and b"source_id" not in data[:200]:
                            raise ValueError("Unexpected metadata")
                        count += len(data)
                        out.write(data)
                if count <= 1000 or int(r.headers.get("Content-Length",count)) != count:
                    raise ValueError("Incomplete metadata")
                tmp.replace(target)
                return
        except (OSError,ValueError):
            if trial == 3:
                raise
            sleep(trial+2)


def trace(key):
    """A single unbucketed record has a 2-D dataset in place of the 3-D bucket."""
    m = re.fullmatch(r"(bucket[0-9]+)(?:\$([0-9]+),:3,:([0-9]+))?",key)
    if m is None:
        raise ValueError("Unrecognized trace selector")
    return m[1], None if m[2] is None else int(m[2]), None if m[3] is None else int(m[3])


def identify(frame, month):
    if month not in MONTHS or not set(FIELDS) <= set(frame):
        raise ValueError("Wrong monthly schema or sample limit")
    x = frame.copy()
    for key in NUM:
        x[key] = pd.to_numeric(x[key],errors="coerce")
    arrivals = []
    for ph in PHASES:
        sample = pd.to_numeric(x[f"trace_{ph}_arrival_sample"],errors="coerce")
        valid = x[f"trace_{ph}_status"].isin(("manual","automatic"))
        arrivals.append(sample.where(valid & (sample >= 0.) & (sample % 1. == 0.)).fillna(np.inf))
    times = np.column_stack(arrivals)
    x["phase"] = np.asarray(PHASES)[np.argmin(times,axis=1)]
    x["pick"] = np.min(times,axis=1)
    use = x.path_ep_distance_km.between(0.,1000.) & np.isfinite(x.pick)
    stats = dict(total=len(x),regional=int(use.sum()))
    for south,north,west,east in BOXES:
        use &= ~(x.source_latitude_deg.between(south,north) &
                 x.source_longitude_deg.between(west,east))
    x = x[use].copy()
    stats["outside"] = len(x)
    keep = np.isfinite(x[list(NUM)]).all(axis=1)
    for col in CODES:
        keep &= x[col].fillna("").astype(str).str.strip().ne("")
    keep &= (x.source_depth_km.between(0.,800.) & x.source_magnitude.between(-.5,9.5)
             & x.trace_channel.isin(("BH","HH","HN")) & x.trace_sampling_rate_hz.eq(40))
    for key in ("source","station"):
        keep &= (x[key+"_latitude_deg"].between(-90,90) & x[key+"_longitude_deg"].between(-180,180))
    x = x.loc[keep].copy()
    x["pick"] = x.pick.astype("int64")
    x["month"] = month
    if not len(x) or x.trace_name.duplicated().any():
        raise ValueError("Empty or ambiguous monthly candidates")
    origins = pd.to_datetime(x.source_origin_time,utc=True,format="ISO8601")
    starts = pd.to_datetime(x.trace_start_time,utc=True,format="ISO8601")
    if not origins.dt.strftime("%Y%m").eq(month).all():
        raise ValueError("Origin month inconsistent")
    observed = (starts + pd.to_timedelta(x.pick / 40.,unit="s")) >= origins
    stats["early"] = int((~observed).sum())
    x = x[observed].copy()
    x["time"] = (origins-pd.Timestamp("1970-01-01",tz="UTC")).dt.total_seconds()
    ok = []
    for name, pick in zip(x.trace_name,x.pick,strict=True):
        _, _, n = trace(name)
        ok.append(n is None or pick+LENGTH <= n)
    x = x.loc[ok].copy()
    x["rank_key"] = [hashlib.sha256(f"P138|{month}|{key}".encode()).hexdigest()
                     for key in x.trace_name]
    x = x.sort_values(["rank_key","trace_name"]).reset_index(drop=True)
    before = len(x)
    x = x.drop_duplicates(["source_id","station_network_code","station_code"])
    stats.update(eligible=len(x), duplicates=before-len(x))
    if not len(x):
        raise ValueError("No valid station arrivals")
    return x, stats


def selection(root, month, remainder=False):
    path = path_of(root,month)
    with gzip.open(path,"rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    x = pd.read_csv(path,usecols=list(FIELDS),dtype={k:str for k in CODES},low_memory=False,
                    keep_default_na=False,na_values=["","nan"])
    x, stats = identify(x, month)
    x = (x.iloc[LIMIT:] if remainder else x.iloc[:LIMIT]).reset_index(drop=True)
    automatic = sum(int(((x.phase==name) & (x["trace_"+name+"_status"]=="automatic")).sum())
                    for name in PHASES)
    token = "".join(x.rank_key).encode()
    return x, dict(**stats, metadata=digest, selected=len(x), automatic=automatic,
                   sample=hashlib.sha256(token).hexdigest())


def layout(url, buckets):
    if os.environ.get("H5LIB") and os.environ["H5LIB"] not in sys.path:
        sys.path.append(os.environ["H5LIB"])
    import h5py
    out = {}
    with h5py.File(HeaderReader(url),"r") as source:
        fmt = source["data_format"]
        for name,value in SCHEMA.items():
            if fmt[name][()] != value:
                raise ValueError("Unexpected data format for "+name)
        for name in sorted(buckets):
            a = source["data"][name]
            pos = a.id.get_offset()
            if (pos is None or a.chunks is not None or a.dtype.str not in ("<f8","<f4")
                    or a.compression is not None or a.ndim not in (2,3) or a.shape[-2]!=3):
                raise ValueError("Unsupported HDF5 layout")
            out[name] = pos, a.shape, a.dtype.str
    return out


def spans(name, start, info):
    bucket, row, size = trace(name)
    pos, shape, dtype = info[bucket]
    if row is None:
        if len(shape) != 2:
            raise ValueError("Expected a single record")
        row, size = 0, shape[1]
    elif len(shape)!=3 or row>=shape[0] or size>shape[-1]:
        raise ValueError("Invalid record in bucket")
    if shape[-2]!=3 or not isinstance(start,(int,np.integer)) or start<0 or start+LENGTH>size:
        raise ValueError("Missing five-second window")
    width = np.dtype(dtype).itemsize
    base = pos + (row*3*shape[-1]+int(start))*width
    return [(base+c*shape[-1]*width,base+(c*shape[-1]+LENGTH)*width) for c in range(3)]


def native(x, month, target):
    url = BASE+f"waveforms_{month}.hdf5"
    info = layout(url,{trace(k)[0] for k in x.trace_name})
    intervals = [spans(k,z,info) for k,z in zip(x.trace_name,x.pick,strict=True)]
    dtypes = [info[trace(k)[0]][2] for k in x.trace_name]
    order = sorted(range(len(x)),key=lambda j:intervals[j][0])
    waves = np.full((len(x),3,LENGTH),np.nan,dtype="<f8")
    for i in range(0,len(order),48):
        ids = order[i:i+48]
        blocks = fetch(url,[s for j in ids for s in intervals[j]])
        for j in ids:
            waves[j] = np.frombuffer(b"".join(blocks[s] for s in intervals[j]),
                                     dtype=dtypes[j]).reshape(3,LENGTH)
    tmp = target.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.save(f,waves,allow_pickle=False)
    tmp.replace(target)


def valid(a):
    if a.ndim!=3 or a.shape[1:]!=(3,LENGTH) or a.dtype.str!="<f8":
        raise ValueError("Invalid native windows")
    return np.isfinite(a).all(axis=(1,2)) & np.any(a!=0.,axis=(1,2))


def acquire(root, month, expected=None, offline=False, remainder=False):
    if not offline:
        acquire_meta(root,month)
    x,stats = selection(root,month,remainder)
    if expected is not None and any(expected.get(k)!=v for k,v in stats.items()):
        raise ValueError("Input or selection drift for "+month)
    folder = root/("supplement" if remainder else "windows")
    folder.mkdir(parents=True,exist_ok=True)
    target = folder/(month+".npy")
    key = folder/(month+".json")
    if not offline and not (target.exists() and key.exists()):
        native(x,month,target)
        key.write_text(json.dumps(dict(**stats, file=file_id(target)),sort_keys=True))
    if json.loads(key.read_text()) != dict(**stats,file=file_id(target)):
        raise ValueError("Month does not match input files")
    data = np.load(target,mmap_mode="r")
    if len(data)!=len(x):
        raise ValueError("Trace count mismatch")
    summary = dict(**stats, usable=int(valid(data).sum()), file=file_id(target))
    if expected is not None and expected != summary:
        raise ValueError("Window mismatch for "+month)
    print(month,len(data),summary["usable"],flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--workers",type=int,choices=range(1,5),default=2)
    p.add_argument("--offline",action="store_true")
    p.add_argument("--record",action="store_true")
    p.add_argument("--remainder",action="store_true")
    args = p.parse_args()
    months = [m for m in MONTHS if m >= "202107" or not args.remainder]
    pins = PINS.with_name("supplement.json") if args.remainder else PINS
    if args.record == pins.exists():
        p.error("Use --record only on first acquisition. Existing fingerprints must be verified")
    source = {} if args.record else json.loads(pins.read_text())
    if not args.record and set(source) != set(months):
        raise ValueError("Incomplete month manifest")
    def run(k):
        return acquire(args.root,k,source.get(k),args.offline,args.remainder)
    with ThreadPoolExecutor(args.workers) as ex:
        report = dict(zip(months,ex.map(run,months),strict=True))
    if args.record:
        pins.parent.mkdir(parents=True,exist_ok=True)
        with pins.open("x") as f:
            json.dump(report,f,sort_keys=True,indent=2)
            f.write("\n")
