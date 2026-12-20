"""Audit sequence folds for shared samples and shared station times.

Exact hash duplicates do not imply a label leak on their own (dead initial
segments occur). Time overlaps need not carry identical sensor measurements.
All sensitivity exclusions act on predictions only, without training again.
"""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.metrics import metadata, summarize
from experiments.replay import DURATIONS


def pairs(key, start, width):
    """Pairs in the same stream with a positive-duration overlap."""
    if (len(key)!=len(start) or not np.isfinite(start).all()
            or width<=0 or not np.isfinite(width)):
        raise ValueError("Invalid window index")
    order = np.lexsort((start,key))
    k, x = key[order], start[order]
    left, right = [], []
    lag = 1
    while lag < len(order):
        good = (k[lag:]==k[:-lag]) & (x[lag:]-x[:-lag]<width)
        if not good.any():
            break
        left.append(order[:-lag][good])
        right.append(order[lag:][good])
        lag += 1
    if not left:
        return np.array([],int),np.array([],int)
    return np.concatenate(left),np.concatenate(right)


def hash_prefixes(raw, ind, rate):
    """Exact finite three-component matches at native rate, including all-zero prefixes."""
    result = np.empty((len(ind),len(DURATIONS)), dtype="V16")
    zero = np.zeros(result.shape,bool)
    for i in range(0,len(ind),2048):
        batch = raw[ind[i:i+2048]]
        for j,sec in enumerate(DURATIONS):
            sizes = np.rint(rate[i:i+len(batch)]*sec).astype(int)
            for length in np.unique(sizes):
                ids = np.flatnonzero(sizes==length)
                a = np.ascontiguousarray(batch[ids,:,:length])
                if length<1 or a.shape[2]!=length or not np.isfinite(a).all():
                    raise ValueError("Invalid waveform")
                # -0 and +0 represent the same measurement.
                a[a==0] = 0
                zero[i+ids,j] = ~a.any((1,2))
                result[i+ids,j] = [hashlib.blake2b(row,digest_size=16).digest() for row in a]
    return result,zero


def secs(values):
    ts = pd.to_datetime(values, utc=True, format="ISO8601")
    if ts.isna().any():
        raise ValueError("Missing start time")
    return ts.astype("datetime64[ns, UTC]").astype("int64").to_numpy()/1.e9


def sensor_code(station, family):
    return pd.factorize(pd.MultiIndex.from_arrays([station, family]))[0]


def select_frame(cat, folder):
    df = pd.read_pickle(folder/"selected.pkl")[0]  # generated locally by the preparation code
    if cat=="cwa":
        if not df.year.is_monotonic_increasing:
            raise ValueError("Year order changed")
        valid = []
        for year,part in df.groupby("year",sort=True):
            with np.load(folder/str(year)/"index.npz") as z:
                if not np.array_equal(part.trace_p_arrival_sample.round().to_numpy(int),z["pick"]):
                    raise ValueError("P-pick order changed")
                valid.append(z["valid"])
        df = df[np.concatenate(valid)]
    return df.iloc[np.load(folder/"raw_rows.npy")].reset_index(drop=True)


def sources(cat, folder, y, study):
    with np.load(folder/"meta.npz") as z:
        station = z["station"]
        rate = z["rate"] if "rate" in z else np.full(len(y),100.)
        if cat=="ceed":
            stream = sensor_code(station,z["family"])
            stamps = z["time"].astype(float)/1.e9
            if not ((stamps>1.5e9)&(stamps<1.8e9)).all():
                raise ValueError("Check CEED timestamps and resolution")
    idx = np.arange(len(y))
    tests = {}
    sys.path.insert(0,str(study.resolve()))
    if cat=="ceed":
        file = "prefix.npy"
        tests["sensor_time"] = stream,stamps
    elif cat=="chile":
        # Origin time and P index do not specify the absolute start of the
        # released archive window. Only compare exact prefixes here.
        file = "raw_pick.npy"
    elif cat=="geofon":
        import geofon_prep as prep
        df = prep.select(pd.read_csv(folder/"metadata.csv",low_memory=False),2000)
        if not np.array_equal(df.source_magnitude.to_numpy("f4"),y):
            raise ValueError("Unexpected station order")
        file = "native.npy"
        stamps = secs(df.trace_start_time)+df.trace_P_arrival_sample.round().to_numpy()/rate
        tests["sensor_time"] = sensor_code(station,df.trace_channel),stamps
    else:
        file = "raw5.npy"
        idx = np.load(folder/"raw_rows.npy")
        if cat=="instance":
            from prep_data import CSV
            use = ["trace_start_time","trace_P_arrival_sample","station_channels","source_magnitude"]
            df = pd.concat([pd.read_csv(CSV[s],usecols=use,keep_default_na=False)
                            for s in ("train","val","test")],ignore_index=True).iloc[idx]
            if not np.array_equal(df.source_magnitude.to_numpy("f4"),y):
                raise ValueError("Unexpected INSTANCE metadata order")
            with np.load(folder/"lookup.npz") as lookup:
                starts = lookup["pick"][idx]
            stamps = secs(df.trace_start_time)+starts/100.
            tests["sensor_time"] = sensor_code(station,df.station_channels),stamps
        else:
            df = select_frame(cat,folder)
            expected = df.mag if cat=="stead" else df.source_magnitude
            if not np.array_equal(expected.to_numpy("f4"), y):
                raise ValueError("Metadata alignment failure")
            starts = df.trace_p_arrival_sample.round().to_numpy(int)
            if cat=="cwa":
                key = pd.factorize(pd.MultiIndex.from_arrays([df.year,df.trace_name]))[0]
                tests["archive_trace"] = key,starts
            tests["sensor_time"] = sensor_code(station,df.trace_channel),df.t_p.to_numpy(float)
    raw = np.load(folder/file,mmap_mode="r")
    if len(idx)!=len(y) or len(rate)!=len(y):
        raise ValueError("Index length mismatch")
    return raw,idx,rate,tests
def exact_matches(digests, fold):
    ids, inv, counts = np.unique(digests,return_inverse=True,return_counts=True)
    lo,hi = np.full(len(ids),5),np.full(len(ids),-1)
    np.minimum.at(lo,inv,fold)
    np.maximum.at(hi,inv,fold)
    return counts[inv]>1, lo[inv]!=hi[inv]


def audit(cat, root, dest, study):
    folder = root/cat
    y,fold,ev,seq = metadata(folder,cat,full=cat!="ceed")
    tag = cat if cat!="ceed" else "ceed_local"
    high = y>=CUTOFF[tag]
    raw,idx,hz,tests = sources(cat,folder,y,study)
    digests,zero = hash_prefixes(raw,idx,hz)
    rows = []
    exclude = np.zeros(zero.shape,bool)
    for j,sec in enumerate(DURATIONS):
        same,across = exact_matches(digests[:,j],fold)
        masks = {"identical": (same,across)}
        for kind,(stream,start) in tests.items():
            if kind=="archive_trace":
                a,b = pairs(stream,start,100*sec)
            else:
                # Compare rounded sample clock times to avoid borderline float pairs.
                a,b = pairs(stream,np.rint(start*1.e6).astype(np.int64),sec*1000000)
            cross = fold[a]!=fold[b]
            all_rows, crossed = [np.zeros(len(y),bool) for _ in range(2)]
            all_rows[a] = all_rows[b] = True
            crossed[a[cross]] = crossed[b[cross]] = True
            masks[kind] = all_rows,crossed
        for kind,(mask,cross) in masks.items():
            exclude[:,j] |= cross
            rows.append(dict(catalogue=cat,seconds=sec,check=kind,n=len(y),shared=int(mask.sum()),
                             cross_fold=int(cross.sum()),high_cross=int((high&cross).sum()),
                             zero_cross=int((zero[:,j]&cross).sum()),
                             events=np.unique(ev[cross]).size,sequences=np.unique(seq[cross]).size))
        rows.append(dict(catalogue=cat,seconds=sec,check="union",n=len(y),shared=int(np.logical_or.reduce(
            [m[0] for m in masks.values()]).sum()), cross_fold=int(exclude[:,j].sum()),
            high_cross=int((high&exclude[:,j]).sum()),zero_cross=int((zero[:,j]&exclude[:,j]).sum()),
            events=np.unique(ev[exclude[:,j]]).size,sequences=np.unique(seq[exclude[:,j]]).size))
    np.savez(folder/"overlap.npz",exclude=exclude,fold=fold,zero=zero)
    table = pd.DataFrame(rows)
    table.to_csv(dest/f"overlap_{cat}.csv",index=False)
    print(table.to_string(index=False),flush=True)
def sensitivity(tag,root,dest):
    cat = tag.split("_")[0]
    folder = root/tag
    t = CUTOFF[tag]
    y,fold,ev,seq = metadata(root/cat,cat,full=cat!="ceed")
    with np.load(root/cat/"overlap.npz") as z:
        if not np.array_equal(fold,z["fold"]):
            raise ValueError("Inconsistent order")
        cross,zero = z["exclude"],z["zero"]
    from experiments.consensus import portfolio
    pts = portfolio(folder,t,tag.endswith("_local"))
    names = ["mix","P2","P3","P4","P5","free_no_price"]
    for source,name in (("pool","P11"),("joint","P11_joint")):
        path=folder/f"quantile_{source}.npz"
        if path.exists():
            with np.load(path) as z:
                pts[name]=z["P11"]
                names.append(name)
    if (folder/"rank_static.npz").exists():
        for file,key,name in [("ordered_full","P7","P7"),("moment_static","joint","P8"),
                              ("blend","P9","P9"),("rank_static","P10","P10")]:
            with np.load(folder/(file+".npz")) as z:
                pts[name] = z[key]
                names.append(name)
    rows = []
    for j,sec in enumerate(DURATIONS):
        for cut,mask in [("cross",cross[:,j]),("any_deadline_or_zero",cross.any(1)|zero[:,j])]:
            keep = ~mask
            for name in names:
                r = pts["mix"][keep,j]
                a = pts[name][keep,j]
                rows.append(dict(catalogue=tag,seconds=sec,method=name,exclude=cut,
                                 removed=mask.sum(),**summarize(y[keep],ev[keep],seq[keep],t,a,r)))
    output = pd.DataFrame(rows)
    output.to_csv(dest/f"overlap_sensitivity_{tag}.csv",index=False,float_format="%.12g")
    print(tag,output.query("method=='P5'")[["seconds","exclude","removed","d_MAE","d_tail"]].to_string(index=False))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("study", type=Path)
    ap.add_argument("catalogues", nargs="+",choices=CUTOFF)
    ap.add_argument("--root",type=Path,default=Path(".cache"))
    ap.add_argument("--dest",type=Path,default=Path("results"))
    ap.add_argument("--stage",choices=("all","audit","sensitivity"),default="all")
    args = ap.parse_args()
    seen = set()
    for tag in args.catalogues:
        cat = tag.split("_")[0]
        if args.stage != "sensitivity" and cat not in seen:
            audit(cat,args.root,args.dest,args.study)
            seen.add(cat)
        if args.stage != "audit":
            sensitivity(tag,args.root,args.dest)
