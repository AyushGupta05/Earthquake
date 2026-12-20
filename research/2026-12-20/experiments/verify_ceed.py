"""P53. Build a separate CEED workspace grouped by coordinates read from earthquake headers."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from experiments.ceed_origins import read, KEYS, PINS
from experiments.prepare_ceed import BASE, YEARS
from experiments.overlap import secs
from experiments.replay import THRESHOLDS


def distance(lat,lon,u,v):
    a,b,c,d = np.deg2rad([lat,lon,u,v])
    sq = np.sin((a-c)*.5)**2+np.cos(a)*np.cos(c)*np.sin((b-d)*.5)**2
    return 2*6371.*np.arcsin(np.sqrt(sq.clip(0.,1.)))


def index(root,key):
    orig = root/"ceed" if int(key[2:])>=2019 else root/"transfer_ceed"
    return orig/f"metadata{key}.csv"


def view(root,key,check):
    cols = ["trace_name","source_magnitude","source_depth_km","path_ep_distance_km",
            "source_origin_time","source_latitude_deg","source_longitude_deg"]
    df = pd.read_csv(index(root,key),usecols=cols,low_memory=False)
    df["name"] = df.trace_name.str.split("/",n=1).str[0]
    place = read(root,key,check)
    v = place.reindex(df.name)
    if v.isna().any().any():
        raise ValueError("Event groups missing for CSV rows")
    gap = abs(distance(df.source_latitude_deg,df.source_longitude_deg,v.latitude,v.longitude)
              -df.path_ep_distance_km.to_numpy())
    where = df.groupby("name").source_latitude_deg.nunique()
    high = df.groupby("name").source_magnitude.max()>=5
    np.testing.assert_allclose(df.source_magnitude,v.magnitude,rtol=0.,atol=1.e-5)
    np.testing.assert_allclose(df.source_depth_km,v.depth_km,rtol=0.,atol=1.e-5)
    if (df.groupby("name").source_origin_time.nunique()!=1).any():
        raise ValueError("Varying origin times")
    row = dict(file=key,events=len(where),csv_multiple_latitude=int((where>1).sum()),
            high_events=int(high.sum()),high_multiple=int((high&(where>1)).sum()),n=len(df),
            distance_median_km=np.nanmedian(gap),distance_p99_km=np.nanquantile(gap,.99),
            distance_max_km=np.nanmax(gap),invalid=int((~np.isfinite(gap)).sum()),
            sha256=sha256((root/"place"/key/"events.csv").read_bytes()).hexdigest())
    return row,df


def h5check(root,dest,keys):
    import h5py
    from experiments.public_windows import HeaderReader
    rows,summary = [],[]
    for key in keys:
        stat,df = view(root,key,PINS.exists())
        place = read(root,key,PINS.exists())
        ids = sorted({0,len(df)//2,len(df)-1,int(df.source_magnitude.argmax())})
        with h5py.File(HeaderReader(BASE+"waveforms"+key+".hdf5",block=131072),"r") as h:
            for i in ids:
                name = df.name.iloc[i]
                event = dict(h[name].attrs)
                station = dict(h[df.trace_name.iloc[i]].attrs)
                if name!=event["event_id"]:
                    raise ValueError("Wrong HDF5 event object")
                t = secs(pd.Series([event["event_time"],df.source_origin_time.iloc[i]]))
                if abs(t[0]-t[1])>1.e-6:
                    raise ValueError("Inconsistent origin time")
                for col in ("latitude","longitude","depth_km","magnitude"):
                    if event[col]!=place.loc[name,col]:
                        raise ValueError("Inconsistent event data")
                for col in ("latitude","longitude"):
                    np.testing.assert_allclose(station[col],df[f"source_{col}_deg"].iloc[i],atol=1.e-5,rtol=0.)
                rows.append(dict(file=key,record=i,source_id=name,event_lat=event["latitude"],
                        event_lon=event["longitude"],station_lat=station["latitude"],
                        station_lon=station["longitude"]))
        HeaderReader._block.cache_clear()
        print(key,stat,flush=True)
        summary.append(stat)
    name = "all" if keys==KEYS else ("_".join(keys))
    pd.DataFrame(rows).to_csv(dest/f"place_check_{name}.csv",index=False)
    pd.DataFrame(summary).to_csv(dest/f"place_summary_{name}.csv",index=False)


def link(source,dest):
    real = source.resolve(strict=True)
    if dest.exists():
        if dest.resolve()!=real:
            raise ValueError("Use a fresh correction workspace")
        return
    dest.symlink_to(real,target_is_directory=real.is_dir())


def stats(old,new):
    report = []
    cross = old.fold.groupby(new.cluster).transform("nunique").to_numpy()>1
    initial = distance(old.lat,old.lon,new.lat,new.lon)
    for t in (0,4,5):
        m = (new.mag>=t).to_numpy() if t else np.ones(len(new),bool)
        u = new[m]
        report.append(dict(threshold=t,events=len(u),records=u.records.sum(),
             old_seq=old.cluster[m].nunique(),new_seq=u.cluster.nunique(),split_sequences=new.cluster[m&cross].nunique(),
             affected_events=int((m&cross).sum()),affected_records=int(new.records[m&cross].sum()),
             reassigned=int(new.records[m&(new.fold!=old.fold)].sum()),
             median_offset_km=np.median(initial[m]),max_offset_km=initial[m].max()))
    return pd.DataFrame(report)


def build(root,dest,study):
    sys.path.insert(0,str(study.resolve()))
    from prep_data import assign_folds, sequence_clusters
    data = root/"ceed"
    work = root/"verified"
    alt = work/".cache"
    folder = alt/"ceed"
    out = dest/"verified"
    folder.mkdir(exist_ok=True,parents=True)
    out.mkdir(exist_ok=True,parents=True)
    link(out,work/"results")
    for name in ("prefix.npy","spectra.npy","spectra.json","motion.npz","cosensor.npz",
                 "direction.npy","direction.json"):
        link(data/name,folder/name)
    for lib in list(root.glob("*.dylib"))+list(root.glob("*.so")):
        link(lib,alt/lib.name)
    for cat in THRESHOLDS:
        copy = alt/cat
        copy.mkdir(exist_ok=True)
        for name in ("events.csv","meta.npz"):
            link(root/cat/name,copy/name)
    for yy in YEARS:
        link(data/f"metadatanc{yy}.csv",folder/f"metadatanc{yy}.csv")
        link(data/str(yy),folder/str(yy))
    original = pd.read_csv(data/"events.csv",float_precision="round_trip")
    frames,seen = [],[]
    for year in YEARS:
        key = f"nc{year}"
        seen.append(view(root,key,PINS.exists())[0])
        frames.append(read(root,key,PINS.exists()))
    loc = pd.concat(frames,verify_integrity=True).loc[original.source_id]
    np.testing.assert_allclose(loc.magnitude,original.mag,rtol=0.,atol=1.e-5)
    new = original.copy()
    new["lat"] = loc.latitude.to_numpy()
    new["lon"] = loc.longitude.to_numpy()
    new["cluster"] = sequence_clusters(new,.25)
    new["fold"] = assign_folds(new,5)
    if (new.groupby("cluster").fold.nunique()!=1).any() or set(new.fold)!=set(range(5)):
        raise ValueError("Damaged sequence grouping")
    with np.load(data/"meta.npz") as z:
        meta = dict(z)
    for col in ("fold","cluster"):
        np.testing.assert_array_equal(original[col].to_numpy()[meta["event"]],meta[col])
        meta[col] = new[col].to_numpy()[meta["event"]]
    if (folder/"meta.npz").exists():
        with np.load(folder/"meta.npz") as z:
            for k,v in meta.items():
                np.testing.assert_array_equal(z[k],v)
    else:
        np.savez(folder/"meta.npz",**meta)
    new.to_csv(folder/"events.csv",index=False)
    report = stats(original,new)
    report.to_csv(dest/"ceed_split_repair.csv",index=False)
    pd.DataFrame(seen).to_csv(out/"place_train.csv",index=False)
    print(report.to_string(index=False))
    print(new.groupby("fold")[["records","m4","m5"]].sum().to_string())
    state = dict(rows=len(meta["fold"]),event_sha=sha256((folder/"events.csv").read_bytes()).hexdigest(),
                 input_sha=sha256((folder/"meta.npz").read_bytes()).hexdigest())
    (out/"split.json").write_text(json.dumps(state,indent=2)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--h5check",action="store_true")
    p.add_argument("--files",nargs="+",choices=KEYS,default=KEYS)
    a = p.parse_args()
    if a.h5check:
        h5check(a.root,a.dest,a.files)
    else:
        build(a.root,a.dest,a.study)
