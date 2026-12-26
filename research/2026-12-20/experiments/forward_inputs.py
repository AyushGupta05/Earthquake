"""P59. Validate the unmodified CEED forward test indexes and copy only the required windows."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from experiments.event_matches import origins,possible
from experiments.forward_release import KEYS,read,verify
from experiments.overlap import secs,hash_prefixes
from experiments.transport_data import static,vocabulary,signature
from experiments.verify_ceed import distance

UNITS = {"micro m/s":"1e-6m/s","micro m/s^2":"1e-6m/s**2"}
IDENTITY = ["event_id","event_time","event_latitude","event_longitude","event_magnitude",
            "network","station","location","instrument","component","unit","p_phase_time",
            "p_phase_index","station_elevation_m","station_depth_km","station_latitude",
            "station_longitude","event_type","p_phase_evaluation_mode","raw_sampling_rate"]
TRACE = ["event_id","network","station","location","instrument"]
FILES = read()


def checked(root,key,name):
    rel = key+"/"+name
    return verify(root/rel,FILES[rel])


def selection(a):
    return (a.event_type.eq("earthquake")&a.event_magnitude.between(-.5,9.5)
            &a.component.eq("ENZ")&a.unit.isin(UNITS)&a.p_phase_evaluation_mode.eq("manual")
            &a.p_phase_index.between(0,12288-500))


def validate(a,key):
    if a.duplicated(TRACE).any() or a[["event_id","station","network","instrument"]].isna().any().any():
        raise ValueError("Missing or repeated recording identifier")
    if not np.issubdtype(a.p_phase_index.dtype,np.integer):
        raise ValueError("Fractional P index")
    keep = selection(a)
    x = a[keep]
    if not len(x):
        raise ValueError("Empty period")
    for col,idx in [("event_time","event_time_index"),("p_phase_time","p_phase_index"),
                    ("s_phase_time","s_phase_index")]:
        difference = 100.*(secs(x[col])-secs(x.begin_time))-x[idx].to_numpy()
        if not np.isfinite(difference).all() or abs(difference).max()>.501:
            raise ValueError("Index is not consistent with the stored 100 Hz sampling grid")
    if not (x.s_phase_evaluation_mode.eq("manual")&(x.s_phase_index>x.p_phase_index)).all():
        raise ValueError("Inconsistent release inclusion criteria")
    if not x.event_time.str.startswith(key[-4:]).all():
        raise ValueError("Event outside test year")
    e = x.groupby("event_id")[["event_magnitude","event_time","event_latitude","event_longitude"]]
    if (e.nunique(dropna=False)!=1).any().any():
        raise ValueError("Inconsistent source coordinates, time or label")
    for label in ("event","station"):
        if not (x[label+"_latitude"].between(-90,90)&x[label+"_longitude"].between(-180,180)).all():
            raise ValueError("Invalid coordinates")
    km = distance(*(x[k].to_numpy(float) for k in ["event_latitude","event_longitude",
                                                  "station_latitude","station_longitude"]))
    residual = abs(km-x.distance_km.to_numpy(float))
    if not np.isfinite(residual).all() or residual.max()>.01:
        raise ValueError("Source-station distance mismatch")
    return keep,dict(period=key,release=len(a),eligible=int(keep.sum()),
                native100=int(x.raw_sampling_rate.eq(100).sum()),distance_max_km=residual.max(),
                distance_median_km=np.median(residual),unique_events=x.event_id.nunique(),
                manual_p=int(a.p_phase_evaluation_mode.eq("manual").sum()),
                three_channels=int(a.component.eq("ENZ").sum()),physical=int(a.unit.isin(UNITS).sum()),
                earthquakes=int(a.event_type.eq("earthquake").sum()))


def index(root,key):
    info = json.loads(checked(root,key,"manifest.json").read_bytes())
    a = pd.read_parquet(checked(root,key,"index.parquet"))
    if (len(a)!=info["rows"] or info["year"]!=int(key[-4:])
            or info["region"]!=key[:2].upper() or not a.index.equals(pd.RangeIndex(len(a)))
            or not np.array_equal(a.shard_id.unique(),np.arange(info["shards"]))):
        raise ValueError("Wrong release partition")
    keep,audit = validate(a,key)
    return a,keep.to_numpy(),audit


def view(v):
    if (not pa.types.is_fixed_size_list(v.type) or v.type.list_size!=3
            or not pa.types.is_fixed_size_list(v.type.value_type)
            or v.type.value_type.list_size!=12288
            or v.type.value_type.value_type!=pa.float32() or v.null_count):
        raise ValueError("Expected complete fixed-size channel arrays")
    channels = v.flatten()
    samples = channels.flatten()
    if channels.null_count or samples.null_count:
        raise ValueError("Missing channel or sample")
    return samples.to_numpy(zero_copy_only=True).reshape(len(v),3,12288)


def windows(x,p):
    starts = np.asarray(p)
    if (starts.shape!=(len(x),) or x.shape[1:]!=(3,12288)
            or not np.issubdtype(starts.dtype,np.integer) or np.any((starts<0)|(starts>11788))):
        raise ValueError("Invalid crop offsets")
    return np.take_along_axis(x,starts[:,None,None]+np.arange(500),axis=2)


def shard(file,expected,keep):
    reader = pq.ParquetFile(file)
    if (reader.metadata.num_rows!=len(expected) or len(keep)!=len(expected)
            or not np.array_equal(expected.row_in_shard,np.arange(len(expected)))):
        raise ValueError("Incorrect shard row IDs")
    out = np.empty((len(expected),3,500),dtype="f4")
    start = 0
    for batch in reader.iter_batches(batch_size=128,columns=[*IDENTITY,"waveform"],use_threads=False):
        stop = start+len(batch)
        sl = slice(start,stop)
        table = batch.select(IDENTITY).to_pandas()
        pd.testing.assert_frame_equal(table,expected.iloc[sl][IDENTITY].reset_index(drop=True),
                                      check_exact=True,check_dtype=False)
        x = view(batch.column("waveform"))
        rows = np.flatnonzero(keep[sl])
        if len(rows):
            out[start+rows] = windows(x,table.p_phase_index.to_numpy().clip(0,11788))[rows]
        start = stop
    if start!=len(expected):
        raise ValueError("Truncated shard")
    # Independent row-group reads and per-channel slicing, including the largest event.
    loc = np.flatnonzero(keep)
    if not len(loc):
        return out[loc],0
    points = np.unique(np.r_[loc[[0,len(loc)//2,-1]],
                        loc[np.argmax(expected.event_magnitude.to_numpy()[loc])]])
    sizes = [reader.metadata.row_group(j).num_rows for j in range(reader.num_row_groups)]
    offsets = np.r_[0,np.cumsum(sizes)]
    for i in points:
        j = int(np.searchsorted(offsets,i,side="right")-1)
        block = reader.read_row_group(j,columns=["waveform","p_phase_index"],use_threads=False)
        r = int(i-offsets[j])
        p = block["p_phase_index"][r].as_py()
        direct = np.array([z[p:p+500] for z in block["waveform"][r].as_py()],dtype="f4")
        np.testing.assert_array_equal(direct,out[i])
        del block
    return out[loc],len(points)


def extract(root,key):
    a,keep,report = index(root,key)
    rows,samples = [],[]
    tested = 0
    for code,g in a.groupby("shard_id",sort=True):
        file = checked(root,key,f"{code:04d}.parquet")
        m = keep[g.index]
        v,checks = shard(file,g,m)
        rows.append(g[m])
        samples.append(v)
        tested += checks
        print(key,code,len(v),checks,flush=True)
    frame = pd.concat(rows)
    np.testing.assert_array_equal(frame.index,np.flatnonzero(keep))
    x = np.concatenate(samples)
    finite = np.isfinite(x).all((1,2))
    use = finite&(np.max(abs(x[:,2]),axis=1)>0.)
    raw = x[use]*np.float32(1.e-6)
    report.update(verified_windows=tested,nonfinite=int((~finite).sum()),
                  dead_vertical=int((finite&~use).sum()),kept=int(use.sum()),
                  physical_sha256=sha256(raw.tobytes()).hexdigest())
    return frame[use].assign(year=int(key[-4:])),raw,report


def census(rows):
    e = rows[["event_id","event_time","event_magnitude","event_latitude","event_longitude"]]
    e = e.drop_duplicates().reset_index(drop=True)
    if not e.event_id.is_unique:
        raise ValueError("An event maps to multiple origins")
    return pd.DataFrame(dict(name=e.event_id,t=secs(e.event_time),mag=e.event_magnitude.astype(float),
                             lat=e.event_latitude.astype(float),lon=e.event_longitude.astype(float)))


def prepare(root,dest,study):
    sys.path.insert(0,str(study.resolve()))
    from prep_data import sequence_clusters
    folder = root/"next"
    training = origins("ceed",root/"verified"/".cache")
    book = vocabulary(root/"ceed")
    train_wave = np.load(root/"ceed/prefix.npy",mmap_mode="r")
    ref,_ = hash_prefixes(train_wave,np.arange(len(train_wave)),np.full(len(train_wave),100))
    frames,signals,checks = {},{},[]
    for code in ("nc","sc"):
        chunks = [extract(folder,k) for k in KEYS if k.startswith(code)]
        frames[code] = pd.concat([x[0] for x in chunks],ignore_index=True)
        signals[code] = np.concatenate([x[1] for x in chunks])
        checks.extend(x[2] for x in chunks)
        del chunks
    groups = {code:census(df) for code,df in frames.items()}
    summary = []
    for code,df in frames.items():
        if df.duplicated(TRACE).any():
            raise ValueError("Duplicate trace in region")
        e = groups[code]
        both = pd.concat([training,e],ignore_index=True)
        pooled = sequence_clusters(both,.25)
        boundary = np.isin(pooled[len(training):],pooled[:len(training)])
        local = sequence_clusters(e,.25)
        shared = np.zeros(len(e),bool)
        for other in (training,groups["sc" if code=="nc" else "nc"]):
            i,_ = possible(e,other,5.,50.)
            shared[i] = True
        path = folder/code
        path.mkdir(exist_ok=True)
        raw = signals[code]
        n = len(raw)
        event = pd.Index(e.name).get_indexer(df.event_id)
        if (event<0).any():
            raise ValueError("Unknown earthquake")
        site = (df.network+"."+df.station).map(book).fillna(-1).to_numpy(int)
        sta = static(df.assign(trace_unit=df.unit.map(UNITS),station_instrument=df.instrument))
        if not np.isfinite(sta).all():
            raise ValueError("Invalid station features")
        y = df.event_magnitude.to_numpy("f4")
        np.testing.assert_array_equal(e.mag.to_numpy("f4")[event],y)
        h,zero = hash_prefixes(raw,np.arange(n),np.full(n,100))
        identical = np.column_stack([np.isin(h[:,j],ref[:,j]) for j in range(3)])
        repeated = np.zeros_like(identical)
        for j in range(3):
            _,ids,count = np.unique(h[:,j],return_inverse=True,return_counts=True)
            repeated[:,j] = count[ids]>1
        meta = dict(static=sta,station=site,family=df.instrument.to_numpy(str),
                    year=df.year.to_numpy(int),event=event,cluster=local[event],mag=y,
                    weight=np.ones(n),shared=shared[event],boundary=boundary[event],
                    identical=identical,repeated=repeated,lag=secs(df.p_phase_time)-e.t.to_numpy()[event],
                    zero=zero,rate=df.raw_sampling_rate.to_numpy(float),source=df.event_id.to_numpy(str))
        np.save(path/"wave.npy",raw)
        np.savez(path/"meta.npz",**meta)
        sig = signature(path)
        for yr in (0,2024,2025):
            for t in (0,4,5):
                sel = np.ones(n,bool) if yr==0 else meta["year"]==yr
                if t:
                    sel &= y>=t
                summary.append(dict(region=code,year=yr,threshold=t,n=sel.sum(),sha256=sig,
                    events=len(np.unique(event[sel])),sequences=len(np.unique(local[event[sel]])),
                    seen=(site[sel]>=0).sum(),unique_stations=(df.network+"."+df.station)[sel].nunique(),
                    too_early=(meta["lag"][sel]<=0).sum(),shared=meta["shared"][sel].sum(),
                    boundary=meta["boundary"][sel].sum(),same_training=identical[sel].any(1).sum(),
                    same_period=repeated[sel].any(1).sum(),zero=zero[sel].any(1).sum()))
        print(code,n,sig,flush=True)
    pd.DataFrame(checks).to_csv(dest/"forward_checks.csv",index=False)
    pd.DataFrame(summary).to_csv(dest/"forward_inputs.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--index-only",action="store_true")
    a = p.parse_args()
    if a.index_only:
        for key in KEYS:
            print(index(a.root/"next",key)[-1])
    else:
        prepare(a.root,a.dest,a.study)
