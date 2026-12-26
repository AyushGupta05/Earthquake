"""P33. Single-sensor summaries and a separate paired measurement check."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

from experiments.cost_audit import save
from experiments.event_matches import CUT
from experiments.metrics import metadata
from experiments.prefix_check import provider
from experiments.replay import DURATIONS
from experiments.weak_motion import NAMES,TRANSFORMS,METRICS,describe,paired


def align_italy(study,folder,b):
    cols = ["station_network_code","station_code","station_channels","trace_start_time",
            "trace_P_arrival_sample","source_id","source_magnitude"]
    parts = [pd.read_csv(study.parent/(key+"_metadata.csv"),dtype=str,usecols=cols,
                        keep_default_na=False) for key in ("train_full","val","test")]
    data = pd.concat(parts,ignore_index=True)
    del parts
    idx = np.load(folder/"raw_rows.npy")
    pick = data.trace_P_arrival_sample.to_numpy(float).astype(int)
    with np.load(folder/"lookup.npz") as table:
        np.testing.assert_array_equal(pick,table["pick"])
    data = data.iloc[idx]
    _,sid = np.unique(data.station_network_code+"."+data.station_code,return_inverse=True)
    types = data.station_channels.to_numpy(str)
    names,fam = np.unique(types,return_inverse=True)
    if names.tolist()!=["EH","EN","HH","HL","HN"]:
        raise ValueError("Recheck the units of the Italian channels")
    np.testing.assert_array_equal(fam,b["family"])
    np.testing.assert_array_equal(sid,b["station"])
    np.testing.assert_array_equal(data.source_magnitude.to_numpy("f4"),b["mag"])
    events = pd.read_csv(folder/"events.csv",dtype={"source_id":str})
    np.testing.assert_array_equal(events.source_id.to_numpy()[b["event"]],
                                  data.source_id.to_numpy())
    stamps = pd.to_datetime(data.trace_start_time,format="ISO8601",utc=True)
    if stamps.isna().any():
        raise ValueError("Missing sensor start")
    ticks = stamps.astype("int64").to_numpy()+pick[idx]*10_000_000
    return types,np.isin(types,["EN","HL","HN"]),ticks


def units(cat,study,folder,b):
    if cat=="instance":
        return align_italy(study,folder,b)
    if cat=="cwa":
        if b["static_names"][1:4].tolist()!=["family_HH","family_EH","family_HL"]:
            raise ValueError("Unrecognized CWA sensor columns")
        flags = b["static"][:,1:4]
        if not (flags.sum(1)==1.).all():
            raise ValueError("Unidentified sensors")
        types = np.array(["HH","EH","HL"])[flags.argmax(1)]
        np.testing.assert_array_equal(types,np.array(["EH","HH","HL"])[b["family"]])
        frac = b["p_sample_source"].astype(float)
        times = b["p_after_network_s"]+(np.rint(frac)-frac)*.01
        if not np.isfinite(times).all():
            raise ValueError("Missing origin-relative sample start times")
        # Remove float32 conversion noise before the 50 ms comparison.
        return types,types=="HL",np.rint(times*1.e4).astype("i8")*100_000
    if cat=="ceed":
        return b["family"].astype(str),b["static"][:,0]==1.,b["time"].astype("i8")
    if cat=="stead":
        cols = b["static_names"]
        tags = [(j,k[7:]) for j,k in enumerate(cols) if k.startswith("family_")]
        flags = b["static"][:,[j for j,_ in tags]]
        if not (flags.sum(1)==1.).all():
            raise ValueError("Unrecognized STEAD class")
        fam = np.array([k for _,k in tags])[flags.argmax(1)]
    elif cat=="chile":
        fam = np.repeat("HH",len(b["mag"]))
    elif cat=="geofon":
        fam = b["family"].astype(str)
    else:
        raise ValueError("Unrecognized catalogue")
    if not set(fam)<=set(("EH","BH","HH","SH")):
        raise ValueError("Check nominal velocity units")
    return fam,np.zeros(len(fam),bool),np.zeros(len(fam),dtype=np.int64)


def match(ev,sensor,fold,fam,acc,ticks):
    """All opposite-unit pairs. Controls always have a different event in the same fold."""
    key = pd.DataFrame(dict(event=ev,station=sensor,fold=fold,ix=np.arange(len(ev)),family=fam))
    if not acc.any():
        return pd.DataFrame(),0
    pairs = key[acc].merge(key[~acc],on=["event","station","fold"],suffixes=("_a","_v"))
    left,right = pairs.ix_a.to_numpy(),pairs.ix_v.to_numpy()
    delta = ticks[left]-ticks[right]
    valid = np.abs(delta)<=50_000_000
    data = pairs.loc[valid].copy()
    data["offset"] = np.rint(delta[valid]*1.e-7).astype(int)
    ids = ["station","fold","family_a","family_v"]
    data = data.sort_values(ids+["event","ix_a","ix_v"],kind="stable").reset_index(drop=True)
    groups = data.groupby(ids,sort=False)
    control = np.full(len(data),-1,dtype=int)
    for loc in groups.indices.values():
        u = data.event.to_numpy()[loc]
        if u[0]==u[-1]:
            continue
        j = np.searchsorted(u,u,side="right")%len(u)
        control[loc] = data.ix_v.to_numpy()[loc[j]]
    used = control>=0
    q = control[used]
    i = data.ix_v.to_numpy()[used]
    if ((ev[q]==ev[i]).any() or (sensor[q]!=sensor[i]).any() or (fold[q]!=fold[i]).any()
            or (fam[q]!=fam[i]).any() or acc[q].any()):
        raise ArithmeticError("Invalid different-event comparison")
    data["other"] = control
    return data,len(pairs)


def sources(study,folder,cat,n,trigger=False):
    if cat=="ceed":
        data = np.load(folder/"prefix.npy",mmap_mode="r")
        if data.shape!=(n,3,500):
            raise ValueError("Truncated California file")
        def raw(ids,d):
            return data[:,:,:100*d][ids]
    else:
        raw = provider(folder,cat,study,trigger)
    with np.load(folder/"meta.npz") as b:
        f = b["phys_factor"] if "phys_factor" in b else np.ones((n,3))
    def load(ids,d):
        signal = raw(ids,d)
        if signal.shape[1:]!=(3,100*d):
            raise ValueError("Unexpected length or component count")
        return signal.astype(float)*f[ids,:,None]
    return load


def single(folder,load,acc,secs,batch,key,start):
    features = np.empty((len(acc),len(secs),len(NAMES)),dtype=np.float32)
    for j,d in enumerate(secs):
        for i in range(0,len(acc),batch):
            ids = slice(i,i+batch)
            features[ids,j] = describe(load(ids,d),acc[ids])
        print(folder,key,d,round(time.monotonic()-start,1),flush=True)
    save(folder,key,x=features,names=np.array(NAMES),seconds=secs,acc=acc)


def comparisons(pairs,load,d,batch):
    out = np.full((len(pairs),2,len(TRANSFORMS),len(METRICS)),np.nan,dtype="f4")
    for offset,idx in pairs.groupby("offset").indices.items():
        for start in range(0,len(idx),batch):
            ids = idx[start:start+batch]
            a = load(pairs.ix_a.to_numpy()[ids],d)
            for k,v in enumerate((pairs.ix_v,pairs.other)):
                j = v.to_numpy()[ids]
                valid = j>=0
                if valid.any():
                    out[ids[valid],k] = paired(a[valid],load(j[valid],d),int(offset))
    return out


def stats(tag,d,pairs,measurements,y):
    for (af,vf),idx in pairs.groupby(["family_a","family_v"]).indices.items():
        high = y[pairs.ix_a.to_numpy()[idx]]>=CUT[tag]
        has = pairs.other.to_numpy()[idx]>=0
        for source,select,k in (("all",np.ones(len(idx),bool),0),
                                ("matched",has,0),("different",has,1)):
            for group,take in (("all",select),("high",select&high)):
                rows = idx[take]
                if not len(rows):
                    continue
                event = pairs.event.to_numpy()[rows]
                for j,name in enumerate(TRANSFORMS):
                    data = measurements[rows,k,j].astype(float)
                    good = np.isfinite(data).all(1)
                    v = data[good]
                    row = dict(catalogue=tag,seconds=d,accelerometer=af,velocity=vf,
                          pairing=source,group=group,transform=name,
                          pairs=len(rows),events=len(np.unique(event)),valid=len(v))
                    for l,key in enumerate(METRICS):
                        row["median_"+key] = np.median(v[:,l]) if len(v) else np.nan
                        row["mean_"+key] = np.mean(v[:,l]) if len(v) else np.nan
                    yield row


def run(study,root,cat,dest,batch):
    folder = root/cat
    start = time.monotonic()
    y,fold,ev,_ = metadata(folder,cat,full=cat!="ceed")
    with np.load(folder/"meta.npz") as b:
        family,acc,ticks = units(cat,study,folder,b)
        s = b["station"].astype(int)
    if len(acc)!=len(y) or ticks.shape!=y.shape or family.shape!=y.shape or (ticks==-2**63).any():
        raise ValueError("Missing sensor metadata")
    pairs,total = match(ev,s,fold,family,acc,ticks)
    units_table = pd.DataFrame(dict(catalogue=cat,family=family,acceleration=acc,
                                    station=s,high=y>=CUT[cat]))
    records = units_table.groupby(["catalogue","family","acceleration"],as_index=False).agg(
           rows=("station","size"),sensors=("station","nunique"),high=("high","sum"))
    records["all_cross_pairs"] = total
    records["within_50ms"] = len(pairs)
    records.to_csv(dest/f"sensors_{cat}.csv",index=False)
    print(cat,len(y),int(acc.sum()),"aligned pairs",len(pairs),"of",total,flush=True)
    load = sources(study,folder,cat,len(y))
    single(folder,load,acc,DURATIONS,batch,"motion",start)
    if cat=="chile":
        trigger = sources(study,folder,cat,len(y),True)
        single(folder,trigger,acc,[1],batch,"motion_trigger",start)
    if not len(pairs):
        return
    reports = []
    values = []
    for d in DURATIONS:
        m = comparisons(pairs,load,d,batch)
        values.append(m)
        reports.extend(stats(cat,d,pairs,m,y))
        print(cat,"matched sensors",d,round(time.monotonic()-start,1),flush=True)
    save(folder,"cosensor",ix_a=pairs.ix_a.to_numpy(),ix_v=pairs.ix_v.to_numpy(),
         other=pairs.other.to_numpy(),offset=pairs.offset.to_numpy(),names=np.array(TRANSFORMS),
         fields=np.array(METRICS),data=np.stack(values,axis=1))
    pd.DataFrame(reports).to_csv(dest/f"cosensor_{cat}.csv",index=False)


if __name__=="__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("study",type=Path)
    a.add_argument("tags",nargs="+",choices=tuple(CUT))
    a.add_argument("--root",type=Path,default=Path(".cache"))
    a.add_argument("--dest",type=Path,default=Path("results"))
    a.add_argument("--batch",type=int,default=1024)
    args = a.parse_args()
    if args.batch<1:
        raise ValueError("Use a positive batch size")
    for c in args.tags:
        run(args.study,args.root,c,args.dest,args.batch)
