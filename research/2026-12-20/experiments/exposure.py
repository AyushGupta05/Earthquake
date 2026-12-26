"""Stratify by station and check decisions away from possible shared observations."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.event_matches import CUT,exclusion
from experiments.metrics import metadata
from experiments.overlap import select_frame
from experiments.replay import DURATIONS
from experiments.scorecard import predictions


MAIN = ("P1","P2","P3","P5_margin_both","P11","P11_probability","P11_median",
        "P11_triple","P11_zero","P12","P12_clip","P13","P13_split","ordinary")
LATE = ("P7","P8","P9","P10","P11_joint")


def outputs(tag,root,full):
    folder=root/tag
    pts=predictions(tag,root,not full)
    with np.load(folder/"online.npz") as z:
        pts["P12"],pts["P12_clip"]=z["P12"],z["clip"]
    with np.load(folder/"order_budget.npz") as z:
        pts["P13"]=z["P13"]
        if "split_P13" in z:
            pts["P13_split"]=z["split_P13"]
        np.testing.assert_array_equal(pts["P11"],z["P11"])
    return pts


def dense_pair(i,j):
    a,b=np.asarray(i).astype(np.int64),np.asarray(j).astype(np.int64)
    if a.shape!=b.shape or a.ndim!=1 or not len(a) or a.min()<0 or b.min()<0:
        raise ValueError("Need equal nonempty arrays of nonnegative station and event indices")
    base=int(b.max())+1
    if int(a.max())*base+base-1>np.iinfo(np.int64).max:
        raise ValueError("Pair key exceeds 64 bits")
    return pd.factorize(a*base+b)[0]


def hierarchical_weights(event,station,seq):
    """Equalize nested units. An event must belong to exactly one sequence."""
    if np.min(seq)<0 or len(seq)!=len(event):
        raise ValueError("Need one nonnegative sequence per record")
    pair=dense_pair(event,station)
    pr,first,cnt=np.unique(pair,return_index=True,return_counts=True)
    if not np.array_equal(pr,np.arange(len(pr))):
        raise ValueError("Non-contiguous pair index")
    members=np.bincount(event[first])
    events,first_ev=np.unique(event,return_index=True)
    mapping=np.empty(int(events.max())+1,dtype=int)
    mapping[events]=seq[first_ev]
    if not np.array_equal(mapping[event],seq):
        raise ValueError("Event split across sequences")
    ne=np.bincount(seq[first_ev])
    nstation=np.bincount(station)
    by_pair=1./cnt[pair]
    by_event=by_pair/members[event]
    result={"records":np.ones(len(event))/len(event),
            "stations":1./(nstation[station]*np.count_nonzero(nstation)),
            "event_station":by_pair/len(pr),
            "event":1./(np.bincount(event)[event]*len(events)),
            "event_then_station":by_event/len(events),
            "sequence_then_event_then_station":by_event/ne[seq]/np.count_nonzero(ne)}
    for w in result.values():
        if not np.isclose(w.sum(),1.,rtol=0.,atol=1.e-10):
            raise ValueError("Weights do not sum to one")
    return result,dict(records=len(event),event_station=len(pr),events=len(events),
                       stations=np.count_nonzero(nstation),sequences=np.count_nonzero(ne))


def weighted(tag,pts,names,y,ev,station,seq,masks):
    rows=[]
    for endpoint,valid in (("all",np.ones(len(y),bool)),("high",y>=CUTOFF[tag])):
        for reason,excl in masks.items():
            idx=np.flatnonzero(valid&~excl)
            if not len(idx):
                rows.append(dict(catalogue=tag,endpoint=endpoint,exclude=reason,records=0))
                continue
            weights,n=hierarchical_weights(ev[idx],station[idx],seq[idx])
            w=np.stack(list(weights.values()))
            for j,sec in enumerate(DURATIONS):
                ref=abs(pts["mix"][idx,j]-y[idx])
                baseline=w@ref
                for method in names:
                    diff=abs(pts[method][idx,j]-y[idx])-ref
                    change=w@diff
                    for k,b,d in zip(weights,baseline,change):
                        rows.append(dict(catalogue=tag,endpoint=endpoint,exclude=reason,**n,
                                         method=method,seconds=sec,weight=k,baseline=b,delta=d))
    return pd.DataFrame(rows)


def matched_groups(frame,event,station):
    cols=["station_location_code","station_latitude_deg","station_longitude_deg",
          "station_elevation_m","t_p"]
    if len(frame)!=len(event) or len(station)!=len(event):
        raise ValueError("Metadata alignment failure")
    if not frame.trace_channel.isin(["EH","HH","HL"]).all():
        raise ValueError("Unknown sensor type")
    complete=frame[cols].notna().all(axis=1).to_numpy()
    eligible=frame[cols].iloc[np.flatnonzero(complete)].copy()
    eligible["event"]=event[complete]
    eligible["station"]=station[complete]
    group=eligible.groupby([*cols,"event","station"],sort=False,observed=True).ngroup().to_numpy()
    acc=frame.trace_channel.to_numpy()[complete]=="HL"
    size=group.max()+1 if len(group) else 0
    take=np.ones(size,bool)
    for mask in (acc,~acc):
        take &= np.bincount(group[mask],minlength=size)>0
    ids=np.flatnonzero(complete)[take[group]]
    gid=np.cumsum(take)[group[take[group]]]-1
    return ids,gid,acc[take[group]]


def sensor_side(values,group,acc):
    """Values already restricted to groups containing both sides."""
    p=[]
    for side in (acc,~acc):
        n=np.bincount(group[side],minlength=group.max()+1)
        if not np.all(n>0):
            raise ValueError("Unmatched sensor")
        p.append(np.bincount(group[side],weights=values[side])/n)
    return np.stack(p)


def sensors(root,pts,names,y,ev,sta,seq):
    frame=select_frame("cwa",root/"cwa")
    if not np.array_equal(frame.source_magnitude.to_numpy("f4"),y):
        raise ValueError("Label mismatch")
    ids,gid,acc=matched_groups(frame,ev,sta)
    if not len(ids):
        raise ValueError("No matched sensors available")
    channels=frame.trace_channel.to_numpy()
    del frame
    rows=[]
    for endpoint,ok in (("all",np.ones(len(y),bool)),("high",y>=CUTOFF["cwa"])):
        use=ok[ids]
        take=ids[use]
        groups=pd.factorize(gid[use])[0]
        typ=acc[use]
        summary=dict(endpoint=endpoint,groups=groups.max()+1,events=len(np.unique(ev[take])),
                     sequences=len(np.unique(seq[take])),stations=len(np.unique(sta[take])),
                     accel_records=typ.sum(),velocity_records=(~typ).sum())
        for j,sec in enumerate(DURATIONS):
            err=abs(pts["mix"][:,j]-y)
            baseline=sensor_side(err[take],groups,typ)
            family={c:np.flatnonzero(ok&(channels==c)) for c in ("HL","HH","EH")}
            for name in names:
                diff=abs(pts[name][:,j]-y)-err
                a,v=sensor_side(diff[take],groups,typ)
                rows.append(dict(**summary,method=name,seconds=sec,
                    accel_baseline=baseline[0].mean(),velocity_baseline=baseline[1].mean(),
                    d_accel=a.mean(),d_velocity=v.mean(),d_sensor_best=np.minimum(a,v).mean(),
                    d_sensor_worst=np.maximum(a,v).mean(),d_mean=(a.mean()+v.mean())/2,
                    **{"d_all_"+k:diff[g].mean() for k,g in family.items()},
                    **{"n_all_"+k:len(g) for k,g in family.items()}))
    return pd.DataFrame(rows)


def analyse(tag,root,dest,full):
    src=tag.split("_")[0]
    y,fold,ev,seq=metadata(root/src,src,full=src!="ceed")
    with np.load(root/src/"meta.npz") as z:
        station=z["station"].astype(int)
    with np.load(root/src/"overlap.npz") as z:
        zero=z["zero"].any(1)
        np.testing.assert_array_equal(fold,z["fold"])
    drop=exclusion(tag,root,list(CUT))
    combined=drop["broad_other"]|drop["broad_fold"]|drop["waveform_cross"]|zero
    if src=="ceed":
        combined|=drop["nonpositive_travel"]
    seq_drop=np.bincount(seq[combined],minlength=seq.max()+1)[seq]>0
    masks={"none":np.zeros(len(y),bool),"waveform":drop["waveform_cross"]|zero,
           "origin":drop["broad_other"]|drop["broad_fold"],"combined":combined,"sequence":seq_drop}
    pts=outputs(tag,root,full)
    names=[k for k in (*MAIN,*(LATE if full else ())) if k in pts]
    if set(MAIN)-set(names)-{"P13_split"}:
        raise ValueError("Missing predictions")
    retained={"mix":pts["mix"],**{k:pts[k] for k in names}}
    del pts
    scores=weighted(tag,retained,names,y,ev,station,seq,masks)
    print(tag,scores.groupby(["endpoint","exclude"]).records.first().unstack().to_string())
    scores.to_csv(dest/f"exposure_{tag}.csv",index=False,float_format="%.12g")
    if src=="cwa":
        matched=sensors(root,retained,names,y,ev,station,seq)
        matched.to_csv(dest/"sensors_cwa.csv",index=False,float_format="%.12g")
        print(matched[matched.method=="P11"].to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--full",action="store_true")
    args=p.parse_args()
    for tag in args.tags:
        analyse(tag,args.root,args.dest,args.full)
