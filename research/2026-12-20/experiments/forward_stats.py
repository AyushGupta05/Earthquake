"""Evaluation only for the two chronological CEED comparisons and the earlier transfers."""
import numpy as np
import pandas as pd

from experiments.replay import DURATIONS
from experiments.transport_stats import BASES, paired, scope


def masks(meta):
    choices = scope(meta)
    if "boundary" in meta:
        choices["clean"] = choices["clean"]&~(meta["boundary"]|meta["repeated"].any(1))
        choices["native100"] = meta["rate"]==100.
    return choices


def valid(meta,values):
    y,weight,seq,event = (np.asarray(meta[k]) for k in ("mag","weight","cluster","event"))
    shape = len(y),len(DURATIONS)
    if (not len(y) or y.shape!=(len(y),) or not np.isfinite(y).all()
            or not np.isfinite(weight).all() or not np.all(weight>0.)
            or any(g.shape!=y.shape for g in (weight,seq,event))
            or not all(key in values for key in (*BASES,"P58"))
            or not all(v.shape==shape and np.isfinite(v).all() for v in values.values())):
        raise ValueError("Invalid transfer values, outcomes, groups or weights")
    return y.astype(float),weight,seq,event


def summary(region,k,meta,values):
    y,w,seq,event = valid(meta,values)
    controls = (*BASES,"free15") if "free15" in values else BASES
    keys = list(values)
    result = []
    for j,d in enumerate(DURATIONS):
        action = np.column_stack([a[:,j] for a in values.values()])
        err = abs(action-y[:,None])
        for name,sel in masks(meta).items():
            for kind,t in (("all",0),("M4",4),("M5",5)):
                keep = sel&(y>=t) if t else sel
                weights,events = w[keep],event[keep]
                if keep.any():
                    _,ix = np.unique(events,return_inverse=True)
                    ew = weights/np.bincount(ix,weights=weights)[ix]
                    loss = np.average(err[keep],axis=0,weights=weights)
                    eloss = np.average(err[keep],axis=0,weights=ew)
                    rmse = np.sqrt(np.average(err[keep]**2,axis=0,weights=weights))
                    bias = np.average(action[keep]-y[keep,None],axis=0,weights=weights)
                else:
                    loss = eloss = rmse = bias = np.full(len(values),np.nan)
                for ref in controls:
                    i = keys.index(ref)
                    block = paired(err[keep]-err[keep,i,None],weights,seq[keep])
                    if keep.any():
                        np.testing.assert_allclose(block.d,loss-loss[i],rtol=0.,atol=1.e-10)
                    frame = pd.DataFrame(dict(region=region,fold=k,seconds=d,population=name,
                        target=kind,method=keys,reference=ref,mae=loss,ref_mae=loss[i],
                        event_mae=eloss,ref_event_mae=eloss[i],event_d=eloss-eloss[i],
                        events=len(np.unique(events)),rmse=rmse,bias=bias))
                    result.append(pd.concat([frame,block],axis=1))
    return pd.concat(result,ignore_index=True)


def table(summary_frame,threshold=5):
    if threshold not in (4,5):
        raise ValueError("Expected 4 or 5")
    idx = ["region","fold","seconds","population","method","reference"]
    def block(label):
        x = summary_frame.loc[summary_frame.target==label].drop(columns="target")
        return x.set_index(idx,verify_integrity=True)
    a,b = block("all"),block(f"M{threshold}")
    df = a.add_prefix("all_").join(b.add_prefix("high_"),how="outer").reset_index()
    df["threshold"] = threshold
    for field,col,minimum in (("d","point_pass",1),("event_d","event_pass",1),
                              ("leave_max","leave_pass",2)):
        first,last = df["all_"+field],df["high_"+field]
        ok = (df.high_clusters>=minimum)&first.notna()&last.notna()
        df[col] = ((first<=0.)&(last<0.)).astype("boolean").where(ok,pd.NA)
    return df


def impacts(region,k,meta,values):
    y,weight,_,event = valid(meta,values)
    rows,alerts = [],[]
    for d,j in zip(DURATIONS,range(len(DURATIONS))):
        r = values["mix"][:,j]
        for t in (4,5):
            high = y>=t
            for key,a in values.items():
                q = a[:,j]
                z = abs(q-y)-abs(r-y)
                new = (q>=t)&(r<t)
                lost = (q<t)&(r>=t)
                row = dict(region=region,fold=k,seconds=d,threshold=t,method=key)
                flags = dict(new_false=new&~high,lost_false=lost&~high,
                        gained_true=new&high,lost_true=lost&high,
                        harmed=high&(z>1.e-8),helped=high&(z< -1.e-8),
                        ref_true=high&(r>=t),ref_false=~high&(r>=t))
                for flag,mask in flags.items():
                    row[flag] = int(mask.sum())
                    row[flag+"_weight"] = weight[mask].sum()
                alerts.append(row)
        for idx in np.unique(event[y>=5.]):
            ids = event==idx
            if not (y[ids]==y[ids][0]).all():
                raise ValueError("Nonunique event label")
            earthquake = meta["source"][ids][0] if "source" in meta else str(idx)
            for key,a in values.items():
                sample = a[ids,j]
                loss = abs(sample-y[ids])
                rows.append(dict(region=region,fold=k,seconds=d,event=earthquake,
                    year=meta["year"][ids][0],sequence=meta["cluster"][ids][0],
                    method=key,label=y[ids][0],n=ids.sum(),mae=np.average(loss,weights=weight[ids]),
                    ref_mae=np.average(abs(r[ids]-y[ids]),weights=weight[ids]),
                    min_prediction=sample.min(),max_prediction=sample.max(),
                    median_prediction=np.median(sample)))
    return pd.DataFrame(rows),pd.DataFrame(alerts)
