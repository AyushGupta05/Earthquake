"""P138, P141 and P142. Compare frozen forecasts, keeping support explicit."""
from __future__ import annotations

import argparse
from pathlib import Path
import math

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.boundary_audit import changes
from experiments.knet_score import context, networks
from experiments.ledger import record
from experiments.metrics import event_avg
from experiments.mla_complete import EXTRA, MODEL
from experiments.mla_fit import ROOT, PUBLIC, SPLIT, TAG, T
from experiments.mla_forecast import predict, register
from experiments.paired_profiles import comparisons
from experiments.replay import DURATIONS
from experiments.replay_identity import file_id

PRIMARY = ("P137","P137_site","P58","P66","P58_anchor","P58_tilt","P58_half","P133",
           "P133_pool","P133_zero","P122","P122_half","P122_whole","P127_6","P127_15")
REFS = ("mix","pool","eqdgr","free15","ordinary","P58","P66","P58_tilt","P58_half",
        "floor_sign","floor_half","site_half","site_sign","floor_mean","floor_level",
        "floor_separate","floor_sequence","floor_linear","reflected","three_quarters")
DETAIL = tuple(dict.fromkeys((*PRIMARY,*REFS[:9])))
CUTS = (6,5,7)


def views(meta,uncapped):
    """Indices refer to the stored inference array. Never re-fit on a test view."""
    if uncapped:
        if not (meta["period"]==2).all():
            raise ValueError("Unexpected role in uncapped test")
        masks = [("uncapped",np.ones(len(meta["period"]),bool),"cluster")]
    else:
        if not np.isin(meta["period"],[2,3]).all():
            raise ValueError("Test roles required")
        masks = [("primary",meta["period"]==2,"cluster"),
                 ("added",meta["period"]==3,"expanded"),
                 ("enlarged",meta["enlarged"],"expanded")]
    for name,mask,seq in masks:
        a = {k:v[mask] for k,v in meta.items()}
        a["cluster"] = a[seq]
        if (a["cluster"]<0).any() or not mask.any():
            raise ValueError("Missing sample or sequence")
        yield name,a,mask


def groups(values,ids):
    iv,count = np.unique(ids,return_inverse=True,return_counts=True)[1:]
    return np.bincount(iv,weights=values)/count


def describe(a,old,meta,t):
    y,ev,s,station = (meta[k] for k in ("mag","event","cluster","station"))
    hi = y>=t
    diff = a-old
    def mean(v,mask):
        return float(v[mask].mean()) if mask.any() else np.nan
    result = dict(n=len(y),events=len(np.unique(ev)),sequences=len(np.unique(s)),
                  high_n=int(hi.sum()),high_events=len(np.unique(ev[hi])),
                  high_sequences=len(np.unique(s[hi])),MAE=float(a.mean()),
                  high_MAE=mean(a,hi),d_all=float(diff.mean()),d_high=mean(diff,hi),
                  event_MAE=event_avg(a,ev),event_d_all=event_avg(diff,ev),
                  d_low=mean(diff,~hi),d_near=mean(diff,(y>=t-1)&~hi),
                  high_harmed=int((diff[hi]>0.).sum()),high_helped=int((diff[hi]<0.).sum()),
                  high_stations=len(np.unique(station[hi])))
    if hi.any():
        by_site = groups(diff[hi],station[hi])
        result.update(event_high_MAE=event_avg(a[hi],ev[hi]),event_d_high=event_avg(diff[hi],ev[hi]),
                      worsened_sites=int((by_site>0.).sum()),improved_sites=int((by_site<0.).sum()),
                      max_site_delta=float(by_site.max()),min_site_delta=float(by_site.min()),
                      point_pass=result["d_all"]<=0. and result["d_high"]<0.)
    else:
        result.update(event_high_MAE=np.nan,event_d_high=np.nan,worsened_sites=np.nan,
                      improved_sites=np.nan,max_site_delta=np.nan,min_site_delta=np.nan,point_pass=None)
    return result


def subgroups(meta):
    yield "within_km","300",meta["epi_km"]<=300.
    for key in ("typ","family","phase"):
        for val in np.unique(meta[key]):
            yield key,str(val),meta[key]==val


def points(name,meta,out):
    rows,detail,controls,alerts,events = [],[],[],[],[]
    y = meta["mag"]
    high = y>=T
    r = out["mix"]
    for j,d in enumerate(DURATIONS):
        err = {k:abs(a[:,j].astype(float)-y) for k,a in out.items()}
        for key,pred in out.items():
            base = dict(sample=name,method=key,seconds=d,models=networks(key))
            for t in CUTS:
                stat = describe(err[key],err["mix"],meta,t)
                rows.append(dict(**base,threshold=t,**stat))
            if key.startswith(("P122","P127")) and (
                    np.any(err[key][high]>err["mix"][high]) or any(
                    np.any((pred[:,j]>=k)!=(r[:,j]>=k)) for k in (3.95,4.,T-.05,T))):
                raise ArithmeticError("Individual or crossing protection failed")
            if key not in DETAIL:
                continue
            for cut in (4,T):
                alerts.append(dict(**base,**changes(pred[:,j],r[:,j],y,cut,cut)))
            for source,level,take in subgroups(meta):
                if take.any():
                    part = {k:v[take] for k,v in meta.items()}
                    detail.append(dict(**base,split=source,level=level,
                              **describe(err[key][take],err["mix"][take],part,T)))
            for code in np.unique(meta["event"][high]):
                take = meta["event"]==code
                if not high[take].all():
                    raise ValueError("Inconsistent high event")
                events.append(dict(**base,event=int(code),n=int(take.sum()),magnitude=y[take][0],
                                   MAE=float(err[key][take].mean()),bias=float((pred[take,j]-y[take]).mean()),
                                   reference=float(err["mix"][take].mean()),
                                   harmed=int((err[key][take]>err["mix"][take]).sum())))
            if key not in PRIMARY:
                continue
            for ref in REFS:
                diff = err[key]-err[ref]
                a = float(diff.mean())
                b = float(diff[high].mean()) if high.any() else np.nan
                controls.append(dict(**base,reference=ref,d_MAE=a,d_high=b,
                                     changes=int((abs(pred[:,j]-out[ref][:,j])>1.e-7).sum()),
                                     point_pass=(a<=0. and b<0.) if high.any() else None))
    return dict(points=rows,subgroups=detail,controls=controls,alerts=alerts,events=events)


def inference(name,meta,out):
    high = meta["mag"]>=T
    if np.unique(meta["cluster"][high]).size<2:
        return {}
    ctx = context(meta,np.zeros(len(high),int),T)
    ledger = []
    with register():
        for j,d in enumerate(DURATIONS):
            for key in DETAIL:
                line = record(TAG,key,d,out[key][:,j],out["mix"][:,j],ctx)
                line.update(sample=name,historical=False,models=networks(key))
                ledger.append(line)
        subset = {key:out[key] for key in dict.fromkeys((*PRIMARY,*REFS))}
        paired = [dict(**line,sample=name) for line in
                  comparisons(TAG,ctx,subset,PRIMARY,REFS)]
    return dict(ledger=ledger,paired=paired)


def publish(dest,results):
    dest.mkdir(exist_ok=True,parents=True)
    for key,entries in results.items():
        pd.DataFrame(entries).to_csv(dest/(key+".csv"),index=False,float_format="%.17g")


def verify(root,dest,uncapped):
    """Re-read predictions and exact sample indices independently of the score routines."""
    with np.load(root/"data"/"meta.npz") as h:
        periods, mag, grown = h["period"],h["mag"],h["enlarged"]
    with np.load(root/SPLIT/"forecasts.npz") as z:
        row = z["rows"]
        np.testing.assert_array_equal(row,np.flatnonzero(np.isin(periods,(2,3))))
        saved = {k:z[k] for k in z.files if k!="rows"}
    samples = dict(uncapped=np.where(periods==2)[0]) if uncapped else dict(
            primary=np.where(periods==2)[0],added=np.where(periods==3)[0],enlarged=np.where(grown)[0])
    checks = []
    for name,src in samples.items():
        ix = np.searchsorted(row,src)
        np.testing.assert_array_equal(row[ix],src)
        df = pd.read_csv(dest/name/"points.csv",float_precision="round_trip")
        if (not df["sample"].eq(name).all() or len(df)!=9*len(saved) or
                df.duplicated(["method","seconds","threshold"]).any() or set(df.method)!=set(saved)):
            raise ValueError("Incomplete report")
        gap = []
        for key,a in saved.items():
            for j,d in enumerate((1,3,5)):
                v = np.abs(np.subtract(a[ix,j],mag[src],dtype=np.float64))
                for cut in (5,6,7):
                    line = df[(df.method==key)&(df.seconds==d)&(df.threshold==cut)]
                    hi = v[mag[src]>=cut]
                    if len(line)!=1 or line.n.item()!=len(src) or line.high_n.item()!=len(hi):
                        raise ValueError("Wrong denominator")
                    gap.append(abs(math.fsum(v)/len(src)-line.MAE.item()))
                    if len(hi):
                        gap.append(abs(math.fsum(hi)/len(hi)-line.high_MAE.item()))
                    elif not np.isnan(line.high_MAE.item()):
                        raise ValueError("Unobserved high error")
        if not np.isfinite(gap).all() or max(gap)>1.e-11:
            raise ArithmeticError("MAE cross-check disagrees")
        checks.append(dict(sample=name,rows=len(src),methods=len(saved),checked=len(gap),
                           max_abs=max(gap)))
    return checks


def run(study,root,pins,uncapped):
    uid,meta,out,audit = predict(root,study,pins,uncapped)
    dest = pins/"scores"
    audit["replay"] = [dict(training=uid,forecasts=file_id(root/SPLIT/"forecasts.npz"),
                           source=file_id(Path(__file__)),
                           predictor=file_id(Path(__file__).with_name("mla_forecast.py")))]
    publish(dest,audit)
    for name,part,ix in views(meta,uncapped):
        held = {k:v[ix] for k,v in out.items()}
        stats = points(name,part,held)
        stats.update(inference(name,part,held))
        publish(dest/name,stats)
        print(name,len(ix),int(ix.sum()),flush=True)
    checks = verify(root,dest,uncapped)
    publish(dest,dict(verification=checks))
    print(pd.DataFrame(checks).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study",type=Path)
    p.add_argument("--uncapped",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        run(args.study,MODEL if args.uncapped else ROOT,EXTRA if args.uncapped else PUBLIC,
            args.uncapped)
