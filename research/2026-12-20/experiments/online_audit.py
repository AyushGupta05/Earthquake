"""Compare P12 with P11 and strictly sequential budget and priority controls."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.guard_audit import cvar_band
from experiments.metrics import metadata,summarize
from experiments.online import Stream,priority,from_histograms
from experiments.online_scan import scan
from experiments.overlap import sources
from experiments.paired import infer
from experiments.projection import UniformBins
from experiments.quantile_budget import Policy
from experiments.quantile_rule import calibration,prices,ceiling
from experiments.replay import DURATIONS,median
from experiments.screen import read


def time_order(src,folder,y,study,fold,sta):
    if src=="chile":
        with np.load(folder/"meta.npz") as z:
            stamps=z["origin_t"]
    else:
        stamps=sources(src,folder,y.astype("f4"),study)[3]["sensor_time"][1]
    if not np.isfinite(stamps).all():
        raise ValueError("Missing arrival times")
    key=pd.factorize(pd.MultiIndex.from_arrays([fold,sta]))[0]
    order=np.lexsort((np.arange(len(y)),stamps,key))
    return key,order,stamps


def cumulative(values,start):
    c=np.cumsum(values,dtype=float)
    new=np.flatnonzero(start)
    prev=np.r_[0.,c[new[1:]-1]]
    return c-np.repeat(prev,np.diff(np.r_[new,len(c)]))


def measure(c,d,step):
    rem=np.maximum(0.,step[:,None]-(np.cumsum(d,1)-d))
    return np.sum(np.minimum(d,rem)*c,axis=1)


def compare(c,start,rank,b,d,target,prob,rev=False):
    """All inputs are prediction-time quantities sorted into consecutive streams."""
    finish=np.r_[start[1:],True]
    baseline_bill=measure(c,d,target)
    balances=cumulative(b-baseline_bill,start)
    violated=np.minimum.reduceat(balances,np.flatnonzero(start)) < -1.e-8
    old=dict(streams=start.sum(),P11_over=violated.sum(),P11_over_steps=(balances< -1.e-8).sum(),
             P11_final_over=(balances[finish]< -1.e-8).sum(),P11_max_deficit=max(0.,-balances.min()))
    cases=[("P12",1.,target,False),("quarter",.25,target,False),("clip",0.,target,False),
           ("minimum",1.,np.zeros_like(target),False),("probability",1.,prob,False),
           ("conservative",1.,target,True)]
    if rev:
        cases=[("reversed",1.,target,False)]
    for name,gamma,x,cons in cases:
        output=scan(c,start,rank,b,d,x,gamma=gamma,conservative=cons)
        move,bill,cash,reserve,required,ratio,oracle,_=output.T
        check=cumulative(b-bill,start)
        if np.max(abs(check-cash))>1.e-7 or check.min() < -1.e-8:
            raise ValueError("Inconsistent account")
        np.testing.assert_allclose(measure(c,d,move),bill,atol=1.e-9,rtol=0.)
        positive=finish&np.isfinite(ratio)
        pct=np.quantile(ratio[positive],[.05,.5]) if positive.any() else [np.nan]*2
        proof=dict(**old,beta=Stream(c,gamma=gamma).beta,movement=move.mean(),
                   model_change=np.mean(bill-4*b),credit=4*b.mean(),spent=bill.mean(),
                   above=(move>x+1.e-8).mean(),below=(move<x-1.e-8).mean(),
                   changed=(abs(move-target)>1.e-8).mean(),diff=np.mean(move-target),
                   ending_reserve=reserve[finish].sum(),min_cash=check.min(),
                   observed_streams=positive.sum(),minimum_ratio=np.min(ratio) if positive.any() else np.nan,
                   final_ratio_p05=pct[0],final_ratio_median=pct[1],
                   total_fraction=move.sum()/oracle[finish].sum() if positive.any() else np.nan)
        yield name,move,proof


def run(tag,root,dest,study):
    src=tag.split("_")[0]
    directory=root/src
    folder=root/tag
    y,fold,ev,seq=metadata(directory,src,full=src!="ceed")
    n=len(y)
    with np.load(directory/"meta.npz") as z:
        station=z["station"]
    key,order,times=time_order(src,directory,y,study,fold,station)
    heads=read(folder)
    r=median(heads["mix"]).astype(float)
    t=CUTOFF[tag]
    settings=json.loads((dest/f"quantile_fit_{tag}_pool.json").read_text())
    with np.load(folder/"quantile_pool.npz") as z:
        targets=z["P11"]
        prob=z["probability"]
        free=z["zero"]
    c=prices()[24:]
    rows=[]
    outputs={}
    for j,sec in enumerate(DURATIONS):
        d=np.zeros((n,len(c)))
        b=np.zeros(n)
        ranks=np.full(n,-1,dtype=np.int32)
        ref=r[:,j]
        cap=ceiling(ref,t)
        for first in range(0,n,8192):
            i=slice(first,first+8192)
            f=UniformBins(np.mean([v[i,j] for v in heads.values()],axis=0,dtype=float))
            e=calibration(f,ref[i],t)
            np.testing.assert_allclose(ref[i]+e.free,free[i,j],atol=1.e-9,rtol=0.)
            d[i],b[i],ranks[i]=e.sizes,.25*e.credit,priority(e.score)
        for rev in (False,True):
            ids=order[::-1] if rev else order
            start=np.r_[True,np.diff(key[ids])!=0]
            ties=((~start[1:])&(np.diff(times[ids])==0)).sum()
            target=np.maximum(targets[ids,j]-free[ids,j],0.)
            expected=np.maximum(prob[ids,j]-free[ids,j],0.)
            for name,v,info in compare(c,start,ranks[ids],b[ids],d[ids],target,expected,rev):
                if name not in outputs:
                    outputs[name]=np.empty_like(r)
                pred=outputs[name][:,j]
                pred[ids]=np.clip(free[ids,j]+v,ref[ids],cap[ids])
                if name=="P12":
                    # Replay the first short stream fragment via the unaccelerated API.
                    stream=Stream(c)
                    for h in range(min(len(y),40)):
                        ix=ids[h]
                        if start[h]:
                            stream=Stream(c)
                        one=next(z for z in settings if z["fold"]==fold[ix] and z["seconds"]==sec)
                        rule=Policy(np.asarray(one["thresholds"]),np.asarray(one["ties"]))
                        single=UniformBins(np.mean([z[ix:ix+1,j] for z in heads.values()],axis=0,dtype=float))
                        a,_=from_histograms(single,ref[ix],t,rule,stream)
                        np.testing.assert_allclose(a,pred[ix],atol=1.e-8,rtol=0.)
                stats=summarize(y,ev,seq,t,pred,ref)
                if (stats["tail_harmed"] or any(((pred>=u)!=(ref>=u)).any() for u in [3.95,t-.05,t])):
                    raise ArithmeticError("Decision or individual protection failed")
                diff=abs(pred-y)-abs(ref-y)
                gap=diff[ids]-info["model_change"]
                band=cvar_band(abs(pred-y),abs(ref-y))
                rows.append(dict(catalogue=tag,seconds=sec,method=name,tied_times=ties,**info,
                    **stats,**band,point_pass=stats["d_MAE"]<=0. and stats["d_tail"]<0.,
                    d_M4=diff[y>=4].mean(),d_near=diff[(y>=t-1)&(y<t)].mean(),
                    empirical_minus_model=gap.mean(),
                    stream_realized_increase=(np.add.reduceat(diff[ids],np.flatnonzero(start))>1.e-8).sum()))
        print(tag,sec,"completed",flush=True)
    np.savez(folder/"online.npz",**outputs)
    df=pd.DataFrame(rows)
    df.to_csv(dest/f"online_{tag}.csv",index=False)
    intervals,_=infer(tag,y,t,fold,ev,seq,station,{"mix":r,**outputs},("P12","clip","conservative"))
    intervals.to_csv(dest/f"paired_online_{tag}.csv",index=False)
    print(df.query("method=='P12'")[["seconds","d_MAE","d_tail","changed","minimum_ratio","beta"]])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("catalogues",nargs="+",choices=CUTOFF)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    args=p.parse_args()
    for tag in args.catalogues:
        run(tag,args.root,args.dest,args.study)
