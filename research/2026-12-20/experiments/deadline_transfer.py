"""P84. Reuse only frozen Northern California calibration decisions across periods."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.boundary_audit import protect,changes
from experiments.compact import Compact,filename,keys
from experiments.deadline_audit import read_rule
from experiments.forward_predict import PERIODS,load_base,info,verify_npz
from experiments.forward_stats import masks,valid
from experiments.replay import DURATIONS
from experiments.replay_identity import file_id
from experiments.screen import HEADS
from experiments.spectral import descriptors
from experiments.transport_data import signature
from experiments.transport_predict import TAG
from experiments.transport_stats import BASES,paired
from experiments.weak_motion import describe
from experiments.width_rule import move,restrict


CANDIDATES = ("P78","P82","midpoint","mix_side","pool_side","mix_safe","pool_safe")
INPUTS = (*BASES,"P58","P58_anchor","P58_tilt")


def policies(root,dest,k):
    folder = root/"verified"/".cache"/TAG/"deadline_archive"
    old = filename(dest/"verified",TAG,k)
    original = file_id(old)
    design = pd.read_csv(dest/"verified/deadline/archive"/f"{TAG}_design.csv")
    rules = {}
    for d in DURATIONS:
        sel = design[(design.fold==k)&(design.seconds==d)]
        if (len(sel)!=1 or sel.original.item()!=original
                or sel.sha256.item()!=file_id(folder/f"f{k}_{d}.json")):
            raise ValueError("Stale decision file or parent")
        rules[d] = read_rule(folder,TAG,"archive",k,d,original)
    return Compact(old,TAG,k,True),rules


def check_inputs(policy,raw,static,sites,heads,x):
    """Reconstruct the anchor and both endpoints without outcome labels."""
    peak = 0.
    for j,d in enumerate(DURATIONS):
        for start in range(0,len(raw),512):
            ix = slice(start,start+512)
            wave = raw[ix,:,:100*d].astype(float)
            spec = descriptors(wave,d).astype("f4")
            motion = describe(wave,static[ix,0].astype(bool)).astype("f4")
            z = policy.correct({h:heads[h][ix,j] for h in HEADS},d,static[ix],
                               spec,motion,sites[ix],True)
            for key in ("P58_anchor","P58","P58_tilt"):
                delta = abs(z[key]-x[key][ix,j])
                np.testing.assert_allclose(delta,0.,atol=1.e-10,rtol=0.)
                peak = max(peak,float(delta.max()))
    return peak


def issue(x,rules,g):
    """Each predictor receives only the corresponding horizon of the input."""
    a,q = x["P58_anchor"],x["P58"]
    if (set(rules)!=set(DURATIONS) or a.shape!=(len(a),3) or not len(a)
            or not 0.<=g<=1. or any(x[key].shape!=a.shape or not np.isfinite(x[key]).all()
                                     for key in INPUTS)):
        raise ValueError("Incomplete inputs or rules")
    np.testing.assert_allclose(a+g*(x["P58_tilt"]-a),q,atol=1.e-10,rtol=0.)
    out = {name:np.empty_like(a,dtype=float) for name in CANDIDATES}
    checks = []
    for j,d in enumerate(DURATIONS):
        if rules[d].seconds!=d:
            raise ValueError("Wrong scheduled deadline")
        first,last = a[:,j],q[:,j]
        share = np.sqrt(d/5.)
        b = move(first,last,share)
        one,two = restrict(first,last,share,d/5.)
        z = rules[d].issue(first,last)
        excess = np.maximum(z-np.maximum(one,two),np.minimum(one,two)-z)
        if not np.isfinite(z).all() or excess.max()>1.e-11:
            raise ArithmeticError("Rule left its interval")
        out["P78"][:,j] = b
        out["P82"][:,j] = z
        out["midpoint"][:,j] = .5*(one+two)
        for ref in ("mix","pool"):
            for name,safe in (("side",False),("safe",True)):
                out[ref+"_"+name][:,j] = protect(z,x[ref][:,j],5.,safe)
        checks.append(dict(seconds=d,n=len(a),max_departure=max(0.,float(excess.max())),
                           avg_shift=abs(z-b).mean(),max_shift=abs(z-b).max()))
    return out,checks


def evaluate(region,k,meta,x,free=False):
    y,w,seq,event = valid(meta,x)
    refs = [*BASES,"P58","P78"]+(["free15"] if free else [])
    options = ["P58",*CANDIDATES]
    names = list(dict.fromkeys(refs+options))
    ids = {v:i for i,v in enumerate(names)}
    rows,alerts = [],[]
    sub = masks(meta)
    for j,d in enumerate(DURATIONS):
        values = np.column_stack([x[key][:,j] for key in names])
        error = abs(values-y[:,None])
        for name in options:
            for p,t in ((3.95,4),(4.,4),(4.95,5),(5.,5)):
                q,r = x[name][:,j],x["mix"][:,j]
                high = y>=t
                harm = error[:,ids[name]]>error[:,ids["mix"]]
                flip = (q>=p)!=(r>=p)
                alerts.append(dict(region=region,fold=k,seconds=d,method=name,
                      **changes(q,r,y,p,t),harmed=int((high&harm).sum()),
                      high_n=int(high.sum()),flip_weight=float(w[flip].sum()),
                      harm_weight=float(w[high&harm].sum())))
        for pop in ("all","clean"):
            for ref in refs:
                measures = {}
                i = ids[ref]
                for t in (0,4,5):
                    sel = sub[pop]&(y>=t) if t else sub[pop]
                    delta = error[sel]-error[sel,i,None]
                    stat = paired(delta,w[sel],seq[sel])
                    rank = np.unique(event[sel],return_inverse=True)[1]
                    if sel.any():
                        ew = w[sel]/np.bincount(rank,weights=w[sel])[rank]
                        stat["event_d"] = np.average(delta,axis=0,weights=ew)
                        stat["mae"] = np.average(error[sel],axis=0,weights=w[sel])
                        stat["ref_mae"] = stat.mae.iloc[i]
                        np.testing.assert_allclose(stat.mae-stat.ref_mae,stat.d,atol=1.e-10,rtol=0.)
                    else:
                        stat["mae"] = stat["ref_mae"] = stat["event_d"] = np.nan
                    stat["events"] = len(np.unique(rank))
                    measures[t] = stat
                for t in (4,5):
                    df = pd.concat([measures[0].add_prefix("all_"),
                                    measures[t].add_prefix("high_")],axis=1)
                    df = df.assign(method=names,reference=ref,region=region,fold=k,
                                   seconds=d,population=pop,threshold=t)
                    for c,tag,n in (("d","point",1),("event_d","event",1),("leave_max","leave",2)):
                        u,v = df["all_"+c],df["high_"+c]
                        ok = (df.high_clusters>=n)&u.notna()&v.notna()
                        df[tag+"_pass"] = ((u<=0.)&(v<0.)).astype("boolean").where(ok,pd.NA)
                    rows.append(df[df.method.isin(options)&df.method.ne(ref)])
    return pd.concat(rows,ignore_index=True),pd.DataFrame(alerts)


def run(a,period,region,k):
    data = a.root/PERIODS[period]/region
    cache = data/"chronological"
    frozen = a.root/"verified"/".cache"
    sig = signature(data)
    index = pd.read_csv(a.dest/f"{period}_inputs.csv")
    if set(index.loc[index.region==region,"sha256"])!={sig}:
        raise ValueError("Unrecognized station sample")
    stem = f"{period}_{region}_fold{k}"
    policy,rules = policies(a.root,a.dest,k)
    _,primary = info(frozen,load_base(a.study,frozen,k,False),k,False)
    z = verify_npz(cache,stem+"_values",sig,primary)
    x = {key:z[key] for key in INPUTS}
    with np.load(data/"meta.npz") as f:
        meta = dict(f)
    if a.free:
        _,token = info(frozen,load_base(a.study,frozen,k,True),k,True)
        x["free15"] = verify_npz(cache,stem+"_free",sig,token)["free15"]
    else:
        raw = np.load(data/"wave.npy",mmap_mode="r")
        heads = verify_npz(cache,stem+"_heads",sig,primary)
        peak = check_inputs(policy,raw,meta["static"],keys(meta["station"],meta["family"]),heads,x)
        del heads
    predictions,checks = issue(x,rules,policy.g)
    x.update(predictions)
    report,alerts = evaluate(region,k,meta,x,a.free)
    folder = a.dest/"deadline"/period
    folder.mkdir(exist_ok=True,parents=True)
    if a.free:
        report = report[report.reference=="free15"]
        suffix = "free"
    else:
        pd.DataFrame(checks).assign(region=region,fold=k,max_replay=peak,
            data=sig,model=primary).to_csv(folder/f"{stem}_checks.csv",index=False)
        alerts.to_csv(folder/f"{stem}_alerts.csv",index=False)
        suffix = "comparison"
    report.to_csv(folder/f"{stem}_{suffix}.csv",index=False)
    sel = report[(report.population=="all")&(report.method=="P82")&(report.threshold==5)]
    print(period,region,k,sel.groupby("reference").point_pass.sum().to_dict(),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("--root",type=Path,default=Path(".cache"))
    parser.add_argument("--dest",type=Path,default=Path("results"))
    parser.add_argument("--free",action="store_true")
    parser.add_argument("--folds",nargs="+",type=int,choices=range(5),default=[0])
    parser.add_argument("--regions",nargs="+",choices=("nc","sc"),default=["nc","sc"])
    parser.add_argument("--periods",nargs="+",choices=tuple(PERIODS),default=tuple(PERIODS))
    opt = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for fold in opt.folds:
            for group in opt.periods:
                for place in opt.regions:
                    run(opt,group,place,fold)
