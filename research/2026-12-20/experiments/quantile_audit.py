"""Independent fold pricing and assessment of P11 and its matched controls."""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from experiments.confirm import RHO,SPEND
from experiments.decision import CUTOFF,_check
from experiments.guard_audit import cvar_band
from experiments.metrics import metadata,summarize
from experiments.paired import infer,family_info
from experiments.projection import UniformBins
from experiments.quantile_budget import Policy
from experiments.quantile_rule import apply,calibration,calibrated_rule,calibrated_fraction
from experiments.replay import DURATIONS,median
from experiments.residual import weighted
from experiments.screen import read,HEADS

SOURCES=("pool","static","joint")


def center(pool,static,source):
    if source=="pool":
        return UniformBins(pool)
    if source=="static":
        return UniformBins(static)
    if source=="joint":
        return UniformBins((2.*UniformBins(pool).p+UniformBins(static).p)/3.)
    raise ValueError("Unknown probability source")


def models(c,w):
    rule,opt,limit=c.solve(w)
    reverse,_,_=c.solve(w,reverse=True)
    settings=dict(P11=rule,reverse=reverse,probability=calibrated_rule(c,w),
                  uniform=calibrated_rule(c,w,uniform=True))
    proof=dict(order=opt.level,order_upper=opt.max_level,unrestricted=opt.robust,
               max_unrestricted=opt.max_robust,budget=limit,paid=opt.cost,
               thresholds=rule.threshold.tolist(),ties=rule.tie.tolist())
    return settings,proof


def audit_controls(f,r,t,fits,alert=True,verify=True):
    """Test features only. Ordinary tilt here uses the same pointwise ceiling as P11."""
    c=calibration(f,r,t,alert)
    s=c.score
    q=fits["P11"]
    m=q.movement(s,c.free,c.sizes)
    expense=c.expense(m)
    v=np.minimum(c.cap,r+m)
    if verify:
        np.testing.assert_allclose(v,apply(f,r,t,q,alert),rtol=0.,atol=5.e-10)
    controls=dict(P11=v,zero=r+c.free,
                  reverse=r+fits["reverse"].movement(1.-s,c.free,c.sizes),
                  median=f.quantile(.5).clip(r,c.cap),
                  triple=weighted(f,t,3.).clip(r,c.cap))
    for name in ("uniform","probability"):
        pct=calibrated_fraction(c,fits[name],uniform=name=="uniform")
        controls[name]=r+c.free+np.sum(c.sizes*pct,axis=1)
    return {key:np.clip(value,r,c.cap) for key,value in controls.items()},expense,c.credit


def infer_one(data,cat,source,fold,seconds,mix,others=None,static=None):
    """One complete deadline and a serialized calibration table. No outcomes are read."""
    if seconds not in DURATIONS or fold not in range(5) or cat not in CUTOFF:
        raise ValueError("Unknown fold or deadline")
    if (data["fold"],data["seconds"],data["catalogue"],data["source"])!=(fold,seconds,cat,source):
        raise ValueError("Wrong decision settings")
    if data["T"]!=CUTOFF[cat] or data["rho"]!=RHO:
        raise ValueError("Changed threshold settings")
    r=median(_check({"mix":mix},("mix",))["mix"]).astype(float)
    pool=None
    if source!="static":
        if others is None or set(others)!=(set(HEADS)-{"mix"}):
            raise ValueError("Need all four complementary histograms")
        full=_check({"mix":mix,**others},HEADS)
        pool=np.mean(list(full.values()),axis=0,dtype=float)
    if source!="pool":
        _check({"mix":mix,"static":static},("mix","static"))
    rule=Policy(np.asarray(data["thresholds"]),np.asarray(data["ties"]))
    return apply(center(pool,static,source),r,data["T"],rule)


def run(tag,source,root,dest):
    src=tag.split("_")[0]
    folder,ordered=root/tag,root/(src+"_ordered")
    y,fold,ev,seq=metadata(root/src,src,full=src!="ceed")
    t=CUTOFF[tag]
    heads=read(folder)
    mix=heads["mix"]
    r=median(mix).astype(float)
    static=np.load(ordered/"full_static.npy",mmap_mode="r") if source!="pool" else None
    outputs={}
    expense=np.full_like(r,np.nan)
    credit=np.full_like(r,np.nan)
    pricing=[]
    for k in range(5):
        test=np.flatnonzero(fold==k)
        with np.load(folder/"pricing"/f"panel{k}.npz") as z:
            ix,w,p,rr=z["ix"],z["weight"],z["p"],z["r"]
        if ((fold[ix]==k).any() or not np.isclose(w.sum(),len(y)-len(test))
                or len(np.unique(ix))!=len(ix)):
            raise ValueError("Wrong training panel")
        q=None
        if static is not None:
            with np.load(ordered/f"full_panel{k}.npz") as z:
                if not np.array_equal(ix,z["ix"]) or not np.array_equal(w,z["weight"]):
                    raise ValueError("Ordered panel misaligned")
                q=z["p"]
        for j,d in enumerate(DURATIONS):
            train=center(p[:,j],None if q is None else q[:,j],source)
            c=calibration(train,rr[:,j],t)
            fits,proof=models(c,w)
            setting=dict(catalogue=tag,fold=k,seconds=d,source=source,T=t,rho=RHO,spend=SPEND,**proof)
            pricing.append(setting)
            for first in range(0,len(test),8192):
                i=test[first:first+8192]
                pool=np.mean([v[i,j] for v in heads.values()],axis=0,dtype=float) if source!="static" else None
                response=static[i,j] if static is not None else None
                f=center(pool,response,source)
                result,cost,credit_i=audit_controls(f,r[i,j],t,fits,verify=False)
                if first==0:
                    deployed=infer_one(json.loads(json.dumps(setting)),tag,source,k,d,mix[i,j],
                        {h:v[i,j] for h,v in heads.items() if h!="mix"} if source!="static" else None,response)
                    np.testing.assert_allclose(result["P11"],deployed,rtol=0.,atol=5.e-10)
                expense[i,j]=cost
                credit[i,j]=credit_i
                for key,a in result.items():
                    if key not in outputs:
                        outputs[key]=np.full_like(r,np.nan)
                    outputs[key][i,j]=a
        print(tag,source,"completed fold",k,flush=True)
    if not all(np.isfinite(a).all() for a in [expense,credit,*outputs.values()]):
        raise ValueError("Incomplete fold coverage")
    suffix=f"{tag}_{source}"
    (dest/f"quantile_fit_{suffix}.json").write_text(json.dumps(pricing,indent=2,allow_nan=False)+"\n")
    np.savez(folder/f"quantile_{source}.npz",**outputs)
    rows=[]
    for key,a in outputs.items():
        for j,d in enumerate(DURATIONS):
            s=a[:,j]
            old=r[:,j]
            if (s<old).any() or any(((s>=v)!=(old>=v)).any() for v in (3.95,t-.05,t)):
                raise ArithmeticError("Boundary violation")
            stats=summarize(y,ev,seq,t,s,old)
            if stats["tail_harmed"] or stats["alert_flips"]:
                raise ArithmeticError("Individual protection failed")
            band=cvar_band(abs(y-s),abs(y-old))
            rows.append(dict(catalogue=tag,method=key,seconds=d,source=source,**stats,**band,
                             point_pass=stats["d_MAE"]<=0. and stats["d_tail"]<0.,
                             d_near=(abs(y-s)-abs(y-old))[(y>=t-1)&(y<t)].mean(),
                             d_M4=(abs(y-s)-abs(y-old))[y>=4].mean()))
    diagnostics=[]
    for a in pricing:
        i=fold==a["fold"]
        j=DURATIONS.index(a["seconds"])
        obs=abs(y[i]-outputs["P11"][i,j])-abs(y[i]-r[i,j])
        diagnostics.append(dict(**{k:v for k,v in a.items() if k not in ("thresholds","ties")},
            expected=expense[i,j].mean(),realized=obs.mean(),exceeds=bool(obs.mean()>expense[i,j].mean()),
            shifted_bound=-(1-SPEND)*credit[i,j].mean(),
            over_budget=bool(expense[i,j].mean()>-(1-SPEND)*credit[i,j].mean()+1.e-12)))
    pd.DataFrame(diagnostics).to_csv(dest/f"quantile_transfer_{suffix}.csv",index=False)
    df=pd.DataFrame(rows)
    df.to_csv(dest/f"quantile_{suffix}.csv",index=False)
    sta=family_info(root/src,src)[0]
    intervals,_=infer(tag,y,t,fold,ev,seq,sta,{"mix":r,**outputs},("P11","probability","triple"))
    intervals.to_csv(dest/f"paired_quantile_{suffix}.csv",index=False)
    print(tag,source,df.query("method=='P11'")[["seconds","d_MAE","d_tail","worst_d_CVaR"]].to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogues",nargs="+",choices=CUTOFF)
    p.add_argument("--source",nargs="+",choices=SOURCES,default=SOURCES)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a=p.parse_args()
    for tag in a.catalogues:
        for source in a.source:
            run(tag,source,a.root,a.dest)
