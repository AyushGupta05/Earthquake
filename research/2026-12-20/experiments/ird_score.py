"""Paired out-of-sample comparison of tail rules on numeric benchmark tasks."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.confirm import RHO,SPEND
from experiments.dominance import Dominance
from experiments.ird_fit import selected,signature
from experiments.ird_split import indices,read,split,REPEATS
from experiments.metrics import worst
from experiments.moment_audit import evidence,proposal
from experiments.pricing import price,choose
from experiments.projection import UniformBins
from experiments.rank_audit import fit
from experiments.transfer import LOW

TILTS=(1.,1.25,1.5,2.,3.,5.,10.,25.,100.,256.)


def clipped(f,r,t,weights=TILTS):
    """Direct tail-weighted quantiles using the same upward caps as P10."""
    cap=proposal(f,r,t,alert=False)[0]
    u=f.prob(t)
    out=[]
    for w in weights:
        a=(u+w*(1-u))/2.
        q=np.where(a<=u,a,u+(a-u)/w)
        out.append(np.clip(f.quantile(q.clip(0.,1.)),r,r+cap))
    return np.column_stack(out)


def select(r,truth,f,t):
    """First entry is fallback. Use observed tail saving only on feasible settings."""
    preds=clipped(f,r,t)
    high=truth>=t
    if not high.any():
        return -1
    cost=(abs(preds-truth[:,None])-abs(r-truth)[:,None]).mean(0)
    gain=(preds[high]-r[high,None]).mean(0)
    valid=(cost<=0.)&(gain>0.)
    return int(np.argmax(np.where(valid,gain,-np.inf))) if valid.any() else -1


def rules(ref,pool,homogeneous,cut,y_fit,y_cal,tr,va,te):
    """The fitted actions do not have an input for the held-out labels."""
    r=UniformBins(ref,LOW).quantile(.5)
    ft=UniformBins(pool[te],LOW)
    med=ft.quantile(.5)
    d,g=proposal(ft,r[te],cut,alert=False)
    out=dict(reference=r[te],pool=med,homogeneous=UniformBins(homogeneous[te],LOW).quantile(.5),
             average=(med+r[te])/2.,protected_median=np.clip(med,r[te],r[te]+d))
    for name,ids,y in (("train",tr,y_fit),("cal",va,y_cal)):
        fc=UniformBins(pool[ids],LOW)
        w=np.ones(len(ids))
        model=Dominance(fc,r[ids],cut,RHO)
        k,_,_=price(model,w,SPEND)
        out[name+"_P2"]=choose(Dominance(ft,r[te],cut,RHO),k)
        info=evidence(y,r[ids],cut,fc,w,alert=False)
        _,_,steps=fit(info)
        for key in ("nominal","observed","safe_mean"):
            steps[key]=info.fit(key).step
        for key in ("P8","P10","nominal","observed","safe_mean","flipped","calibrated","uniform"):
            out[name+"_"+key]=r[te]+d*steps[key][g]
        if name=="cal":
            idx=select(r[ids],y,fc,cut)
            tilted=clipped(ft,r[te],cut)
            out["tilt_cal"]=r[te] if idx==-1 else tilted[:,idx]
            out["tilt_3"]=tilted[:,TILTS.index(3.)]
    for name,v in out.items():
        if not np.isfinite(v).all():
            raise ValueError("Nonfinite action")
        if name in ("pool","homogeneous","average"):
            continue
        if (v<r[te]-1.e-12).any() or (v>np.maximum(r[te],2*cut-r[te])+1.e-12).any():
            raise ArithmeticError("Protection interval violated")
        if not name.endswith("P2") and np.any((v>=cut)!=(r[te]>=cut)):
            raise ArithmeticError("Unexpected boundary crossing")
    return out
def fold_output(name,root,x,y,seed,f,tr,va,te):
    path=root/"forecasts"/name/f"r{seed}_f{f}.npz"
    with np.load(path) as z:
        if z["digest"].item()!=signature(x,y,tr,va,te,seed,f):
            raise ValueError("Invalid posterior cache")
        l,h=float(z["low"]),float(z["high"])
        if l!=y[tr].min() or h!=y[tr].max():
            raise ValueError("Training range disagreement")
        probs=[z[k] for k in ("reference","pool","homogeneous")]
    scale=(h-l)/10.
    for direction,sign in (("high",1),("low",-1)):
        lower=l if sign==1 else -h
        cut=float(np.quantile(sign*y[tr],.95))
        t=4.+(cut-lower)/scale
        def labels(idx):
            return 4.+(sign*y[idx]-lower)/scale
        actions=rules(*[p[:,::sign] for p in probs],t,labels(tr),labels(va),tr,va,te)
        data=pd.DataFrame({k:sign*((v-4.)*scale+lower) for k,v in actions.items()})
        data["tail"]=sign*y[te]>=cut
        data["y"]=y[te]
        data["cut"]=cut
        data["sign"]=sign
        data["seed"]=seed
        data["fold"]=f
        data["id"]=te
        yield direction,data


def aggregate(table,name,family,direction):
    """Pool full test folds. Each record appears once per repetition."""
    cols=[a for a in table if a not in ("tail","y","cut","sign","seed","fold","id")]
    is_high=table["tail"].to_numpy()
    ref=table["reference"].to_numpy()
    truth=table["y"].to_numpy()
    base=abs(ref-truth)
    threshold=table["cut"].to_numpy()
    sign=table["sign"].to_numpy()
    seed=table["seed"].to_numpy()
    tol=max(base.mean(),1.e-20)*1.e-10
    count=is_high.sum()
    def tailmean(z):
        return z[is_high].mean() if count else np.nan
    rows=[]
    for key in cols:
        point=table[key].to_numpy()
        err=abs(point-truth)
        delta=err-base
        flip=(sign*ref>=threshold)!=(sign*point>=threshold)
        r=dict(dataset=name,family=family,direction=direction,method=key,
               n=len(truth),n_tail=count,n_unique=table.id.nunique(),MAE=err.mean(),tail_MAE=tailmean(err),
               d_MAE=delta.mean(),d_tail=tailmean(delta),base_MAE=base.mean(),base_tail=tailmean(base),
               pct_MAE=100*delta.mean()/base.mean() if base.mean()>0. else np.nan,
               pct_tail=100*tailmean(delta)/tailmean(base) if tailmean(base)>0. else np.nan,
               d_worst05=worst(err)-worst(base),d_worst01=worst(err,.01)-worst(base,.01),
               harms=int(np.sum((delta>tol)&is_high)),helps=int(np.sum((delta<-tol)&is_high)),
               flips=int(np.sum(flip)),extra_crossings=int(np.sum(flip&(sign*point>=threshold))),
               same_or_better=bool(delta.mean()<=0),success=bool(delta.mean()<=0 and tailmean(delta)<-tol))
        both=True
        for s in REPEATS:
            active=seed==s
            if not active.any():
                raise ValueError("Missing repetition")
            dm=delta[active].mean()
            dt=delta[active&is_high].mean() if (active&is_high).any() else np.nan
            r[f"mean_{s}"]=dm
            r[f"tail_{s}"]=dt
            both &= bool(dm<=0 and dt<-tol)
        r["both_repeats"]=both
        rows.append(r)
    return rows


def score(row,root):
    frame=read(root,row.dataset)
    x,y=frame.iloc[:,1:].to_numpy("f4"),frame.iloc[:,0].to_numpy(float)
    table={"high":[],"low":[]}
    for seed in REPEATS:
        folds,_=split(x,seed)
        for f in range(5):
            for key,pred in fold_output(row.dataset,root,x,y,seed,f,*indices(folds,f)):
                table[key].append(pred)
    out=[]
    for key,frames in table.items():
        data=pd.concat(frames,ignore_index=True)
        if (data.groupby(["seed","id"]).size()!=1).any() or len(data)!=len(x)*len(REPEATS):
            raise ValueError("Missing or duplicate forecast")
        out+=aggregate(data,row.dataset,row.family,key)
    return pd.DataFrame(out)


def summarize(z):
    family=z.groupby(["method","direction","family"])[["pct_MAE","pct_tail"]].mean()
    bydir=z.groupby(["method","direction"]).agg(datasets=("dataset","size"),
                      successes=("success","sum"),repeat_success=("both_repeats","sum"),
                      mean_ok=("same_or_better","sum"),mean_pct=("pct_MAE","mean"),
                      tail_pct=("pct_tail","mean"),median_pct=("pct_MAE","median"),
                      median_tail=("pct_tail","median"),harms=("harms","sum"),flips=("flips","sum"))
    return bydir.join(family.groupby(level=[0,1]).mean().add_prefix("family_")).reset_index()


def main(a):
    folder=a.root/"scores"
    folder.mkdir(exist_ok=True)
    rows=selected(a.root)
    with threadpool_limits(limits=1):
        for row in rows:
            path=folder/(row.dataset+".csv")
            if a.names and row.dataset not in a.names:
                continue
            if a.ready_only and not (a.root/"forecasts"/row.dataset/f"r{REPEATS[-1]}_f4.npz").exists():
                continue
            if not path.exists() or a.redo:
                table=score(row,a.root)
                tmp=path.with_suffix(".part.csv")
                table.to_csv(tmp,index=False)
                tmp.replace(path)
                print("Scored",row.dataset,flush=True)
    paths=[folder/(row.dataset+".csv") for row in rows]
    if not all(p.exists() for p in paths):
        print("Scored",sum(p.exists() for p in paths),"of",len(rows))
        return
    z=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    if not (z.groupby(["direction","method"]).size()==len(rows)).all():
        raise ValueError("Incomplete results")
    z.to_csv(a.dest/"ird_scores.csv",index=False)
    s=summarize(z)
    s.to_csv(a.dest/"ird_overview.csv",index=False)
    print(s.query("method in ['cal_P8','cal_P10','train_P10','tilt_cal']").to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(".cache/ird"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--ready-only",action="store_true")
    p.add_argument("--redo",action="store_true")
    p.add_argument("names",nargs="*")
    main(p.parse_args())
