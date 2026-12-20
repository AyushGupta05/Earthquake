"""P26 evaluation with outer-fold training and auxiliary disjoint calibration."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.cost_audit import save
from experiments.decision import CUTOFF
from experiments.landmark import grid
from experiments.ledger import context,record
from experiments.ordered_budget_audit import split
from experiments.price_audit import calibration
from experiments.projection import UniformBins
from experiments.replay import DURATIONS,median
from experiments.robust_gain import Law,Gains,optimize,action
from experiments.screen import read
from experiments.single_audit import panel
from experiments.training_panel import stratify


LEVELS = [.30,.40,.43,.46,.48,.52,.54,.57,.60,.70]
PRIMARY = {
   "P26":("all","open"), "P26_row":("row","open"),
   "P26_ends":("endpoints","open"), "P26_two":("all","two"),
   "P26_up":("all","up"), "P26_three":("all","open")}
AUXILIARY = ("P26_split","P26_split_obs","P26_split_three")


def basic(f,r,t):
    return np.column_stack((r,grid(f,t),*[f.quantile(v) for v in LEVELS]))


def halves(k,seq,y,t):
    if len(np.unique(seq))<2:
        return
    for j,(fit,test) in enumerate(split(seq,k)):
        select,w = stratify(fit,y[fit],t,24000,10911+10*k+j)
        if len(np.intersect1d(seq[select],seq[test])):
            raise ArithmeticError("Non-disjoint calibration")
        yield select,w,test


def read_cache(cache,stem,ix,t,r):
    with np.load(cache/(stem+".npz")) as d:
        np.testing.assert_array_equal(d["ix"],ix)
        np.testing.assert_array_equal(d["r"],r)
        np.testing.assert_equal(float(d["t"]),t)
        return np.column_stack((r,d["first"],d["raw"]))


def scores(tag,ctx,stage,out,folder,dest,split_ok):
    suffix = "" if stage=="archive" else "_"+stage
    ref = out["mix"]
    rows = []
    for name,a in out.items():
        if name=="mix":
            continue
        if a.shape!=ref.shape or not np.isfinite(a).all():
            raise ArithmeticError("Missing decisions")
        if name in ("P26_up","P26_two") and any(
                ((ref>=p)!=(a>=p)).any() for p in (3.95,CUTOFF[tag]-.05,CUTOFF[tag])):
            raise ArithmeticError("Invalid threshold crossing")
        if name=="P26_up" and (a<ref).any():
            raise ArithmeticError("Downward correction")
        for j,d in enumerate(DURATIONS[:ref.shape[1]]):
            row = record(tag,name,d,a[:,j],ref[:,j],ctx)
            if name=="P26_up" and row["tail_harmed"]:
                raise ArithmeticError("No-harm rule violated")
            row.update(models=3 if name.endswith("_three") else 15,auxiliary=name in AUXILIARY)
            if name in AUXILIARY:
                delta = abs(a[:,j]-ctx["y"])-abs(ref[:,j]-ctx["y"])
                high = split_ok&ctx["high"]
                row.update(eligible=split_ok.sum(),eligible_high=high.sum(),
                           eligible_all_delta=delta[split_ok].mean() if split_ok.any() else np.nan,
                           eligible_high_delta=delta[high].mean() if high.any() else np.nan)
            rows.append(row)
    save(folder,"gain"+suffix,**out)
    result = pd.DataFrame(rows)
    result.to_csv(dest/f"ledger_{tag}_gain{suffix}.csv",index=False,float_format="%.16g")
    print(tag,stage,result.groupby("method").agg(passed=("point_pass","sum"),
          worst=("d_MAE","max"),avg=("pct_all","mean"),high=("pct_high","mean"),
          profiles=("profile_pass","sum"),band=("band_pass","sum")).round(6).to_string(),flush=True)


def train(key,f,t,x,y,w,size,seq,part,law=None):
    obs = 1. if key=="P26_split_obs" else .5
    m = law if law is not None else Law(f,t,y,w,size,obs)
    typ,mode = PRIMARY.get(key,("all","open"))
    decision = optimize(Gains(m,x,typ,mode))
    log = dict(method=key,part=part,rows=len(y),high=(y>=t).sum(),prior=m.prior,
               sequences=len(np.unique(seq)),large_sequences=len(np.unique(seq[y>=t])),
               mode=mode,kind=typ,**decision.summary())
    return decision.weights,log


def run(tag,root,dest,stages):
    if not stages or len(set(stages))!=len(stages) or "archive" not in stages:
        raise ValueError("Include archive to specify the calibration data")
    ctx = context(tag,root)
    t = CUTOFF[tag]
    folder = root/tag
    cache = folder/"prices"
    y,fold,seq,n = (ctx[k] for k in ("y","fold","seq","n"))
    heads = read(folder)
    out,reference,samples = {},{},{}
    for stage in stages:
        path = "mix_identity.npy" if stage=="archive" else f"check_mix_{stage}.npy"
        samples[stage] = np.load(folder/path,mmap_mode="r")
        reference[stage] = median(samples[stage]).astype(float)
        out[stage] = {key:np.full(reference[stage].shape,np.nan) for key in [*PRIMARY,*AUXILIARY]}
        out[stage]["mix"] = reference[stage]
    split_ok = np.zeros(len(y),bool)
    logs,weights = [],[]
    for k in range(5):
        ix = np.flatnonzero(fold==k)
        parts = list(halves(k,seq[ix],y[ix],t))
        if parts:
            np.testing.assert_array_equal(np.sort(np.concatenate([d[-1] for d in parts])),
                                          np.arange(len(ix)))
            split_ok[ix] = True
        tr,w,ref,pdf = panel(folder,k,fold,tag.endswith("_local"))
        for j,sec in enumerate(DURATIONS):
            stem = f"f{k}_s{sec}"
            first,raw,r,_,sw,sy,h = calibration(cache,stem,ctx,t,k)
            with np.load(cache/(stem+".npz")) as z:
                np.testing.assert_array_equal(z["ix"],tr)
            for left,right in ((w,sw),(r,ref[:,j]),(sy,y[tr])):
                np.testing.assert_array_equal(left,right)
            f = UniformBins(pdf[:,j])
            banks = {3:basic(f,r,t),15:np.column_stack((r,first,raw))}
            laws = {3:Law(f,t,sy,w,n[tr]),15:Law(h,t,sy,w,n[tr])}
            def keep(name,fit):
                v,a = fit
                key = dict(catalogue=tag,fold=k,seconds=sec)
                logs.append(dict(**key,**a))
                weights.extend(dict(**key,part=a["part"],method=name,expert=i,weight=q)
                               for i,q in enumerate(v) if q>0.)
                return v
            reg = {}
            for name in PRIMARY:
                num = 3 if name.endswith("_three") else 15
                reg[name] = keep(name,train(name,None,t,banks[num],sy,w,n[tr],seq[tr],-1,laws[num]))
            lifted = {}
            for stage,refmat in reference.items():
                if j>=refmat.shape[1]:
                    continue
                z = refmat[ix,j]
                x = read_cache(cache,stem+"_"+stage,ix,t,z)
                simple = np.concatenate([
                    basic(UniformBins(samples[stage][ix[s:s+8192],j]),z[s:s+8192],t)
                    for s in range(0,len(ix),8192)])
                lifted[stage] = {3:simple,15:x}
                for key,vec in reg.items():
                    mat = simple if key.endswith("_three") else x
                    out[stage][key][ix,j] = action(mat,vec,t,PRIMARY[key][1])
                if not parts:
                    for key in AUXILIARY:
                        out[stage][key][ix,j] = z
            if not parts:
                for name in AUXILIARY:
                    logs.append(dict(catalogue=tag,fold=k,seconds=sec,part=-2,method=name,rows=0,
                                  high=0,sequences=0,large_sequences=0,abstain=True,missing=True))
            for part,(ii,iw,te) in enumerate(parts):
                selected = ix[ii]
                pooled = np.mean([a[selected,j] for a in heads.values()],axis=0,dtype=float)
                hist = {15:UniformBins(pooled),3:UniformBins(heads["mix"][selected,j])}
                for key in AUXILIARY:
                    num = 3 if key.endswith("_three") else 15
                    estimates = lifted["archive"][num][ii]
                    fit = train(key,hist[num],t,estimates,y[selected],iw,n[selected],seq[selected],part)
                    vec = keep(key,fit)
                    for stage,bank in lifted.items():
                        out[stage][key][ix[te],j] = action(bank[num][te],vec,t,"open")
            print(tag,"gains",k,sec,flush=True)
    pd.DataFrame(logs).to_csv(dest/f"gain_{tag}_fit.csv",index=False)
    pd.DataFrame(weights).to_csv(dest/f"gain_{tag}_weights.csv",index=False)
    for stage,d in out.items():
        scores(tag,ctx,stage,d,folder,dest,split_ok)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--stages",nargs="+",choices=("archive","prefix","trigger"),default=["archive"])
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(tag,a.root,a.dest,a.stages)
