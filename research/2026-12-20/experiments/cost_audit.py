"""P23 secondary tests and reusable held-out panels for decision aggregation."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.cost_lists import learn_experts,learn
from experiments.coverage_audit import load,study_sample
from experiments.decision import CUTOFF
from experiments.ledger import context,record
from experiments.probe import design
from experiments.projection import UniformBins
from experiments.replay import DURATIONS


def save(folder,key,**values):
    tmp = folder/(key+".part.npz")
    np.savez(tmp,**values)
    tmp.replace(folder/(key+".npz"))


def score(tag,ctx,pts,stage,folder,dest,bank="cost",up="P23_up",two="P23_two"):
    suffix = "" if stage=="archive" else "_"+stage
    t = CUTOFF[tag]
    r = pts["mix"]
    scores = []
    for name,a in pts.items():
        if name=="mix":
            continue
        if not np.isfinite(a).all() or a.shape!=r.shape:
            raise ArithmeticError("Invalid predictions")
        if name.startswith((up,two)) and any(((r>=v)!=(a>=v)).any() for v in (3.95,t-.05,t)):
            raise ArithmeticError("Protected boundary crossed")
        if name.startswith(up) and (a<r-1.e-10).any():
            raise ArithmeticError("Downward move in protected mode")
        for j in range(a.shape[1]):
            row = record(tag,name,DURATIONS[j],a[:,j],r[:,j],ctx)
            if name.startswith(up) and row["tail_harmed"]:
                raise ArithmeticError("Unprotected tail")
            scores.append(row)
    save(folder,bank+suffix,**pts)
    table = pd.DataFrame(scores)
    table.to_csv(dest/f"ledger_{tag}_{bank}{suffix}.csv",index=False,float_format="%.16g")
    print(tag,stage,table.groupby("method").agg(pass_count=("point_pass","sum"),
        worst=("d_MAE","max"),mean=("pct_all","mean"),high=("pct_high","mean"),
        profiles=("profile_pass","sum"),cv=("band_pass","sum")).round(6).to_string(),flush=True)


def run(tag,root,dest,stages):
    if not stages or len(set(stages))!=len(stages):
        raise ValueError("Check waveform stages")
    ctx = context(tag,root)
    t = CUTOFF[tag]
    y,fold,seq = map(ctx.get,("y","fold","seq"))
    folder = root/tag
    cache = folder/"prices"
    cache.mkdir(exist_ok=True)
    original,station = study_sample(tag,root,ctx)
    data = {stage:load(tag,root,stage,station,len(y),original) for stage in stages}
    out = {key:dict(mix=v[1]) for key,v in data.items()}
    logs = []
    for k in range(5):
        with np.load(folder/"pricing"/f"panel{k}.npz") as z:
            tr,w,p,r = (z[key] for key in ("ix","weight","p","r"))
        test = np.flatnonzero(fold==k)
        if (fold[tr]==k).any() or np.intersect1d(seq[tr],seq[test]).size:
            raise ValueError("Overlapping sequences")
        for j in range(max(v[1].shape[1] for v in data.values())):
            sec = DURATIONS[j]
            prefix = f"f{k}_s{sec}"
            f = UniformBins(p[:,j])
            x = design(f,r[:,j],t,original[tr,j],station[tr])["P15"]
            trained,a,raw,h = learn_experts(f,r[:,j],t,x,y[tr],w,seq[tr])
            rule,stats = learn(a,raw,r[:,j],t,w,y[tr],h)
            logs.extend(dict(catalogue=tag,fold=k,seconds=sec,**row) for row in stats)
            save(cache,prefix,ix=tr,r=r[:,j],t=t,w=w,first=a,raw=raw,p=h.p)
            for stage,(pool,ref,spec) in data.items():
                if j>=ref.shape[1]:
                    continue
                first,resid = [],[]
                for start in range(0,len(test),16384):
                    ix = test[start:start+16384]
                    z = UniformBins(pool(ix,j))
                    b = ref[ix,j]
                    view = design(z,b,t,spec[ix,j],station[ix])["P15"]
                    left,right = trained.predict(z,view,t)
                    first.append(left)
                    resid.append(right)
                    for name,result in rule.predict(left,right,b,t).items():
                        if name not in out[stage]:
                            out[stage][name] = np.full(ref.shape,np.nan)
                        out[stage][name][ix,j] = result
                save(cache,prefix+"_"+stage,ix=test,r=ref[test,j],t=t,
                     first=np.concatenate(first),raw=np.concatenate(resid))
            print(tag,"cost",k,sec,flush=True)
    suffix = "" if "archive" in stages else "_"+("_".join(stages))
    pd.DataFrame(logs).to_csv(dest/f"cost_fit_{tag}{suffix}.csv",index=False)
    for stage,outputs in out.items():
        score(tag,ctx,outputs,stage,folder,dest)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--stages",choices=("archive","prefix","trigger"),nargs="+",default=["archive"])
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(tag,a.root,a.dest,a.stages)
