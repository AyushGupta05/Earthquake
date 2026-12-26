"""P24. Fit the Pareto frontier outside the held-out sequence and evaluate it."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.cost_audit import score
from experiments.decision import CUTOFF
from experiments.ledger import context
from experiments.ordered_pool import train,Audit
from experiments.projection import UniformBins
from experiments.replay import DURATIONS

MODES = ("open","two","up")


def calibration(cache,prefix,ctx,t,k):
    with np.load(cache/f"{prefix}.npz") as z:
        tr,r,w,p,first,raw = (z[n] for n in ("ix","r","w","p","first","raw"))
        if float(z["t"])!=t:
            raise ValueError("Threshold mismatch")
    fold,y,seq = (ctx[key] for key in ("fold","y","seq"))
    if (tr.ndim!=1 or not np.issubdtype(tr.dtype,np.integer) or (tr<0).any()
            or (tr>=len(y)).any() or np.unique(tr).size!=len(tr)
            or np.intersect1d(seq[fold==k],seq[tr]).size):
        raise ValueError("Overlapping or invalid calibration rows")
    return (first,raw,r,t,w,y[tr],UniformBins(p))


def assess(ordered,cache,prefix,stage,out,y,ix,j,t):
    with np.load(cache/f"{prefix}_{stage}.npz") as z:
        np.testing.assert_array_equal(z["ix"],ix)
        if float(z["t"])!=t:
            raise ValueError("Threshold mismatch")
        r,first,raw = (z[k] for k in ("r","first","raw"))
    np.testing.assert_array_equal(r,out["mix"][ix,j])
    if len(first)!=len(ix) or len(raw)!=len(ix):
        raise ValueError("Missing rows of experts")
    for mode,policy in ordered.items():
        hold = Audit(policy)
        for start in range(0,len(r),8192):
            ids = slice(start,min(len(r),start+8192))
            points,maps = policy.predict(first[ids],raw[ids],r[ids],True)
            hold.add(maps,y[ix[ids]])
            for name,v in points.items():
                if name not in out:
                    out[name] = np.full(out["mix"].shape,np.nan)
                out[name][ix[ids],j] = v
        for row in hold.results():
            yield dict(stage=stage,mode=mode,**row)


def run(tag,root,dest,stages):
    if not stages or len(stages)!=len(set(stages)):
        raise ValueError("Check requested stages")
    ctx = context(tag,root)
    t = CUTOFF[tag]
    folder = root/tag
    cache = folder/"prices"
    y,fold = ctx["y"],ctx["fold"]
    results = {}
    for stage in stages:
        suffix = "" if stage=="archive" else "_"+stage
        with np.load(folder/f"cost{suffix}.npz") as z:
            results[stage] = dict(mix=z["mix"])
    logs,in_sample,test = [],[],[]
    for k in range(5):
        ids = np.flatnonzero(fold==k)
        for j in range(max(v["mix"].shape[1] for v in results.values())):
            sec = DURATIONS[j]
            key = dict(catalogue=tag,fold=k,seconds=sec)
            prefix = f"f{k}_s{sec}"
            design = calibration(cache,prefix,ctx,t,k)
            policies = {}
            for mode in MODES:
                policy,report,checks = train(*design,mode=mode)
                logs.append(dict(**key,**report))
                in_sample.extend(dict(**key,mode=mode,**row) for row in checks)
                policies[mode] = policy
                print(tag,"menu frontier",k,sec,mode,report["vertices"],report["rounds"],
                      round(report["bound_ratio"],5),report["actual_excess"],flush=True)
            for stage,out in results.items():
                if j<out["mix"].shape[1]:
                    observations = assess(policies,cache,prefix,stage,out,y,ids,j,t)
                    test.extend(dict(**key,**row) for row in observations)
    suffix = "" if "archive" in stages else "_"+("_".join(stages))
    for table,key in ((logs,"certificates"),(in_sample,"design"),(test,"test")):
        pd.DataFrame(table).to_csv(dest/f"price24_{tag}_{key}{suffix}.csv",index=False)
    for stage,values in results.items():
        score(tag,ctx,values,stage,folder,dest,"price24","P24_up","P24_two")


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
