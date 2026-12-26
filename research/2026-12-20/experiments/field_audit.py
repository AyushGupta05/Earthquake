"""P77. Learn a stable two-input scalar from weighted calibration records only."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.cost_audit import save
from experiments.cut_gates import empiric
from experiments.decision import CUTOFF
from experiments.field_core import Problem
from experiments.field_fit import train
from experiments.ledger import record,context
from experiments.paired_profiles import comparisons
from experiments.replay import DURATIONS,THRESHOLDS
from experiments.stopping_users import inputs
from experiments.time_audit import assignments,bank_data,triplet,STAGES,pool_reference


def clipped(pair,y,w,other):
    """Refit a common cutoff on each direction of disagreement separately."""
    a,b = pair.T
    pos = empiric(b,a,y,w)
    neg = empiric(a,b,y,w)
    lo,hi = other.T
    return np.where(hi>lo,np.clip(pos,lo,hi),np.clip(neg,hi,lo))


def run_pair(pair,y,w,t,test):
    m = Problem(pair,y,w,t)
    path = train(m)
    forecasts = path.apply(test)
    forecasts["common"] = clipped(pair,y,w,test)
    return forecasts,path


def fit(root,tag,stage,ctx,t,r,ctrl,dest):
    three = stage.startswith("three-")
    scale = stage.removeprefix("three-")
    scale = "archive" if scale=="prefix" else scale
    roles,uid = assignments(root,tag,ctx,t,scale)
    y = ctx["y"]
    seen = np.zeros(len(y),int)
    out,fit_rows,queries = {},[],[]
    local = root/tag/("field_"+stage)
    local.mkdir(parents=True,exist_ok=True)
    for role in roles:
        ix,te,k = role.panel,role.test,role.testfold
        if ((ctx["fold"][te]!=k).any() or np.intersect1d(ctx["seq"][ix],ctx["seq"][te]).size):
            raise ValueError("Sequence leakage or fold mismatch")
        if three:
            cal,test = triplet(root,tag,scale,role)
        else:
            cal,test = bank_data(root,tag,role,scale,r,ctrl["eqdgr"],uid)
        (pc,_,rc,ec),(pt,rt,et) = cal,test
        np.testing.assert_array_equal(pool_reference(pt,tag),ctrl["pool"][te])
        p = pool_reference(pc,tag).astype(float)
        h = ctrl["pool"][te].astype(float)
        np.add.at(seen,te,1)
        tables = {}
        for family,ac,at in (("expert",ec,et),("free",rc,rt)):
            for j,d in enumerate(DURATIONS):
                key = dict(catalogue=tag,stage=stage,fold=k,bank=family,seconds=d)
                c = np.column_stack([p[:,j],ac[:,j]])
                z = np.column_stack([h[:,j],at[:,j]])
                values,policy = run_pair(c,y[ix],role.weights,t,z)
                fit_rows.append(dict(**key,n=len(ix),n_high=int((y[ix]>=t).sum()),
                                 constant=policy.alpha,**policy.stats))
                queries.extend(dict(**key,**v) for v in policy.log)
                for name,forecast in values.items():
                    method = ("P77" if family=="expert" else "P77_free")
                    if name!="field":
                        method += "_"+name
                    if method not in out:
                        out[method] = np.full((len(y),3),np.nan)
                    out[method][te,j] = forecast
                tables[f"{family}_{d}"] = policy.table
                print(tag,stage,k,family,d,policy.stats["queries"],policy.stats["gap"],flush=True)
        save(local,f"tables{k}",**tables)
        del cal,test,pc,pt
    if (seen!=1).any() or any(not np.isfinite(q).all() for q in out.values()):
        raise ValueError("Incomplete evaluation rows")
    save(local,"predictions",mix=r,**out)
    for name,rows in (("design",fit_rows),("queries",queries)):
        pd.DataFrame(rows).to_csv(dest/f"{tag}_{name}.csv",index=False,float_format="%.16g")
    return out


def score(tag,stage,ctx,r,ctrl,out,dest):
    ids = ("P77","P77_free")
    three = stage.startswith("three-")
    prior = "P69" if three else "P58"
    refs = dict(mix=r,pool=ctrl["pool"],eqdgr=ctrl["eqdgr"])
    refs[prior] = ctrl[prior]
    if "free15" in ctrl:
        refs["free15"] = ctrl["free15"]
    summary,ledger = [],[]
    y,high = ctx["y"],ctx["high"]
    for name,x in out.items():
        for j,d in enumerate(DURATIONS):
            row = dict(catalogue=tag,stage=stage,models=3 if three else 15,method=name,seconds=d)
            if name in ids:
                line = record(tag,name,d,x[:,j],r[:,j],ctx)
                line.update(stage=stage,historical="prefix" in stage,models=row["models"])
                ledger.append(line)
            error = np.abs(x[:,j]-y)
            for ref,base in refs.items():
                delta = error-np.abs(base[:,j]-y)
                a,b = float(delta.mean()),float(delta[high].mean())
                summary.append(dict(**row,reference=ref,d_MAE=a,d_tail=b,
                                    point_pass=a<=0. and b<0.,harmed=int((delta[high]>0.).sum())))
    paired = pd.DataFrame(comparisons(tag,ctx,{**refs,**out},list(ids),list(refs)))
    paired.insert(1,"stage",stage)
    small = pd.DataFrame(summary)
    for name,df in (("paired",paired),("ledger",pd.DataFrame(ledger)),("controls",small)):
        df.to_csv(dest/f"{tag}_{name}.csv",index=False,float_format="%.16g")
    print(small.query("method=='P77'").to_string(index=False),flush=True)


def run(root,dest,tag,stage):
    t = CUTOFF[tag]
    ctx = context(tag,root)
    r,controls,_ = inputs(root,tag,t,stage)
    folder = dest/stage
    folder.mkdir(parents=True,exist_ok=True)
    out = fit(root,tag,stage,ctx,t,r,controls,folder)
    score(tag,stage,ctx,r,controls,out,folder)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=(*THRESHOLDS,"ceed_local"))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results/field"))
    p.add_argument("--stage",choices=STAGES,required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(a.root,a.dest,tag,a.stage)
