"""Replay one query per waveform in each alternative P30 policy."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.cost_audit import save
from experiments.coverage_audit import study_sample
from experiments.decision import CUTOFF
from experiments.directional import load
from experiments.head_panel import read_heads
from experiments.ledger import context,record
from experiments.replay import DURATIONS,median
from experiments.routing import train,WIDTH,lock_family
from experiments.screen import read,HEADS


def check_apply(model,name,z,st,u,access):
    called = np.full(len(z),-1)
    def one(key,take):
        if (len(np.unique(take))!=len(take) or (called[take]!=-1).any()
                or take.min()<0 or take.max()>=len(z)):
            raise ArithmeticError("Query budget violation")
        called[take] = HEADS.index(key)
        return access(key,take)
    result,selected = model.predict(name,z,st,u,one)
    np.testing.assert_array_equal(selected,called)
    if name=="P30_mix" and called.any():
        raise ArithmeticError("Locked mixture did not use the mixture")
    return result,np.bincount(called,minlength=len(HEADS))


def run(tag,root,dest):
    ctx = context(tag,root)
    src = tag.split("_")[0]
    y,seq,fold = (ctx[k] for k in ("y","seq","fold"))
    t = CUTOFF[tag]
    z,st = study_sample(tag,root,ctx)
    u = load(root/src,len(y))
    folder = root/tag
    heads = read(folder)
    ref = median(heads["mix"]).astype(float)
    points = {"mix":ref}
    logs,routes = [],[]
    for k in range(5):
        bank,tr,w = read_heads(folder,k,tag.endswith("_local"))
        te = np.flatnonzero(fold==k)
        if np.intersect1d(seq[tr],seq[te]).size:
            raise ValueError("Routing leakage")
        models,details = [],[]
        for j,d in enumerate(DURATIONS):
            p = {name:v[:,j] for name,v in bank.items()}
            model,rec = train(p,t,z[tr,j],st[tr],u[tr,j],y[tr],w,seq[tr])
            models.append(model)
            details.append(rec)
            print(tag,"fitted",k,d,flush=True)
        shared = lock_family(models)
        fold_family = set()
        for j,d in enumerate(DURATIONS):
            key = dict(catalogue=tag,fold=k,seconds=d)
            model,rec = models[j],details[j]+[shared[j]]
            for name,gate in model.policies.items():
                if name not in points:
                    points[name] = np.full_like(ref,np.nan)
                for a,b in zip(gate.partition.labels,gate.choices):
                    routes.append(dict(**key,method=name,leaf=a,
                                   family=HEADS[b//WIDTH],readout=b%WIDTH))
            votes = {name:np.zeros(len(HEADS),int) for name in model.policies}
            for start in range(0,len(te),16384):
                take = te[start:start+16384]
                spec,station,shape = z[take,j],st[take],u[take,j]
                def access(head,rows):
                    return heads[head][take[rows],j]
                for name in model.policies:
                    value,count = check_apply(model,name,spec,station,shape,access)
                    points[name][take,j] = value
                    votes[name] += count
            for row in rec:
                counts = votes[row["method"]]
                if row["method"]=="P30_family":
                    fold_family.update(np.flatnonzero(counts))
                if (counts.sum()!=len(te) or len(fold_family)>1 or
                        (row["method"].startswith("P30_family") and (counts>0).sum()!=1)):
                    raise ArithmeticError("Noncompliant queries")
                logs.append(dict(**key,**row,n=len(te),**dict(zip(HEADS,counts))))
            print(tag,"routing",k,d,flush=True)
    scores = []
    for name,a in points.items():
        if name=="mix":
            continue
        if a.shape!=ref.shape or not np.isfinite(a).all():
            raise ArithmeticError("Missing decisions")
        for j,d in enumerate(DURATIONS):
            row = record(tag,name,d,a[:,j],ref[:,j],ctx)
            row["models"] = 3
            scores.append(row)
    save(folder,"routing",**points)
    pd.DataFrame(routes).to_csv(dest/f"routing_{tag}_routes.csv",index=False)
    pd.DataFrame(logs).to_csv(dest/f"routing_{tag}_fit.csv",index=False)
    table = pd.DataFrame(scores)
    table.to_csv(dest/f"ledger_{tag}_routing.csv",index=False,float_format="%.16g")
    print(tag,table.groupby("method").agg(passed=("point_pass","sum"),worst=("d_MAE","max"),
            mean=("pct_all","mean"),high=("pct_high","mean"),profiles=("profile_pass","sum"),
            cv=("band_pass","sum")).round(6).to_string(),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(tag,a.root,a.dest)
