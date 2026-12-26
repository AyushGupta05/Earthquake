"""P63 partial replication on Italy. Never split a sequence to fit a calibration model."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.compact import Compact, keys, train, write
from experiments.compact_split import score
from experiments.coverage_audit import load,study_sample
from experiments.decision import CUTOFF
from experiments.ledger import context
from experiments.peer import motion
from experiments.replay import DURATIONS
from experiments.screen import read
from experiments.signs import group_partition
from experiments.stops_audit import pool_estimate
from experiments.training_panel import stratify


def partitions(fold,seq):
    if (np.unique(np.column_stack((seq,fold)),axis=0).shape[0]!=len(np.unique(seq))
            or not np.array_equal(np.unique(fold),np.arange(5))):
        raise ValueError("Check sequence grouping")
    out = np.full(len(fold),-1,int)
    for k in range(5):
        ids = np.flatnonzero(fold==k)
        if len(np.unique(seq[ids]))<5:
            # With at most four sequences the largest group leaves fewer than three.
            continue
        out[ids] = group_partition(fold[ids],seq[ids])
    return out


def run(root,dest):
    tag = "instance"
    t = CUTOFF[tag]
    folder = root/tag
    cache = folder/"held_compact"
    cache.mkdir(exist_ok=True)
    ctx = context(tag,root)
    y,fold,seq,ev = (ctx[k] for k in ("y","fold","seq","ev"))
    part = partitions(fold,seq)
    high = y>=t
    spec,station = study_sample(tag,root,ctx)
    u,_ = motion(folder,len(y))
    with np.load(folder/"meta.npz") as z:
        site = keys(ctx["station"],z["family"])
    heads = read(folder)
    data = {s:load(tag,root,s,station,len(y),spec) for s in ("archive","prefix")}
    pool = {s:pool_estimate(tag,folder,s,t) for s in data}
    out = {s:dict(mix=a[1],P63_pool=pool[s].copy(),P63_mix=a[1].copy()) for s,a in data.items()}
    logs = []
    for k in range(5):
        for j in np.unique(part[fold==k]):
            row = dict(catalogue=tag,fold=k,part=j,supported=j>=0)
            test = np.flatnonzero((fold==k)&(part==j))
            cal = np.flatnonzero((fold==k)&(part!=j))
            subset = np.empty(0,int)
            if j>=0:
                subset,w = stratify(cal,y[cal],t,24000,86000+3*k+j)
                if (not np.isclose(len(cal),w.sum()) or
                        np.intersect1d(seq[subset],seq[test]).size or (fold[subset]!=k).any()):
                    raise ValueError("Invalid split")
                sample = {name:p[subset] for name,p in heads.items()}
                par = train(tag,k,sample,y[subset],w,seq[subset],ev[subset],site[subset],
                            station[subset],spec[subset],u[subset])
                path = cache/f"f{k}_p{j}.json.gz"
                write(path,par)
                model = Compact(path,tag,k,True)
                row["g"] = model.g
                for s,(get,r,z) in data.items():
                    for col,d in enumerate(DURATIONS):
                        for start in range(0,len(test),8192):
                            ix = test[start:start+8192]
                            a = model.pooled(get(ix,col),r[ix,col],d,station[ix],z[ix,col],
                                             u[ix,col],site[ix])["P58"]
                            out[s]["P63_mix"][ix,col] = out[s]["P63_pool"][ix,col] = a
            for name,ids in (("test",test),("calibration",cal),("panel",subset)):
                row[name] = len(ids)
                row[name+"_high"] = high[ids].sum()
                row[name+"_seq"] = len(np.unique(seq[ids]))
            print("instance",k,j,len(test),len(cal),flush=True)
            logs.append(row)
    pd.DataFrame(logs).to_csv(dest/"calonly_instance_roles.csv",index=False)
    metrics = []
    for s,a in out.items():
        ok = part>=0
        np.testing.assert_array_equal(a["P63_pool"][ok],a["P63_mix"][ok])
        np.testing.assert_array_equal(a["P63_pool"][~ok],pool[s][~ok])
        np.testing.assert_array_equal(a["P63_mix"][~ok],a["mix"][~ok])
        score(tag,folder,dest,ctx,s,a)
        name = "actions" if s=="archive" else "check_prefix_extended"
        with np.load(folder/(name+".npz")) as z:
            eq = z["eqdgr"]
        for key,r in dict(mix=a["mix"],pool=pool[s],eqdgr=eq).items():
            for col,d in enumerate(DURATIONS):
                delta = abs(y-a["P63_pool"][:,col])-abs(y-r[:,col])
                metrics.append(dict(stage=s,reference=key,seconds=d,n=ok.sum(),
                               high=(high&ok).sum(),seq_high=len(np.unique(seq[high&ok])),
                               overall=delta[ok].mean(),tail=delta[high&ok].mean()))
    pd.DataFrame(metrics).to_csv(dest/"calonly_instance_supported.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(a.root,a.dest)
