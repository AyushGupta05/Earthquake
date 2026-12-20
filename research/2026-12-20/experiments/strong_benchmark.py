"""P38. Collect scalar comparisons, keeping tied inputs and reusable predictions aligned."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.ird_fit import selected,signature
from experiments.ird_score import aggregate,summarize
from experiments.ird_split import REPEATS,read,split,indices
from experiments.strong_controls import refits,calibrate


def counts(x,y,name):
    """Reconstruct calibration membership from the immutable tied-input split."""
    rows=[]
    for seed in REPEATS:
        folds,_=split(x,seed)
        for k in range(5):
            tr,va,te=indices(folds,k)
            lo,hi=float(y[tr].min()),float(y[tr].max())
            scale=(hi-lo)/10.
            for label,sign in (("high",1),("low",-1)):
                a=lo if sign==1 else -hi
                cut=float(np.quantile(sign*y[tr],.95))
                high=(4.+(sign*y[va]-a)/scale >= 4.+(cut-a)/scale)
                rows.append(dict(dataset=name,direction=label,seed=seed,fold=k,
                    n_training=len(tr),n_cal=len(va),n_high_cal=int(high.sum()),
                    empty_cal=not high.any(),n_test=len(te),n_high_test=int((sign*y[te]>=cut).sum()),
                    threshold=sign*cut,rounding=int((high!=(sign*y[va]>=cut)).sum())))
    return rows


def run(row,root):
    frame=read(root,row.dataset)
    x,y=frame.iloc[:,1:].to_numpy("f4"),frame.iloc[:,0].to_numpy(float)
    data={"high":[],"low":[]}
    for seed in REPEATS:
        folds,_=split(x,seed)
        for k in range(5):
            tr,va,te=indices(folds,k)
            with np.load(root/"forecasts"/row.dataset/f"r{seed}_f{k}.npz") as z:
                if z["digest"].item()!=signature(x,y,tr,va,te,seed,k):
                    raise ValueError("Mismatched base forecasts")
                lo,hi=float(z["low"]),float(z["high"])
                inputs=[z[v] for v in ("reference","pool","homogeneous")]
            if lo!=y[tr].min() or hi!=y[tr].max() or lo>=hi:
                raise ValueError("Invalid base range")
            cuts={j:float(np.quantile(j*y[tr],.95)) for j in (1,-1)}
            stronger=refits(x,y,np.sort(np.r_[tr,va]),te,seed,k,cuts)
            scale=(hi-lo)/10.
            for label,sign in (("high",1),("low",-1)):
                a=lo if sign==1 else -hi
                t=4.+(cuts[sign]-a)/scale
                targets=4.+(sign*y[va]-a)/scale
                points=calibrate(x,targets,va,te,*[v[:,::sign] for v in inputs],t)
                actions={key:sign*(a+scale*(v-4.)) for key,v in points.items()}
                actions.update(stronger[sign])
                data[label].append(pd.DataFrame(actions).assign(id=te,y=y[te],sign=sign,
                        seed=seed,fold=k,cut=cuts[sign],tail=sign*y[te]>=cuts[sign]))
            print(row.dataset,seed,k,flush=True)
    rows=[]
    for direction,parts in data.items():
        panel=pd.concat(parts,ignore_index=True)
        if len(panel)!=len(y)*len(REPEATS) or panel.duplicated(["seed","id"]).any():
            raise ArithmeticError("Missing or duplicated predictions")
        rows.extend(aggregate(panel,row.dataset,row.family,direction))
    scores=pd.DataFrame(rows)
    prior=pd.read_csv(root/"scores"/(row.dataset+".csv"))
    names=["reference","pool"]
    def anchors(z):
        return z[z.method.isin(names)].sort_values(["method","direction"])
    for field in ("MAE","tail_MAE","n","n_tail"):
        np.testing.assert_allclose(anchors(prior)[field],anchors(scores)[field],
                                   rtol=1.e-8,atol=1.e-12,equal_nan=True)
    return scores


def complete(root,dest,only=None,counts_only=False):
    path=root/"strong"
    path.mkdir(exist_ok=True)
    tasks=list(selected(root))
    if only and set(only)-{q.dataset for q in tasks}:
        raise ValueError("Unknown task")
    audit=[]
    for row in tasks:
        frame=read(root,row.dataset)
        audit.extend(counts(frame.iloc[:,1:].to_numpy("f4"),frame.iloc[:,0].to_numpy(float),
                            row.dataset))
    pd.DataFrame(audit).to_csv(dest/"ird_strong_counts.csv",index=False)
    if counts_only:
        return
    for row in tasks:
        if only and row.dataset not in only:
            continue
        scores=run(row,root)
        scores.to_csv(path/(row.dataset+".csv"),index=False)
    files=[path/(row.dataset+".csv") for row in tasks]
    if not all(p.is_file() for p in files):
        if only:
            return
        raise ArithmeticError("Missing task results")
    table=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    table.to_csv(dest/"ird_strong.csv",index=False)
    overview=summarize(table)
    overview.to_csv(dest/"ird_strong_overview.csv",index=False)
    print(overview.round(4).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(".cache/ird"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--only",nargs="+")
    p.add_argument("--counts-only",action="store_true")
    arg=p.parse_args()
    with threadpool_limits(limits=1):
        complete(arg.root,arg.dest,arg.only,arg.counts_only)
