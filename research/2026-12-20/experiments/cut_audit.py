"""P68. Compare a clipped cut and the earlier binary gates on identical price menus."""
import argparse
from dataclasses import dataclass
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.cost_audit import score
from experiments.cut_gates import MarketCuts
from experiments.decision import CUTOFF
from experiments.gate_schedule import layers
from experiments.ledger import context
from experiments.ordered_pool import choose,compare,crossing,sources
from experiments.price_audit import assess,calibration
from experiments.price_core import Market
from experiments.replay import DURATIONS
from experiments.station_policy import filename
from experiments.uncross import Crossing
from experiments.uncross_plan import Plan


@dataclass
class Fixed:
    weights: np.ndarray
    edge: np.ndarray

    def values(self,x):
        return np.einsum("nk,dk->nd",x,self.weights,optimize=False)


def train(data,meta):
    a,b,r,t,w,y,h = data
    x = sources(a,b,r,t,"open",False)
    m = Market(h,t,y,w)
    env = Fixed(np.array(meta["weights"],float),np.array(meta["edge"],float))
    raw = env.values(x)
    original,bank = m.costs(raw),m.costs(x)
    reference = bank[:,0]
    logs,gates,rules = [],{},{}
    baseline = Crossing(t,np.array(meta["gates"]["binary"],float))
    for label,order,grid,method in (("binary","gap",(),"P36_binary"),
                 ("ternary","gap",(),"P68"),("parallel","optimal",(),"P68_parallel"),
                 ("fine","gap",np.arange(-.5,10.,.5),"P68_fine")):
        if label=="binary":
            op = baseline
            z = op.predict(raw)
            internal = 0
            alphabet = 4
        else:
            op = MarketCuts(m,raw,env.edge,order,grid)
            z = op.calibration
            np.testing.assert_array_equal(z[:128],op.portable().predict(raw[:128]))
            internal = int(np.count_nonzero((op.index>0)&(op.index<=len(op.grid))))
            alphabet = len(op.grid)+2
        out = m.costs(z)
        report = compare(out,original,bank,env.edge)
        if report["max_excess"]>1.e-8:
            raise ArithmeticError("Individual price risk increased in fitting")
        d = z.shape[1]
        logs.append(dict(policy=label,n=len(x),columns=d,depth=len(layers(d,order)),
                pairs=d*(d-1)//2,alphabet=alphabet,interior_cuts=internal,
                crossings=int(crossing(z).sum()),**report))
        gates[label] = op
        for suffix in ("","_mean"):
            rules[method+suffix] = label,choose(out,reference,suffix=="_mean")
    return Plan(t,m.prior,env,gates,rules),logs


def run(tag,root,dest,stages):
    if len(set(stages))!=len(stages) or "archive" not in stages:
        raise ValueError("Include the archive exactly once")
    ctx = context(tag,root)
    y,fold,t = ctx["y"],ctx["fold"],CUTOFF[tag]
    folder = root/tag
    cache = folder/"prices"
    results,design,test = {},[],[]
    for stage in stages:
        suffix = "" if stage=="archive" else "_"+stage
        with np.load(folder/f"uncross{suffix}.npz") as z:
            results[stage] = dict(mix=z["mix"])
    for k in range(5):
        with gzip.open(filename(dest,tag,k),"rt",encoding="utf-8") as f:
            data = json.load(f)
        ids = np.flatnonzero(fold==k)
        for j,d in enumerate(DURATIONS):
            key = dict(catalogue=tag,fold=k,seconds=d)
            prefix = f"f{k}_s{d}"
            model,logs = train(calibration(cache,prefix,ctx,t,k),data["seconds"][str(d)])
            design.extend(dict(**key,**v) for v in logs)
            for stage,out in results.items():
                if j<out["mix"].shape[1]:
                    observations = assess({"open":model},cache,prefix,stage,out,y,ids,j,t)
                    test.extend(dict(**key,**v) for v in observations)
            print(tag,k,d,"cuts",logs[1]["interior_cuts"],flush=True)
    for label,table in (("design",design),("test",test)):
        pd.DataFrame(table).to_csv(dest/f"cuts_{tag}_{label}.csv",index=False)
    changes = []
    for stage,values in results.items():
        suffix = "" if stage=="archive" else "_"+stage
        with np.load(folder/f"uncross{suffix}.npz") as z:
            for key in ("P36_binary","P36_binary_mean"):
                np.testing.assert_allclose(values[key],z[key],atol=1.e-9,rtol=0.)
        for name,q in values.items():
            if not name.startswith("P68"):
                continue
            other = values["P36_binary_mean" if name.endswith("_mean") else "P36_binary"]
            for j in range(q.shape[1]):
                high = y>=t
                delta = np.abs(q[:,j]-y)-np.abs(other[:,j]-y)
                move = np.abs(q[:,j]-other[:,j])
                changes.append(dict(catalogue=tag,stage=stage,method=name,seconds=DURATIONS[j],
                        n=len(y),changed=int((move>1.e-8).sum()),mean_change=delta.mean(),
                        high_change=delta[high].mean(),largest_move=move.max()))
        score(tag,ctx,values,stage,folder,dest,"cuts","P68_up","P68_two")
    pd.DataFrame(changes).to_csv(dest/f"cuts_{tag}_changes.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--stages",choices=("archive","prefix","trigger"),nargs="+",default=["archive"])
    args = p.parse_args()
    with threadpool_limits(limits=1):
        for tag in args.tags:
            run(tag,args.root,args.dest,args.stages)
