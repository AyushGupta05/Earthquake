"""P64. Compare orders on identical sets of supported decisions."""
import argparse
import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.decision import CUTOFF
from experiments.gate_layers import Circuit
from experiments.gate_schedule import exhaustive
from experiments.ledger import context,record
from experiments.ordered_pool import Audit,choose,compare,readout,sources
from experiments.price_audit import calibration
from experiments.price_core import Market
from experiments.replay import DURATIONS
from experiments.station_policy import filename


def learn(folder,ctx,t,prefix,k,meta,policies):
    a,b,r,t,w,y,h = calibration(folder/"prices",prefix,ctx,t,k)
    x = sources(a,b,r,t,"open",False)
    m = Market(h,t,y,w)
    weights,edge = np.asarray(meta["weights"],float),np.asarray(meta["edge"],float)
    raw = np.einsum("nk,dk->nd",x,weights,optimize=False)
    costs,baseline = m.costs(raw),m.costs(x)
    env = SimpleNamespace(edge=edge)
    holder = SimpleNamespace(prior=m.prior,cutoff=t,envelope=env)
    risk = Audit(holder)
    circuits,fit,logs = {},{},[]
    for label in policies:
        z = Circuit(m,raw,edge,label)
        if label=="gap":
            np.testing.assert_array_equal(z.weights,meta["gates"]["binary"])
        np.testing.assert_allclose(z.calibration[:64],z.parallel(raw[:64]),rtol=0.,atol=1.e-11)
        out = m.costs(z.calibration)
        report = compare(out,costs,baseline,edge)
        if report["max_excess"]>1.e-8:
            raise ArithmeticError("A supported price lost on the design law")
        d = z.d
        logs.append(dict(policy=label,columns=d,depth=len(z.blocks),width=max(map(len,z.blocks),default=0),
                    comparisons=d*(d-1)//2,used=(z.counts>0).sum(),ones=z.weights.sum(),
                    crossing_per_row=z.counts.sum()/len(x),**report))
        fit[label] = choose(out,baseline[:,0],True)
        if label=="gap":
            np.testing.assert_allclose(fit[label],meta["select"]["P36_binary_mean"][1],atol=1.e-9,rtol=0.)
        circuits[label] = z
    return weights,circuits,fit,risk,logs


def run(tag,root,dest,depth=False):
    ctx = context(tag,root)
    folder = root/tag
    t = CUTOFF[tag]
    design,test = [],[]
    with np.load(folder/"uncross.npz") as z:
        r,saved = z["mix"],z["P36_binary_mean"]
    policies = ("gap","optimal") if depth else ("gap","split","xor")
    name = "depth" if depth else "schedule"
    points = {label:np.full(r.shape,np.nan) for label in policies}
    for k in range(5):
        with gzip.open(filename(dest,tag,k),"rt",encoding="utf-8") as f:
            meta = json.load(f)
        ids = np.flatnonzero(ctx["fold"]==k)
        for j,d in enumerate(DURATIONS):
            prefix = f"f{k}_s{d}"
            key = dict(catalogue=tag,fold=k,seconds=d)
            weights,circuits,fit,risk,logs = learn(folder,ctx,t,prefix,k,meta["seconds"][str(d)],policies)
            design.extend(dict(**key,**v) for v in logs)
            with np.load(folder/"prices"/(prefix+"_archive.npz")) as z:
                np.testing.assert_array_equal(z["ix"],ids)
                np.testing.assert_array_equal(z["r"],r[ids,j])
                a,b = z["first"],z["raw"]
            for start in range(0,len(ids),8192):
                sl = slice(start,start+8192)
                rows = ids[sl]
                x = sources(a[sl],b[sl],r[rows,j],t,"open",False)
                raw = np.einsum("nk,dk->nd",x,weights,optimize=False)
                moves = {name:op.predict(raw) for name,op in circuits.items()}
                risk.add(dict(experts=x,raw=raw,**moves),ctx["y"][rows])
                for label,values in moves.items():
                    points[label][rows,j] = readout(values,r[rows,j],fit[label])
            np.testing.assert_allclose(points["gap"][ids,j],saved[ids,j],rtol=0.,atol=1.e-9)
            test.extend(dict(**key,**v) for v in risk.results())
            print(tag,name,k,d,flush=True)
    for x,label in ((design,"design"),(test,"test")):
        pd.DataFrame(x).to_csv(dest/f"{name}_{tag}_{label}.csv",index=False)
    result = []
    for label,x in points.items():
        if not np.isfinite(x).all():
            raise ValueError("Missing schedule")
        for j,d in enumerate(DURATIONS):
            item = record(tag,("P65_" if depth else "P64_")+label,d,x[:,j],r[:,j],ctx)
            delta = abs(x[:,j]-saved[:,j])
            result.append(dict(**item,changed_vs_gap=(delta>1.e-8).sum(),max_move_vs_gap=delta.max()))
    pd.DataFrame(result).to_csv(dest/f"ledger_{tag}_{name}.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(CUTOFF))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--depth",action="store_true")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        for n in range(1,5):
            print(n,exhaustive(n))
        for tag in args.tags:
            run(tag,args.root,args.dest,args.depth)
