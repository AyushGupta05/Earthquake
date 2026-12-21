"""P85. Separate geometric evidence from predictive comparisons."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.decision import CUTOFF
from experiments.price_witness import PAIRS,PRICES,EPS,opportunities,estimate
from experiments.progress_audit import endpoints
from experiments.prox_audit import calibrated
from experiments.replay import THRESHOLDS
from experiments.time_audit import STAGES


def counts(data):
    fields = {}
    for name,v in zip(("least","envelope","possible"),data):
        fields[name] = (v>EPS).sum()
        fields[name+"_01"] = (v>.01).sum()
        fields[name+"_max"] = v.max()
        fields[name+"_sum"] = v.sum()
    return dict(rows=len(data[0]),**fields)


def compare(y,t,ref,x):
    high = y>=t
    if not high.any():
        raise ValueError("No high labels in the pooled comparison")
    e = abs(y-x)
    for name,r in ref.items():
        cost = abs(y-r)
        a,b = (e-cost).mean(),(e-cost)[high].mean()
        yield dict(reference=name,MAE=e.mean(),tail_MAE=e[high].mean(),
                   d_MAE=a,d_tail=b,point_pass=a<=0. and b<0.,
                   harmed=np.sum(e[high]>cost[high]+EPS))


def run(tag,stage,root,original,dest,pairs):
    start = time.monotonic()
    ctx,refs,bank = endpoints(root,tag,stage)
    t = CUTOFF[tag]
    name = "P69" if stage.startswith("three-") else "P58"
    folder = dest/stage
    folder.mkdir(parents=True,exist_ok=True)
    for pair in pairs:
        records,design,scores = [],[],[]
        base = dict(catalogue=tag,stage=stage,pair=pair)
        output = {}
        seen = np.zeros_like(refs["mix"],dtype=np.int8)
        for role,j,d,g,_,cal in calibrated(root,original,tag,stage,ctx,refs,True):
            ix,te,k = role.panel,role.test,role.testfold
            a,tilt,eq,test_eq = cal
            panel = (a,dict(tilt=tilt,full=a+g*(tilt-a),eqdgr=eq)[pair])
            held = (bank["anchor"][te,j],test_eq if pair=="eqdgr" else bank[pair][te,j])
            y,w = ctx["y"][ix],role.weights
            seen[te,j] += 1
            info = dict(**base,seconds=d,fold=k)
            def collect(price,data):
                if price not in output:
                    output[price] = np.full_like(refs["mix"],np.nan,dtype=float)
                output[price][te,j] = data[1][0]
                weighted = w*np.where(y>=t,price,1.)
                left = np.sum(weighted*abs(y-data[0][0]))
                right = np.sum(weighted*abs(y-data[0][1]))
                design.append(dict(**info,price=price,loss=left/weighted.sum(),
                                   gap=abs(left-right)/weighted.sum()))
                if design[-1]["gap"]>1.e-8:
                    raise ArithmeticError("Extremal fits disagree in risk")
            collect(1.,estimate(panel,held,y,w,t,1.))
            for level,middle,last,stats in opportunities(panel,held,t,y,w):
                _,p,q = PRICES[level]
                collect(p,middle)
                collect(q,last)
                for side,fields in zip(("calibration","held"),stats):
                    records.append(dict(**info,family=level,side=side,**counts(fields)))
            print(tag,stage,pair,k,d,round(time.monotonic()-start,2),flush=True)
        if not (seen==1).all() or not all(np.isfinite(v).all() for v in output.values()):
            raise ValueError("Missing outer predictions")
        for j,d in enumerate((1,3,5)):
            choices = {key:refs[key][:,j] for key in ("mix","pool",name,"eqdgr")}
            for price,v in sorted(output.items()):
                for row in compare(ctx["y"],t,choices,v[:,j]):
                    scores.append(dict(**base,price=price,seconds=d,**row))
        for stem,rows in (("counts",records),("design",design),("scores",scores)):
            pd.DataFrame(rows).to_csv(folder/f"{tag}_{pair}_{stem}.csv",index=False)
        print(pd.DataFrame(records).groupby(["family","side"])[
              ["least","envelope","possible"]].sum().to_string(),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=(*THRESHOLDS,"ceed_local"))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--original",type=Path,default=Path("results"))
    p.add_argument("--dest",type=Path,default=Path("results/witness"))
    p.add_argument("--stage",choices=STAGES,required=True)
    p.add_argument("--pairs",nargs="+",choices=PAIRS,default=PAIRS)
    args = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for tag in args.tags:
            run(tag,args.stage,args.root,args.original,args.dest,args.pairs)
