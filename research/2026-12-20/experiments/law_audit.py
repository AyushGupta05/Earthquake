"""P86. Can one law implement the complete P85 price menu, allowing ties?"""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.decision import CUTOFF
from experiments.menu_law import EPS,Cache
from experiments.price_witness import estimate
from experiments.progress_audit import endpoints
from experiments.prox_audit import calibrated
from experiments.replay import THRESHOLDS
from experiments.time_audit import STAGES


def prices(t):
    p = [(t,a) for a in (1.,2.,5.,7.,18.)]
    p.extend((s,a) for s in np.arange(1.,t,.5) for a in (1.5,2.))
    return np.array(p)


def panel(panel,held,y,w,queries):
    if len(y)!=len(w) or not len(y) or not len(held[0]):
        raise ValueError("Missing panel or score cases")
    out = [np.empty((len(v[0]),2,len(queries)),float) for v in (panel,held)]
    for k,(s,a) in enumerate(queries):
        for x,z in zip(out,estimate(panel,held,y,w,s,a)):
            x[:,:,k] = np.column_stack(z)
    return out


def run(tag,stage,root,original,dest):
    start = time.monotonic()
    t = CUTOFF[tag]
    ctx,refs,bank = endpoints(root,tag,stage)
    queries = prices(t)
    cache = Cache(queries)
    folder = dest/stage
    folder.mkdir(parents=True,exist_ok=True)
    records = []
    seen = np.zeros(refs["mix"].shape,dtype=np.int8)
    for role,j,d,_,_,cal in calibrated(root,original,tag,stage,ctx,refs):
        ix,te,k = role.panel,role.test,role.testfold
        held = bank["anchor"][te,j],bank["tilt"][te,j]
        seen[te,j] += 1
        data = panel(cal[:2],held,ctx["y"][ix],role.weights,queries)
        info = dict(catalogue=tag,stage=stage,fold=k,seconds=d,queries=len(queries))
        for side,z,ids in zip(("calibration","held"),data,(ix,te)):
            m = cache.audit(z[:,0],z[:,1])
            # Outcomes are used only after all feasibility decisions.
            high = ctx["y"][ids]>=t
            for kind,val in m.items():
                rejected = val< -EPS
                positive = val>EPS
                tied = ~(rejected|positive)
                records.append(dict(**info,side=side,tolerance=kind,rows=len(val),
                     high=high.sum(),rejected=rejected.sum(),strict=positive.sum(),
                     ambiguous=tied.sum(),high_rejected=(rejected&high).sum(),
                     min_margin=val.min(),median_margin=np.median(val),
                     sum_shortfall=np.maximum(-val,0.).sum()))
        print(tag,stage,k,d,"patterns",len(cache.margin),"elapsed",round(time.monotonic()-start,2),
              flush=True)
    if not (seen==1).all():
        raise ValueError("Missing or repeated prediction")
    checks = [dict(catalogue=tag,stage=stage,tolerance=kind,status=status,
                   reduced=result,direct=direct,difference=abs(result-direct),
                   rank_codes=" ".join(str(i) for i in bytes.fromhex(order)),
                   distinct=len(cache.margin))
              for (kind,status),(result,direct,order) in cache.checks.items()]
    pd.DataFrame(checks).to_csv(folder/f"{tag}_checks.csv",index=False)
    frame = pd.DataFrame(records)
    frame.to_csv(folder/f"{tag}_counts.csv",index=False)
    print(frame.groupby(["side","tolerance"])[["rows","rejected","ambiguous","strict"]].
          sum().to_string(),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=(*THRESHOLDS,"ceed_local"))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--original",type=Path,default=Path("results"))
    p.add_argument("--dest",type=Path,default=Path("results/law"))
    p.add_argument("--stage",choices=STAGES,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for name in args.tags:
            run(name,args.stage,args.root,args.original,args.dest)
