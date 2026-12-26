"""P87. Measure the minimum number of probability forecasts for held decisions."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from experiments.decision import CUTOFF
from experiments.law_audit import panel,prices
from experiments.law_groups import Counter
from experiments.progress_audit import endpoints
from experiments.prox_audit import calibrated
from experiments.replay import THRESHOLDS
from experiments.time_audit import STAGES


def run(tag,stage,root,original,source,dest):
    start = time.monotonic()
    baseline = pd.read_csv(source/stage/f"{tag}_counts.csv")
    truth = baseline[(baseline.side=="held")&(baseline.catalogue==tag)&(baseline.stage==stage)]
    select = truth.set_index(["fold","seconds","tolerance"],verify_integrity=True)
    query = prices(CUTOFF[tag])
    cache = Counter(query)
    ctx,refs,bank = endpoints(root,tag,stage)
    done = np.zeros_like(refs["mix"],dtype=np.int8)
    counts = []
    for role,j,d,_,_,cal in calibrated(root,original,tag,stage,ctx,refs):
        te,ix,k = role.test,role.panel,role.testfold
        held = bank["anchor"][te,j],bank["tilt"][te,j]
        acts = panel(cal[:2],held,ctx["y"][ix],role.weights,query)[1][:,0]
        m = cache.evaluate(acts)
        done[te,j] += 1
        for col,tol in enumerate(("exact","point01")):
            o = select.loc[k,d,tol]
            high = ctx["high"][te]
            rejected = m[:,col]!=1
            if (int(o.rows)!=len(te) or int(o.queries)!=len(query)
                    or int(o.rejected)!=rejected.sum()
                    or int(o.high_rejected)!=(rejected&high).sum()):
                raise ArithmeticError("Single-distribution counts differ from P86")
            for num in np.unique(m[:,col]):
                take = m[:,col]==num
                counts.append(dict(catalogue=tag,stage=stage,seconds=d,fold=k,tolerance=tol,
                                   distributions=num,records=take.sum(),high=(take&high).sum()))
        print(tag,stage,k,d,len(cache.seen),round(time.monotonic()-start,2),flush=True)
    if not (done==1).all():
        raise ValueError("Missing held decisions")
    data = pd.DataFrame(counts)
    (dest/stage).mkdir(exist_ok=True,parents=True)
    data.to_csv(dest/stage/f"{tag}_size.csv",index=False)
    print(data.groupby(["tolerance","distributions"])[["records","high"]].sum().to_string())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=(*THRESHOLDS,"ceed_local"))
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--original",type=Path,default=Path("results"))
    p.add_argument("--source",type=Path,default=Path("results/law"))
    p.add_argument("--dest",type=Path,default=Path("results/law_size"))
    p.add_argument("--stage",choices=STAGES,required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for name in a.tags:
            run(name,a.stage,a.root,a.original,a.source,a.dest)
