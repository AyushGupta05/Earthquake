"""P36 on sequence-held-out waveforms. Only the ordering operator changes from P24."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.cost_audit import score
from experiments.decision import CUTOFF
from experiments.ledger import context
from experiments.price_audit import assess,calibration
from experiments.replay import DURATIONS
from experiments.uncross_plan import train


def run(tag,root,dest,stages):
    if not stages or len(set(stages))!=len(stages) or "archive" not in stages:
        raise ValueError("Include the archived forecasts and distinct input conditions")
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
        for j,sec in enumerate(DURATIONS):
            key = dict(catalogue=tag,fold=k,seconds=sec)
            prefix = f"f{k}_s{sec}"
            design = calibration(cache,prefix,ctx,t,k)
            policy,report,checks = train(*design)
            logs.extend(dict(**key,**row) for row in report)
            in_sample.extend(dict(**key,**row) for row in checks)
            print(tag,"uncross",k,sec,report[0]["vertices"],report[0]["maximum"],flush=True)
            for stage,out in results.items():
                if j<out["mix"].shape[1]:
                    observations = assess({"open":policy},cache,prefix,stage,out,y,ids,j,t)
                    test.extend(dict(**key,**row) for row in observations)
    for table,key in ((logs,"certificates"),(in_sample,"design"),(test,"test")):
        pd.DataFrame(table).to_csv(dest/f"uncross_{tag}_{key}.csv",index=False)
    for stage,values in results.items():
        suffix = "" if stage=="archive" else "_"+stage
        with np.load(folder/f"price24{suffix}.npz") as z:
            np.testing.assert_allclose(values["P36_raw"],z["P24_raw"],atol=1.e-8,rtol=1.e-9)
        score(tag,ctx,values,stage,folder,dest,"uncross","P36_up","P36_two")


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
