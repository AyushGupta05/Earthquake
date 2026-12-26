"""P23 calibration and test on both directions, independent of the training forecasts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.cost_lists import learn_experts,learn
from experiments.ird_fit import selected
from experiments.ird_probe import run
from experiments.ird_score import summarize
from experiments.projection import UniformBins
from experiments.signs import features
from experiments.transfer import LOW


def predict(xc,yc,xt,ref_c,ref_t,pool_c,pool_t,t):
    fc,ft = UniformBins(pool_c,LOW),UniformBins(pool_t,LOW)
    r = UniformBins(ref_c,LOW).quantile(.5)
    b = UniformBins(ref_t,LOW).quantile(.5)
    cal = np.column_stack((features(fc,r,t)[0],xc))
    test = np.column_stack((features(ft,b,t)[0],xt))
    _,group = np.unique(xc,axis=0,return_inverse=True)
    w = np.ones(len(yc))
    trained,a,raw,h = learn_experts(fc,r,t,cal,yc,w,group,False)
    rule,_ = learn(a,raw,r,t,w,yc,h,False)
    left,right = trained.predict(ft,test,t)
    return dict(reference=b,**rule.predict(left,right,b,t,False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(".cache/ird"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a = p.parse_args()
    folder = a.root/"cost"
    folder.mkdir(exist_ok=True)
    frames = []
    with threadpool_limits(limits=1):
        for row in selected(a.root):
            table = run(row,a.root,predict,allow_decrease=True,allow_flips=True)
            if (table[table.method.str.startswith("P23_up")].harms.sum() or
                    table[table.method.str.startswith(("P23_up","P23_two"))].flips.sum()):
                raise ArithmeticError("Protection failure")
            frames.append(table)
            table.to_csv(folder/(row.dataset+".csv"),index=False)
            print("Cost",row.dataset,flush=True)
    results = pd.concat(frames,ignore_index=True)
    results.to_csv(a.dest/"ird_cost.csv",index=False)
    summary = summarize(results)
    summary.to_csv(a.dest/"ird_cost_overview.csv",index=False)
    print(summary.round(4).to_string(index=False))
