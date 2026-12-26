"""P25 on the external calibration benchmark, with no later-time teacher."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.ird_fit import selected
from experiments.ird_probe import run
from experiments.ird_score import summarize
from experiments.projection import UniformBins
from experiments.signs import features
from experiments.student import learn
from experiments.transfer import LOW


def predict(xc,yc,xt,ref_c,ref_t,pool_c,pool_t,t):
    fc,ft = UniformBins(ref_c,LOW),UniformBins(ref_t,LOW)
    hc,ht = UniformBins(pool_c,LOW),UniformBins(pool_t,LOW)
    r,b = fc.quantile(.5),ft.quantile(.5)
    def mat(f,r,x):
        return np.column_stack((features(f,r,t)[0],x))
    _,group = np.unique(xc,axis=0,return_inverse=True)
    policy,_ = learn(fc,r,t,mat(fc,r,xc),hc,mat(hc,r,xc),yc,np.ones(len(r)),group,
             alert=False,keys=("P25","P25_hard","P25_pool","P25_raw"))
    return dict(reference=b,**policy.predict(ft,b,mat(ft,b,xt),ht,mat(ht,b,xt)))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(".cache/ird"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a = p.parse_args()
    folder = a.root/"student"
    folder.mkdir(exist_ok=True)
    frames = []
    with threadpool_limits(limits=1):
        for row in selected(a.root):
            table = run(row,a.root,predict,allow_decrease=True,allow_flips=True)
            if (table[table.method.str.contains("_up")].harms.sum() or
                    table[table.method.str.contains("_up|_two")].flips.sum()):
                raise ArithmeticError("Protection failure")
            table.to_csv(folder/(row.dataset+".csv"),index=False)
            frames.append(table)
            print("Student",row.dataset,flush=True)
    results = pd.concat(frames,ignore_index=True)
    results.to_csv(a.dest/"ird_student.csv",index=False)
    summary = summarize(results)
    summary.to_csv(a.dest/"ird_student_overview.csv",index=False)
    print(summary.round(4).to_string(index=False))
