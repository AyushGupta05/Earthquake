"""Fit P21 with independent calibration on all 28 external numeric datasets."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.ird_fit import selected
from experiments.ird_probe import run
from experiments.ird_score import summarize
from experiments.landmark import learn
from experiments.projection import UniformBins
from experiments.signs import features
from experiments.transfer import LOW


def predict(xc,yc,xt,ref_c,ref_t,pool_c,pool_t,t):
    r = UniformBins(ref_c,LOW).quantile(.5)
    b = UniformBins(ref_t,LOW).quantile(.5)
    fc,ft = UniformBins(pool_c,LOW),UniformBins(pool_t,LOW)
    w = np.ones(len(yc))
    cal = {"P15":np.column_stack((features(fc,r,t)[0],xc))}
    test = {"P15":np.column_stack((features(ft,b,t)[0],xt))}
    _,group = np.unique(xc,axis=0,return_inverse=True)
    model,policy,_ = learn(fc,r,t,cal,yc,w,group,alert=False)
    ht,_ = model.predict(ft,test)
    return dict(reference=b,**policy.predict(ft,ht,b,t,False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(".cache/ird"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--redo",action="store_true")
    a = p.parse_args()
    folder = a.root/"landmark"
    folder.mkdir(parents=True,exist_ok=True)
    frames = []
    with threadpool_limits(limits=1):
        for row in selected(a.root):
            path = folder/(row.dataset+".csv")
            if not path.exists() or a.redo:
                scores = run(row,a.root,predict,allow_decrease=True,allow_flips=True)
                if (scores[scores.method.str.startswith("P21_up")].harms.sum()
                        or scores[scores.method.str.startswith(("P21_up","P21_two"))].flips.sum()):
                    raise ArithmeticError("Numerical protection failure")
                scores.to_csv(path,index=False)
                print("Lattice",row.dataset,flush=True)
            frames.append(pd.read_csv(path))
    results = pd.concat(frames,ignore_index=True)
    results.to_csv(a.dest/"ird_landmark.csv",index=False)
    summary = summarize(results)
    summary.to_csv(a.dest/"ird_landmark_overview.csv",index=False)
    print(summary.query("method in ['P21','P21_up','P21_two','P21_lists']").round(5).to_string(index=False))
