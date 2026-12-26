"""P18 and posterior recalibration controls for the 28 numeric tasks."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.ird_fit import selected
from experiments.ird_probe import run
from experiments.ird_score import summarize
from experiments.probe import fit
from experiments.projection import UniformBins
from experiments.quantile_rule import (apply,calibration,calibrated_rule,
                                        calibrated_fraction,ceiling)
from experiments.residual import weighted
from experiments.signs import features
from experiments.surplus_audit import forecast,train_rules
from experiments.surplus_rule import floor
from experiments.transfer import LOW


def predict(xc,yc,xt,ref_c,ref_t,pool_c,pool_t,t):
    r = UniformBins(ref_c,LOW).quantile(.5)
    b = UniformBins(ref_t,LOW).quantile(.5)
    fc,ft = UniformBins(pool_c,LOW),UniformBins(pool_t,LOW)
    w = np.ones(len(yc))
    cal = np.column_stack((features(fc,r,t)[0],xc))
    test = np.column_stack((features(ft,b,t)[0],xt))
    out = {"reference":b}
    for view in ("P15","sign"):
        x = {view:cal}
        model = fit(fc,r,t,x,yc,w,view,alert=False)
        hc,_ = model.predict(fc,x)
        ht,_ = model.predict(ft,{view:test})
        c = calibration(hc,r,t,alert=False)
        q = calibration(ht,b,t,alert=False)
        if view=="P15":
            (_,state),_ = train_rules(fc,hc,r,t,w,alert=False)
            choices,_ = forecast(ft,ht,b,t,state,alert=False)
            out.update(choices)
        else:
            rule,_,_ = c.solve(w)
            out["sign_rank"] = apply(ht,b,t,rule,alert=False)
        prob = calibrated_fraction(q,calibrated_rule(c,w))
        out[view+"_prob"] = np.minimum(q.cap,b+q.free+np.sum(prob*q.sizes,axis=1))
        out[view+"_tilt3"] = weighted(ht,t,3.).clip(b,q.cap)
    for name,a in out.items():
        low = floor(b,t,alert=False) if name.startswith("P18") else b
        if (not np.isfinite(a).all() or (a<low-1.e-10).any() or (a>ceiling(b,t,False)+1.e-10).any()):
            raise ValueError(f"Threshold change or excess movement for {name}")
    return out


def verify(table,root,name):
    for method,folder in (("P15","probe"),("P11","quantile")):
        target = pd.read_csv(root/folder/(name+".csv"))
        for key in ("d_MAE","d_tail","base_MAE","base_tail"):
            np.testing.assert_allclose(table[table.method==method].sort_values("direction")[key],
                                       target[target.method==method].sort_values("direction")[key],
                                       rtol=1.e-7,atol=1.e-11,equal_nan=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(".cache/ird"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    p.add_argument("--redo",action="store_true")
    a=p.parse_args()
    folder = a.root/"surplus"
    folder.mkdir(parents=True,exist_ok=True)
    frames = []
    with threadpool_limits(limits=1):
        for row in selected(a.root):
            path = folder/(row.dataset+".csv")
            if not path.exists() or a.redo:
                scores = run(row,a.root,predict,allow_decrease=True)
                verify(scores,a.root,row.dataset)
                scores.to_csv(path,index=False)
                print("Surplus",row.dataset,flush=True)
            frames.append(pd.read_csv(path))
    results = pd.concat(frames,ignore_index=True)
    results.to_csv(a.dest/"ird_surplus.csv",index=False)
    summary = summarize(results)
    summary.to_csv(a.dest/"ird_surplus_overview.csv",index=False)
    print(summary.query("method in ['P15','P18','sign_rank','P18_direct']").round(5).to_string(index=False))
