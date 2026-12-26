"""Compare calibration-selected students against the frozen decision rules."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.decision import CUTOFF
from experiments.guard_audit import cvar_band
from experiments.metrics import metadata, summarize
from experiments.projection import UniformBins
from experiments.replay import median, DURATIONS
from experiments.residual import select, refit, predict, protect, tuned, weighted, RATIOS
from experiments.screen import read
from experiments.signs import features


def predictors(f,r,t):
    x,_ = features(f,r,t)
    return np.column_stack([r,x]+[f.quantile(v) for v in (.05,.25,.5,.75,.95,.995)])


def choices(f,r,t,y,w):
    candidates = {k:weighted(f,t,k)-r for k in RATIOS}
    out = {}
    for tag,project in (("weighted",False),("weighted_protected",True)):
        k,s = tuned(y,t,w,r,candidates,0.,project,True)
        out[tag]=(k,s,project)
    return out


def run(cat,root,dest):
    src = cat.split("_")[0]
    y,fold,ev,seq = metadata(root/src,src,full=src!="ceed")
    t = CUTOFF[cat]
    folder = root/cat
    pmf = read(folder)
    r = median(pmf["mix"]).astype(float)
    values = {}
    pars = []
    for f in range(5):
        with np.load(folder/"pricing"/f"panel{f}.npz") as z:
            ix,w,ref,center = [z[k] for k in ("ix","weight","r","p")]
        if np.any(fold[ix]==f):
            raise ValueError("Invalid training index")
        te = np.flatnonzero(fold==f)
        for j,sec in enumerate(DURATIONS):
            m = UniformBins(center[:,j])
            b = ref[:,j].astype(float)
            x = predictors(m,b,t)
            def fixed(tr,val):
                return x[tr],b[tr],x[val],b[val]
            settings = select(y[ix],t,seq[ix],w,1.,fixed,True)
            models = refit(x,y[ix],b,w,t,1.,settings)
            grid = choices(m,b,t,y[ix],w)
            for name,(k,s,proj) in {**settings,**grid}.items():
                pars.append(dict(fold=f,seconds=sec,method=name,pressure_or_ratio=k,
                                 step=s,protected=proj,n_train=len(ix),n_high=(y[ix]>=t).sum()))
                if name not in values:
                    values[name] = np.full_like(r,np.nan)
            for i in range(0,len(te),32768):
                rows = te[i:i+32768]
                a = UniformBins(np.mean([v[rows,j] for v in pmf.values()],axis=0,dtype=float))
                base = r[rows,j]
                u = predict(models,settings,predictors(a,base,t),base,t,True)
                for name,(k,s,proj) in grid.items():
                    pred = base+s*(weighted(a,t,k)-base)
                    u[name] = protect(base,pred,t,True) if proj else pred
                for name,val in u.items():
                    values[name][rows,j] = val
        print(cat,"student fold",f,flush=True)
    rows = []
    for name,x in values.items():
        for j,sec in enumerate(DURATIONS):
            a,base = x[:,j],r[:,j]
            stats = summarize(y,ev,seq,t,a,base)
            if name.endswith("_protected") and (stats["alert_flips"] or stats["tail_harmed"]):
                raise ValueError("Protection failure")
            rows.append(dict(catalogue=cat,method=name,seconds=sec,**stats,
                             **cvar_band(abs(y-a),abs(y-base))))
    df = pd.DataFrame(rows)
    df.to_csv(dest/f"residual_{cat}.csv",index=False,float_format="%.12g")
    pd.DataFrame(pars).to_csv(dest/f"student_settings_{cat}.csv",index=False)
    np.savez(folder/"students.npz",**values)
    print(df[["method","seconds","d_MAE","d_tail","tail_harmed","worst_d_CVaR"]].round(6).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("catalogues",choices=CUTOFF,nargs="+")
    ap.add_argument("--dest",type=Path,default=Path("results"))
    ap.add_argument("--root",type=Path,default=Path(".cache"))
    args=ap.parse_args()
    with threadpool_limits(limits=1):
        for cat in args.catalogues:
            run(cat,args.root,args.dest)
