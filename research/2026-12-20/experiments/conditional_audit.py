"""P6 and its P2 numerator-only control, with the same predicted mean budget."""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.conditional import Conditional
from experiments.confirm import RHO,SPEND
from experiments.decision import CUTOFF
from experiments.guard_audit import cvar_band
from experiments.metrics import metadata,summarize
from experiments.pricing import price, choose
from experiments.projection import UniformBins
from experiments.replay import DURATIONS, median
from experiments.screen import read
from experiments.stress import both_preserved


def train(folder,fold,t):
    fits = {}
    rows = []
    for i in range(5):
        with np.load(folder/"pricing"/f"panel{i}.npz") as z:
            idx,w,r,p = [z[k] for k in ("ix","weight","r","p")]
        if (fold[idx]==i).any():
            raise ValueError("Leakage into training panel")
        for j,sec in enumerate(DURATIONS):
            m = Conditional(UniformBins(p[:,j]),r[:,j],t,RHO)
            k,minimum,cost = price(m.base,w,SPEND)
            p2 = choose(m.base,k)
            p2bound = m.guaranteed(p2,w,steps=31)
            fit = m.fit(w,SPEND)
            if not fit.converged:
                fit = m.fit(w,SPEND,limit=25,price_steps=33)
            p6 = m.act(fit.gain,fit.price)
            saved = m.guaranteed(p6,w,steps=31)
            if (not fit.lower-1.e-7<=saved<=fit.upper+1.e-7 or saved+5.e-6<p2bound
                    or abs(minimum-fit.minimum)>1.e-9 or fit.cost>fit.budget+1.e-9):
                raise ArithmeticError("Inconsistent empirical-model objective")
            fits[i,j] = fit
            rows.append(dict(fold=i,seconds=sec,**asdict(fit),p2_price=k,p2_cost=cost,
                             p2_worst=p2bound,p6_worst=saved,improvement=saved-p2bound))
        print(folder,"conditional fold",i,flush=True)
    return fits, pd.DataFrame(rows)


def run(cat,root,dest):
    folder=root/cat
    src=cat.split("_")[0]
    y,fold,ev,seq=metadata(root/src,src,full=src!="ceed")
    t=CUTOFF[cat]
    params,table = train(folder,fold,t)
    table.to_csv(dest/f"conditional_fit_{cat}.csv",index=False,float_format="%.16g")
    p = read(folder)
    r = median(p["mix"]).astype(float)
    q = np.full_like(r,np.nan)
    for f in range(5):
        ix=np.flatnonzero(fold==f)
        for i in range(0,len(ix),8192):
            ids=ix[i:i+8192]
            for j in range(3):
                center=UniformBins(np.mean([a[ids,j] for a in p.values()],axis=0,dtype=float))
                fit = params[f,j]
                q[ids,j]=Conditional(center,r[ids,j],t,RHO).act(fit.gain,fit.price)
    with np.load(folder/(f"actions_m{t}.npz" if cat.endswith("_local") else "actions2.npz")) as z:
        p2=z["P2"]
        np.testing.assert_array_equal(r,z["mix"])
    methods = dict(P2=p2,P6=q,P6_margin_both=both_preserved(r,q,t))
    rows=[]
    for name,a in methods.items():
        for j,sec in enumerate(DURATIONS):
            b,x = r[:,j],a[:,j]
            stats = summarize(y,ev,seq,t,x,b)
            if stats["tail_harmed"] or stats["alert_flips"]:
                raise ValueError("Broken protection")
            new=(x>=t)&(b<t)
            rows.append(dict(catalogue=cat,seconds=sec,method=name,
                             new_false_crossings=(new&(y<t)).sum(),new_true_crossings=(new&(y>=t)).sum(),
                             diff_vs_p2=np.abs(x-p2[:,j]).mean(),**stats,
                             **cvar_band(abs(y-x),abs(y-b))))
    df=pd.DataFrame(rows)
    df.to_csv(dest/f"conditional_{cat}.csv",index=False,float_format="%.12g")
    np.save(folder/"P6.npy",q)
    print(cat,df[["method","seconds","d_MAE","d_tail","worst_d_CVaR"]].round(6).to_string(index=False))
    print("mean lower-bound change",table.improvement.mean(),"converged",table.converged.sum(),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("catalogues",nargs="+",choices=CUTOFF)
    ap.add_argument("--root",type=Path,default=Path(".cache"))
    ap.add_argument("--dest",type=Path,default=Path("results"))
    args=ap.parse_args()
    for cat in args.catalogues:
        run(cat,args.root,args.dest)
