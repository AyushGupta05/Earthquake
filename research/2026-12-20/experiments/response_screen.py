"""GEOFON development controls to separate response architecture from readout."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.confirm import RHO
from experiments.dominance import Dominance
from experiments.guard_audit import cvar_band
from experiments.metrics import metadata,summarize
from experiments.pricing import choose
from experiments.projection import UniformBins
from experiments.replay import DURATIONS
from experiments.residual import weighted,protect
from experiments.response import FAMILIES
from experiments.path_response import VARIANTS


def views(d,r,t,k):
    c = UniformBins(d)
    m = c.quantile(.5)
    yield "median", m
    yield "mean", c.p @ np.linspace(-.5,9.5,101)
    for x in (.47,.5,.51,.52):
        a = c.quantile(x)
        yield f"protected_q{x:g}", protect(r,a,t,True)
        if x>.5:
            yield f"q{x:g}",a
    dom = Dominance(c,r,t,RHO)
    yield "prior_price",choose(dom,k)
    yield "no_price",choose(dom,0.)
    for ratio in (1.1,1.25,1.5,2.,3.,5.):
        a = weighted(c,t,ratio)
        yield f"w{ratio:g}",a
        yield f"protected_w{ratio:g}",protect(r,a,t,True)
        yield f"mid_w{ratio:g}",.5*(r+a)


def run(root,dest,path):
    y,fold,ev,seq=metadata(root/"geofon","geofon")
    with np.load(root/"geofon_local"/"actions_m7.npz") as z:
        base = {k:z[k] for k in ("mix","free15")}
    k=pd.read_csv(dest/"prices_geofon_local_m7.csv").pivot(index="fold",columns="seconds",values="price").to_numpy()
    pmf={h:np.load(root/"geofon_response"/(h+"_identity.npy"),mmap_mode="r") for h in FAMILIES}
    pmf["mix"]=np.load(root/"geofon_local"/"mix_identity.npy",mmap_mode="r")
    pmf["joint"]=np.mean([pmf["static"],pmf["linear"]],axis=0,dtype=float)
    if path:
        pmf.update({h:np.load(root/"geofon_path"/(h+"_identity.npy"),mmap_mode="r") for h in VARIANTS})
    scores = []
    for h,p in pmf.items():
        for j,sec in enumerate(DURATIONS):
            for name,x in views(p[:,j],base["mix"][:,j],7,k[fold,j]):
                for ref,values in base.items():
                    r = values[:,j]
                    metrics = summarize(y,ev,seq,7,x,r,jack=False)
                    scores.append(dict(network=h,readout=name,seconds=sec,reference=ref,**metrics,
                                       **cvar_band(abs(x-y),abs(r-y))))
        print(h,flush=True)
    df=pd.DataFrame(scores)
    df.to_csv(dest/"response_screen_geofon.csv",index=False,float_format="%.12g")
    df["both"] = (df.d_MAE<=0)&(df.d_tail<0)
    for ref in base:
        tab = df[df.reference==ref].groupby(["network","readout"]).agg(
            wins=("both","sum"),worst=("d_MAE","max"),worst_tail=("d_tail","max"),
            avg=("d_tail","mean"),high_harmed=("tail_harmed","sum"),worst_cvar=("worst_d_CVaR","max"))
        print(ref)
        print(tab[tab.wins==3].sort_values("avg").groupby(level=0).head(2).round(6).to_string())


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path(".cache"))
    ap.add_argument("--dest",type=Path,default=Path("results"))
    ap.add_argument("--path",action="store_true")
    a=ap.parse_args()
    run(a.root,a.dest,a.path)
