"""P15 on deadline-only samples and P15/P16 on the Chile trigger-aligned record."""
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.exposure_guard import profile,index_sizes
from experiments.guard_audit import cvar_band
from experiments.metrics import metadata,summarize
from experiments.probe_audit import fit_models,forecast
from experiments.projection import UniformBins
from experiments.quantile_rule import ceiling
from experiments.replay import DURATIONS,THRESHOLDS,median
from experiments.single_audit import panel
from experiments.single_probe import learn
from experiments.spectral import descriptors,NAMES


def aligned(folder,trigger,stage,tag,static,n):
    if not trigger:
        spec=np.load(folder/"spectra.npy",mmap_mode="r")
        if tuple(json.loads((folder/"spectra.json").read_text()))!=NAMES or spec.shape!=(n,3,len(NAMES)):
            raise ValueError("Unexpected spectra")
        return spec
    if tag!="chile" or stage!="trigger" or len(static)!=n:
        raise ValueError("Unexpected trigger inputs")
    raw=np.load(folder/"raw_trigger1.npy",mmap_mode="r")
    if raw.shape!=(n,3,100):
        raise ValueError("Expected one second only")
    with np.load(folder/"meta.npz") as z:
        fac=z["phys_factor"] if "phys_factor" in z else np.ones((n,3))
    out=np.empty((n,1,len(NAMES)),dtype="f4")
    for s in range(0,n,2048):
        ix=slice(s,s+2048)
        out[ix,0]=descriptors(raw[ix].astype(float)*fac[ix,:,None],1)
    return out


def run(tag,root,dest,trigger=False):
    folder=root/tag
    stage="trigger" if trigger else "prefix"
    y,fold,ev,seq=metadata(folder,tag)
    size=index_sizes(ev,fold)
    t=THRESHOLDS[tag]
    with np.load(folder/"meta.npz") as z:
        static=z["static"]
        if "sta_lat" in z:
            static=np.column_stack((static,z["sta_lat"],z["sta_lon"]))
    original=aligned(folder,False,"prefix",tag,static,len(y))
    spec=aligned(folder,trigger,stage,tag,static,len(y)) if trigger else original
    pool=np.load(folder/f"check_pool_{stage}.npy",mmap_mode="r")
    with np.load(folder/f"check_{stage}_extended.npz") as z:
        r=z["mix"].astype(float)
    if trigger:
        mix=np.load(folder/"check_mix_trigger.npy",mmap_mode="r")
        np.testing.assert_array_equal(median(mix),r)
    if pool.shape!=(len(y),1 if trigger else 3,101) or pool.shape[:2]!=r.shape:
        raise ValueError("Mismatched strict posteriors")
    forecasts={}
    for f in range(5):
        with np.load(folder/"pricing"/f"panel{f}.npz") as z:
            tr,w,prob,ref=(z[key] for key in ("ix","weight","p","r"))
        if (fold[tr]==f).any():
            raise ValueError("Held out rows in training")
        if trigger:
            a,b,c,p=panel(folder,f,fold,False)
            for lhs,rhs in [(a,tr),(b,w),(c,ref)]:
                np.testing.assert_array_equal(lhs,rhs)
        test=np.flatnonzero(fold==f)
        for j in range(r.shape[1]):
            models=fit_models(UniformBins(prob[:,j]),ref[:,j],t,y[tr],w,
                              original[tr,j],static[tr])
            if trigger:
                single=learn(UniformBins(p[:,j]),ref[:,j].astype(float),t,
                             original[tr,j],static[tr],y[tr],w)
            for s in range(0,len(test),8192):
                ix=test[s:s+8192]
                pts=forecast(UniformBins(pool[ix,j]),r[ix,j],t,spec[ix,j],static[ix],models)[0]
                if trigger:
                    pred=single.forecast(UniformBins(mix[ix,j]),r[ix,j],spec[ix,j],static[ix])[0]
                    pts.update({("P16" if k=="P16" else "single_"+k):v for k,v in pred.items()
                                if not k.endswith("_unprotected")})
                for name,v in pts.items():
                    if name not in forecasts:
                        forecasts[name]=np.full_like(r,np.nan)
                    forecasts[name][ix,j]=v
        print(tag,stage,f,flush=True)
    rows=[]
    for method,x in forecasts.items():
        if (not np.isfinite(x).all() or (x<r-1.e-12).any() or (x>ceiling(r,t)+1.e-10).any()
                or any(((x>=u)!=(r>=u)).any() for u in (3.95,t-.05,t))):
            raise ValueError("Broken threshold protection")
        for j,d in enumerate(DURATIONS[:r.shape[1]]):
            a=x[:,j]
            b=r[:,j]
            metrics=summarize(y,ev,seq,t,a,b)
            rows.append(dict(catalogue=tag,stage=stage,seconds=d,method=method,**metrics,
                point_pass=metrics["d_MAE"]<=0. and metrics["d_tail"]<0.,
                **profile(y,b,a,t,size),**cvar_band(abs(y-a),abs(y-b))))
    np.savez(folder/f"strict_{stage}_probe.npz",**forecasts)
    z=pd.DataFrame(rows)
    z.to_csv(dest/f"strict_{stage}_probe_{tag}.csv",index=False)
    print(z.query("method in ['P15','P16','median','single_rank']")[
        ["method","seconds","d_MAE","d_tail","worst_d_CVaR","worst_all"]].round(6).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tags",nargs="+",choices=tuple(THRESHOLDS))
    p.add_argument("--trigger",action="store_true")
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a=p.parse_args()
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(tag,a.root,a.dest,a.trigger)
