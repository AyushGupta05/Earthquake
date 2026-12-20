"""Numerical equivariance of the auxiliary model on raw held-out examples."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments import directional as geom,spectral
from experiments.geometry_fit import TAGS,apply,auxiliary,fit,locations,sample
from experiments.metrics import metadata
from experiments.prefix_check import provider
from experiments.replay import THRESHOLDS,DURATIONS
from experiments.strict_probe import aligned


def transforms(x):
    scale = np.max(abs(x),axis=(1,2),keepdims=True)
    matrix = np.array([[1.1,.31,.07],[-.2,.93,.13],[.28,.12,-.68]])
    test = np.einsum("ij,bjk->bik",matrix,x)+scale*np.array([[.1],[-.2],[.3]])
    yield "mixed",test,np.log10(abs(np.linalg.det(matrix)))/3.
    yield "det1",x*np.array([[.4],[1.],[2.5]]),0.
    yield "gain",x*3.,np.log10(3.)
    delay = x.copy()
    delay[:,0,1:] -= .85*x[:,0,:-1]
    yield "filter",delay,0.


def compare(u,z,st,models,changed,shift):
    other = geom.descriptors(changed,changed.shape[2]//100).astype("f4")
    power = spectral.descriptors(changed,changed.shape[2]//100).astype("f4")
    a = auxiliary(u,z,apply(models,u,z,st))
    b = auxiliary(other,power,apply(models,other,power,st))
    same = (u[:,0]==3)&(other[:,0]==3)
    take = slice(2+len(geom.POWER),None)
    err = abs(other[:,take]-u[:,take]).max(1)
    volume = abs(other[:,1].astype(float)-u[:,1]-shift)
    for name in ("full","scalar","marginal","direct"):
        diff = abs(a[name][:,-1]+shift-b[name][:,-1])
        delta = abs(a[name][:,0]-b[name][:,0]) if name!="direct" else None
        yield dict(variant=name,n=len(u),full=same.sum(),rank_changes=(u[:,0]!=other[:,0]).sum(),
           max_shape=err[same].max() if same.any() else np.nan,
           max_volume=volume[same].max() if same.any() else np.nan,
           mean_magnitude=diff[same].mean() if same.any() else np.nan,
           max_magnitude=diff[same].max() if same.any() else np.nan,
           off_magnitude=(diff[same]>1.e-5).sum(),
           off_distance=(delta[same]>1.e-8).sum() if delta is not None else np.nan,
           mean_log_distance=delta[same].mean() if delta is not None and same.any() else np.nan)


def run(src,root,dest,study):
    folder = root/src
    y,fold,ev,seq = metadata(folder,src,full=src!="ceed")
    t = THRESHOLDS.get(src,5.)
    n = len(y)
    with np.load(folder/"meta.npz") as m:
        st = m["static"]
        if "sta_lat" in m:
            st = np.column_stack((st,m["sta_lat"],m["sta_lon"]))
        logd = np.log10(np.maximum(.1,m["hyp_km"].astype(float)))
        fac = m["phys_factor"] if "phys_factor" in m else np.ones((n,3))
    if src=="ceed":
        data = np.load(folder/"prefix.npy",mmap_mode="r")
        def raw(ix,d):
            return data[ix,:,:100*d]
    else:
        raw = provider(folder,src,study,False)
    clocks = geom.load(folder,n)
    spec = aligned(folder,False,"prefix",src,st,n)
    train,_,_,test = locations(fold,0,y,t)
    ids = sample(train,seq,test,[39117,0,3])
    ix = np.sort(np.random.default_rng(633).choice(test,min(len(test),2048),replace=False))
    rows = []
    for j,d in enumerate(DURATIONS):
        x = raw(ix,d).astype(float)*fac[ix,:,None]
        u,z = clocks[ix,j],spec[ix,j]
        np.testing.assert_allclose(geom.descriptors(x,d).astype("f4"),u,atol=1.e-6,rtol=1.e-6)
        np.testing.assert_allclose(spectral.descriptors(x,d).astype("f4"),z,atol=1.e-6,rtol=1.e-6)
        models = fit(clocks[ids,j],spec[ids,j],st[ids],y[ids],logd[ids])
        for key,changed,shift in transforms(x):
            rows.extend(dict(catalogue=src,seconds=d,case=key,**q)
                        for q in compare(u,z,st[ix],models,changed,shift))
        print(src,"equivariance",d,flush=True)
    pd.DataFrame(rows).to_csv(dest/f"equivariance_{src}.csv",index=False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("tags",nargs="+",choices=TAGS)
    p.add_argument("--root",type=Path,default=Path(".cache"))
    p.add_argument("--dest",type=Path,default=Path("results"))
    a = p.parse_args()
    with threadpool_limits(limits=1):
        for tag in a.tags:
            run(tag,a.root,a.dest,a.study)
