"""Sharp retrospective sensitivity to one unknown revised magnitude per earthquake."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.decision import CUTOFF
from experiments.metrics import metadata
from experiments.replay import DURATIONS
from experiments.stress import both_preserved


def maximized_average(excess,count,mandatory,eligible):
    """Worst ratio when every optional event can enter or leave the tail."""
    yes = mandatory
    optional = eligible&(~yes)
    ids = np.flatnonzero(optional)
    ids = ids[np.argsort(-excess[ids]/count[ids])]
    size = count[yes].sum()+np.r_[0,np.cumsum(count[ids])]
    total = excess[yes].sum()+np.r_[0.,np.cumsum(excess[ids])]
    if not (size>0).any():
        return np.nan,0
    res = np.divide(total,size,out=np.full_like(total,-np.inf),where=size>0)
    k = int(np.argmax(res))
    return float(res[k]),int(size[k])


def interior_events(a,r,y,e,n,bound):
    """Return per-event excess at interior reference knots in [-bound,bound].

    A change of slope is negative only at a reference, so all interior
    maxima occur there or on intervals sharing a maximizing endpoint.
    """
    left = -bound
    shift = np.concatenate((a-y,r-y))
    event = np.tile(e,2)
    sign = np.repeat(np.array([2.,-2.]),len(e))
    initial = np.bincount(e,weights=abs(a-y-left)-abs(r-y-left),minlength=n)
    before = shift<=left
    slope = np.bincount(event[before],weights=sign[before],minlength=n)
    keep = (shift>left)&(shift<bound)
    k,g,w = shift[keep],event[keep],sign[keep]
    if not len(k):
        return np.empty(0,int),np.empty(0),np.empty(0)
    ix = np.lexsort((k,g))
    g,k,w = g[ix],k[ix],w[ix]
    start = np.r_[0,np.cumsum(np.bincount(g,minlength=n))][:-1]
    def cum(z):
        full = np.r_[0.,np.cumsum(z)]
        return full[1:]-full[start[g]]
    value = initial[g]+slope[g]*(k-left)+k*cum(w)-cum(k*w)
    use = w<0.
    return g[use],k[use],value[use]


def sensitivity(y,event,a,ref,t,radii):
    y,a,r = (np.asarray(x,float) for x in (y,a,ref))
    event,radii = np.asarray(event),np.asarray(radii,float)
    if (y.ndim!=1 or not y.size or y.shape!=event.shape or y.shape!=a.shape or y.shape!=r.shape
          or radii.ndim!=1 or not radii.size or not np.isfinite(radii).all() or (radii<0).any()
          or not np.issubdtype(event.dtype,np.integer) or (event<0).any() or not np.isfinite(t)
          or not all(np.isfinite(x).all() for x in (y,a,r))):
        raise ValueError("Invalid sensitivity inputs")
    n = int(event.max())+1
    count = np.bincount(event,minlength=n)
    y0 = np.zeros(n)
    y0[event] = y
    if not np.array_equal(y0[event],y):
        raise ValueError("Magnitude differs between recordings of one event")
    # Only moving records contribute to any excess. Keep all original denominators.
    mask = a!=r
    e,v,z,b = event[mask],y[mask],a[mask],r[mask]
    up = np.all(z>=b)
    def total(label):
        return np.bincount(e,weights=abs(z-label)-abs(b-label),minlength=n).astype(float)
    if not up:
        g,k,value = interior_events(z,b,v,e,n,float(radii.max()))
    result = []
    for d in radii:
        must = (count>0)&(y0-d>=t)
        can = (count>0)&(y0+d>=t)
        lo = total(v-d)
        # A high event can never take a revised label below T.
        high = total(np.maximum(t,v-d))
        if not up:
            right = total(v+d)
            lo,high = np.maximum(lo,right),np.maximum(high,right)
            take = abs(k)<=d
            np.maximum.at(lo,g[take],value[take])
            take &= y0[g]+k>=t
            np.maximum.at(high,g[take],value[take])
        tail,size = maximized_average(high,count,must,can)
        result.append(dict(radius=d,worst_all=lo.sum()/len(y),worst_high=tail,
                           selected_high_records=size,mandatory_high=must.sum(),possible_high=can.sum(),
                           upward=bool(up)))
    return result


def read_points(folder,t,local):
    with np.load(folder/"ordered_full.npz") as z:
        pts = {k:z[k] for k in ("mix","P7","P7_projected")}
    with np.load(folder/"moment_static.npz") as z:
        pts["P8"] = z["joint"]
        pts["P8_margin_both"] = both_preserved(pts["mix"],pts["P8"],t)
    with np.load(folder/"blend.npz") as z:
        pts["P9"] = z["P9"]
    with np.load(folder/(f"actions_m{t}.npz" if local else "actions2.npz")) as z:
        if not np.array_equal(pts["mix"],z["mix"]):
            raise ArithmeticError("Reference changed")
        pts["P2"] = z["P2"]
    for name in ("P3","P5"):
        pts[name] = np.load(folder/(name+".npy"),mmap_mode="r")
    with np.load(folder/"students.npz") as z:
        pts["ordinary"] = z["ordinary"]
    return pts


def run(cat,root,dest):
    src = cat.split("_")[0]
    t = CUTOFF[cat]
    y,fold,ev,seq = metadata(root/src,src,full=src!="ceed")
    pts = read_points(root/cat,t,cat.endswith("_local"))
    rows = []
    radii = (0.,.005,.01,.025,.05,.10,.20)
    for name,x in pts.items():
        if name=="mix":
            continue
        for j,sec in enumerate(DURATIONS):
            r = pts["mix"][:,j].astype(float)
            v = sensitivity(y,ev,x[:,j],r,t,radii)
            actual = abs(x[:,j]-y)-abs(r-y)
            np.testing.assert_allclose([v[0]["worst_all"],v[0]["worst_high"]],
                                       [actual.mean(),actual[y>=t].mean()],atol=1.e-10)
            if (np.diff([s["worst_all"] for s in v]) < -1.e-9).any():
                raise ArithmeticError("Sensitivity decreased")
            rows.extend(dict(catalogue=cat,method=name,seconds=sec,**row) for row in v)
        print(cat,name,flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(dest/f"revisions_{cat}.csv",index=False,float_format="%.12g")


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("catalogues",nargs="+",choices=CUTOFF)
    ap.add_argument("--root",type=Path,default=Path(".cache"))
    ap.add_argument("--dest",type=Path,default=Path("results"))
    a = ap.parse_args()
    for cat in a.catalogues:
        run(cat,a.root,a.dest)
