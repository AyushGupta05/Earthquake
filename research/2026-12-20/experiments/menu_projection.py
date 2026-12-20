"""P22. Repair independently fitted, high-label-weighted regression menus."""
from dataclasses import dataclass

import numpy as np

from experiments.frontier import wmed
from experiments.landmark import PRICES, repairs
from experiments.order_repair import chain
from experiments.quantile_rule import ceiling
from experiments.single_probe import tree
from experiments.surplus_rule import floor


def band_projection(forecasts,edges,coefficients):
    """Weighted absolute losses with nondecreasing relative emphasis by band."""
    x,b,w = map(lambda z:np.asarray(z,float),(forecasts,edges,coefficients))
    if (x.ndim!=2 or not x.shape[1] or not np.isfinite(x).all()
            or b.ndim!=1 or (np.diff(b)<=0.).any() or not np.isfinite(b).all()
            or w.shape!=(len(b)+1,x.shape[1]) or not np.isfinite(w).all()
            or w.min()<=0. or (np.diff(np.diff(np.log(w),axis=0),axis=1)<-1.e-13).any()):
        raise ValueError("Check landmarks and monotone relative loss weights")
    if not len(b):
        return chain(x,w[0])
    # Work in units of each clipped subinterval from the local minimum.
    # Avoid cancellation from a remote landmark outside the row's range.
    z = x.min(1,keepdims=True)
    out = np.broadcast_to(z,x.shape).copy()
    a = np.r_[-np.inf,b,np.inf]
    for i,weight in enumerate(w):
        diff = np.maximum(np.minimum(x,a[i+1])-np.maximum(z,a[i]),0.)
        out += chain(diff,weight)
    valid = (np.diff(x,axis=1)>=0.).all(1)
    out[valid] = x[valid]
    return out.clip(z,x.max(1,keepdims=True))


def repair(x,t):
    a = np.asarray(x,float)
    table,_ = repairs(float(t))
    limited = table.predict(a)
    points = band_projection(a,[t],np.stack((np.ones(len(PRICES)),PRICES)))
    if table.factor!=1.:
        raise ArithmeticError("Missing unit-factor guarantee")
    return dict(raw=a,sort=np.sort(a,axis=1),pava=chain(a,np.ones(len(PRICES))),
                landmark=limited,split=points)


def audit(menu,y,t,scale=1.):
    """Report weighted losses separately and summed across the six prices."""
    y = np.asarray(y,float)
    if (y.ndim!=1 or not np.isfinite(y).all() or not len(y)
            or not np.isfinite(scale) or scale<=0.):
        raise ValueError("Invalid outcomes or scale")
    weights = np.where(y[:,None]>=t,PRICES,1.)
    def cost(z):
        if z.shape!=weights.shape or not np.isfinite(z).all():
            raise ValueError("Mismatched menu")
        return weights*np.abs(y[:,None]-z)
    ref = cost(menu["raw"])
    for method,values in menu.items():
        after = cost(values)
        delta = after-ref
        signed = delta.sum(1)
        violations = (np.diff(values,axis=1)< -1.e-10).any(1)
        if ((method!="raw" and violations.any()) or
                (method in ("landmark","split") and (signed>1.e-9).any())):
            raise ArithmeticError("Failed pointwise order repair")
        for j,price in enumerate([*PRICES,"sum"]):
            def column(a):
                return a.sum(1) if price=="sum" else a[:,j]
            change = column(delta)
            yield dict(policy=method,price=str(price),n=len(y),crossings=violations.sum(),
                  worse=(change>1.e-9).sum(),better=(change< -1.e-9).sum(),
                  old=scale*column(ref).sum(),score=scale*column(after).sum(),
                  peak=scale*change.max(),decrease=scale*change.min())


def aggregate(rows,keys):
    import pandas as pd
    agg = {k:"sum" for k in ("n","crossings","worse","better","old","score")}
    return pd.DataFrame(rows).groupby(keys+["policy","price"],as_index=False).agg(
           {**agg,"peak":"max","decrease":"min"})


@dataclass
class Models:
    models: list
    t: float

    def predict(self,f,x):
        anchor = f.quantile(.5)
        result = anchor[:,None]+np.column_stack([m.predict(x) for m in self.models])
        result = result.clip(f.lower,f.lower+f.width*f.k)
        return {"fit":repair(result,self.t),
                "half":repair(.5*(result+wmed(f,self.t,PRICES)),self.t)}


def train(f,x,t,y,w):
    y,w = map(f.vector,(y,w))
    if (w<=0.).any() or not np.isfinite(t):
        raise ValueError("Check prices and training weights")
    anchor = f.quantile(.5)
    return Models([tree(x,y,anchor,w*np.where(y>=t,p,1.),"absolute_error") for p in PRICES],t)


def scalar(menus,r,t,alert=True):
    """Keep index of the predetermined price equal to four for each method."""
    col = list(PRICES).index(4)
    out = {}
    for source,menu in menus.items():
        key = "P22" if source=="fit" else "P22_half"
        for name,x in menu.items():
            label = key if name=="landmark" else key+"_"+name
            out[label] = x[:,col]
        out[key+"_two"] = out[key].clip(floor(r,t,alert),ceiling(r,t,alert))
        out[key+"_up"] = out[key].clip(r,ceiling(r,t,alert))
    return out
