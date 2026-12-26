"""P57. A second, sequence-held-out calibration layer for the interpolation coefficient."""
import numpy as np
from experiments.useful_vote import share


def groups(seq,k,mode):
    names,index = np.unique(seq,return_inverse=True)
    if mode=="one":
        return index
    if mode!="half":
        raise ValueError("Expected leave-one-sequence or complementary halves")
    perm = np.random.default_rng(88057+k).permutation(len(names))
    return (perm%2)[index]


def outside(index,x):
    """Sum in the complement of each group, avoiding cancellation with its own total."""
    v = np.bincount(index,weights=np.asarray(x,float))
    return np.r_[0.,np.cumsum(v[:-1])]+np.r_[np.cumsum(v[:0:-1])[::-1],0.]


def coefficients(y,t,group,u,v,p,e):
    """All groups must be dense. Return NaN for an unsupported calibration."""
    n = len(y)
    if (y.shape!=(n,) or not n or group.shape!=(n,) or
        not np.array_equal(np.unique(group),np.arange(group.max()+1)) or
        any(z.shape!=(n,3) or not np.isfinite(z).all() for z in (u,v,p,e)) or
        not np.isfinite(y).all()):
        raise ValueError("Require dense groups and all three forecasts")
    high = y>=t
    def agg(x):
        return outside(group,x)
    nh = agg(high)
    size = agg(np.ones(n))
    def value(full,part):
        length = abs(part-full)
        good = .5*(length+abs(full-y[:,None])-abs(part-y[:,None]))
        tot = agg(length.sum(1)*high)
        helps = agg(good.clip(0.,length).sum(1)*high)
        return np.where(tot>0.,share(helps.clip(0.,tot),tot),np.nan)
    out = dict(proxy=value(p,e),direct=value(u,v))
    d = v-u
    cov = (d*(y[:,None]-u)).sum(1)
    var = (d*d).sum(1)
    def solve(a,b):
        return np.divide(a,b,out=np.full_like(a,np.nan),where=b>0.).clip(0.,1.)
    a,b,c,f = agg(cov),agg(var),agg(high*cov),agg(high*var)
    out.update(ls_all=solve(a,b),ls_high=solve(c,f),
               ls_both=solve(a*nh+c*size,b*nh+f*size))
    return out,size,nh


def median_weights(y,u,v,w):
    """Exact weighted median of the knots for a one-dimensional absolute-error fit."""
    d = v-u
    m = abs(d)*w[:,None]
    keep = m>0.
    if not keep.any():
        return np.nan
    knot = ((y[:,None]-u)[keep]/d[keep]).clip(0.,1.)
    order = np.argsort(knot)
    s = np.cumsum(m[keep][order])
    return float(knot[order[np.searchsorted(s,.5*s[-1])]])


def regret(y,high,u,v,refs):
    """Minimize maximum normalized excess over six endpoints by one-sided slope search."""
    if not high.any():
        return np.nan
    d = v-u
    def risk(err):
        return np.stack([err.mean(0),err[high].mean(0)])
    best = np.minimum.reduce([risk(abs(r-y[:,None])) for r in refs])
    scale = best.clip(1.e-6)
    def slope(a):
        gap = u-y[:,None]+a*d
        delta = (risk(abs(gap))-best)/scale
        right = risk(np.where(gap==0,abs(d),np.sign(gap)*d))/scale
        return right[delta==delta.max()].max()
    if slope(0.)>=0.:
        return 0.
    if slope(1.)<0.:
        return 1.
    left,right = 0.,1.
    for _ in range(37):
        mid = (left+right)*.5
        if slope(mid)<0.:
            left = mid
        else:
            right = mid
    return right


def additional(y,t,group,u,v,refs):
    if not set(group).issubset({0,1}):
        raise ValueError("Expected the two-block split")
    out = {key:np.full(int(group.max()+1),np.nan) for key in ("lad_all","lad_high","lad_both","minimax")}
    for h in np.unique(group):
        take = group!=h
        if not take.any():
            continue
        yt,a,b = y[take],u[take],v[take]
        high = yt>=t
        out["lad_all"][h] = median_weights(yt,a,b,np.ones(len(yt)))
        if not high.any():
            continue
        out["lad_high"][h] = median_weights(yt,a,b,high)
        out["lad_both"][h] = median_weights(yt,a,b,1.+high/high.mean())
        out["minimax"][h] = regret(yt,high,a,b,[r[take] for r in refs])
    return out
