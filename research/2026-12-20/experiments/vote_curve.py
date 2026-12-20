"""P50. Exact sensitivity of MAE to independent fold-specific blends."""
from dataclasses import dataclass

import numpy as np

from experiments.useful_vote import share


def bounds(seq,y,w,p,e,t):
    """Unchanged and leave-one-sequence fractions from the training panel."""
    p,e = np.asarray(p,float),np.asarray(e,float)
    y,w,seq = map(np.asarray,(y,w,seq))
    if (p.ndim!=2 or p.shape!=e.shape or len(p)==0 or not p.shape[1]
        or any(z.shape!=(len(p),) for z in (y,w,seq))
        or any(not np.isfinite(z).all() for z in (p,e,y,w,seq)) or (w<=0.).any()
        or not np.isfinite(t)):
        raise ValueError("Need aligned training sequences")
    _,group = np.unique(seq,return_inverse=True)
    d = abs(p-e)
    useful = .5*(d+abs(y[:,None]-p)-abs(y[:,None]-e))
    def by_group(x):
        return np.bincount(group,weights=w*(y>=t)*x.sum(1))
    total,good = by_group(d),by_group(useful.clip(0.,d))
    def without(x):
        before,after = np.r_[0.,np.cumsum(x)],np.r_[0.,np.cumsum(x[::-1])]
        return np.r_[before[-1],before[:-1]+after[-2::-1]]
    all_mass = without(total)
    h = share(without(good).clip(0.,all_mass),all_mass,1,1.)
    r = share(h,np.ones_like(h))
    return dict(base=h[0],coefficient=r[0],min_delete=r.min(),max_delete=r.max(),
                n_moving=(total>0.).sum(),deletions=len(total),length=all_mass[0])


@dataclass
class Curve:
    knots: np.ndarray
    value: np.ndarray

    def __call__(self,g):
        return np.interp(g,self.knots,self.value)


def curve(y,u,v,n):
    """Sum absolute-loss changes divided by the common endpoint count n."""
    y,u,v = map(lambda a:np.asarray(a,float),(y,u,v))
    if (y.ndim!=1 or not (y.shape==u.shape==v.shape) or n<max(len(y),1)
        or not np.isfinite([y,u,v]).all()):
        raise ValueError("Invalid forecast segments")
    d = v-u
    xi = np.divide(y-u,d,where=d!=0.,out=np.zeros_like(d))
    slope = np.where(xi>0.,-abs(d),abs(d)).sum()/n
    internal = (xi>0.)&(xi<1.)
    points,ids = np.unique(xi[internal],return_inverse=True)
    jumps = np.bincount(ids,weights=2.*abs(d[internal]))/n
    knots = np.r_[0.,points,1.]
    diff = np.diff(knots)*np.r_[slope,slope+np.cumsum(jumps)]
    value = np.r_[0.,np.cumsum(diff)]
    if abs(value[-1]-(abs(v-y)-abs(u-y)).sum()/n)>1.e-10:
        raise ArithmeticError("Incorrect cumulative slope")
    return Curve(knots,value)


def worst(curves,lo,hi):
    lo,hi = np.asarray(lo,float),np.asarray(hi,float)
    if (lo.shape!=(len(curves),) or hi.shape!=lo.shape or not len(curves)
        or not np.isfinite([lo,hi]).all() or np.any(lo>hi) or lo.min()<0. or hi.max()>1.):
        raise ValueError("Invalid interpolation box")
    return sum(max(f(a),f(b)) for f,a,b in zip(curves,lo,hi))


def quantify(curves,h,offset,strict):
    """Largest passing radii up to each search cap. Costs are multiplicative."""
    h = np.asarray(h,float)
    if (h.shape!=(len(curves),) or not np.isfinite(h).all() or h.min()<0. or h.max()>1.
            or not np.isfinite(offset)):
        raise ValueError("Invalid vote data")
    def weight(x,c=2.):
        return share(x,np.ones_like(h),2,c)
    def passes(d):
        return bool(d<0. if strict else d<=0.)
    g = weight(h)
    nominal = offset+worst(curves,g,g)
    out = dict(nominal=nominal,passed=passes(nominal))
    def test(key,bounds,zero,cap):
        def holds(z):
            return passes(offset+worst(curves,*bounds(z)))
        if not out["passed"]:
            out[key] = np.nan
            out[key+"_cap"] = False
        elif holds(cap):
            out[key],out[key+"_cap"] = cap,True
        else:
            lo,hi = zero,cap
            for _ in range(45):
                mid = .5*(lo+hi)
                if holds(mid):
                    lo = mid
                else:
                    hi = mid
            out[key],out[key+"_cap"] = lo,False
    test("share_radius",lambda x:(weight(np.maximum(0.,h-x)),weight(np.minimum(1.,h+x))),0.,1.)
    test("g_radius",lambda x:(np.maximum(0.,g-x),np.minimum(1.,g+x)),0.,1.)
    test("cost_factor",lambda x:(weight(h,2.*x),weight(h,2./x)),1.,100.)
    return out
