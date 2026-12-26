"""P43. Reversible, label-free station movements and a single-view projection."""
from dataclasses import dataclass
import numpy as np


def aligned(event,*values):
    event = np.asarray(event)
    if (event.ndim!=1 or len(event)==0 or not np.issubdtype(event.dtype,np.integer)
            or (event<0).any() or any(np.shape(x)!=event.shape or
                                     not np.isfinite(x).all() for x in values)):
        raise ValueError("Need complete aligned values and integer groups")


def segmented(values,begin):
    s = np.r_[0.,np.cumsum(values,dtype=float)]
    return s[1:]-s[begin]


def reversible(event,p,weight,cap=.35):
    """Per-event clipped pair averages, without instantiating a quadratic array."""
    p,w = np.asarray(p,float),np.asarray(weight,float)
    aligned(event,p,w)
    event = np.asarray(event)
    if ((w<=0).any() or not np.isfinite(w.sum()) or not cap>0. or not np.isfinite(cap)):
        raise ValueError("Invalid clipping level or weights")
    ix = np.lexsort((p,event))
    q,v = p[ix],w[ix]
    _,start,index,count = np.unique(event[ix],return_index=True,return_inverse=True,return_counts=True)
    start,end = start[index],(start+count)[index]
    # Separate ordered event blocks by a distance exceeding the clipping
    # window. A roundoff difference on a boundary has the same clipped cost.
    key = (q-q.min())+index*(np.ptp(q)+2.*cap+1.)
    if not np.isfinite(key).all() or np.any(key[1:]<key[:-1]):
        raise ValueError("Unrepresentable sorting keys")
    left = np.searchsorted(key,key-cap).clip(start,end)
    right = np.searchsorted(key,key+cap,side="right").clip(start,end)
    def cumulative(u):
        return np.r_[0.,np.cumsum(u,dtype=float)]
    a,b = cumulative(v),cumulative(v*q)
    numerator = (cap*((a[end]-a[right])-(a[left]-a[start]))
                 +(b[right]-b[left])-q*(a[right]-a[left]))
    total = a[end]-a[start]
    if (total<=0.).any():
        raise ArithmeticError("Group mass underflow")
    d = numerator/total
    d[start+1==end] = 0.
    x = np.empty_like(d)
    x[ix] = d
    if (not np.isfinite(x).all() or abs(x).max()>cap+1.e-7 or
            np.max(abs(np.add.reduceat(v*d,np.flatnonzero(start==np.arange(len(p))))))
            >1.e-6*max(1.,v.max())):
        raise ArithmeticError("Pair correction failed conservation")
    return x


def gap(event,action,reference):
    """Equal row weights. Return per-event worst paired excess and mean translation."""
    z,r = np.asarray(action,float),np.asarray(reference,float)
    aligned(event,z,r)
    event=np.asarray(event)
    _,k,n=np.unique(event,return_inverse=True,return_counts=True)
    starts=np.r_[0,np.cumsum(n)[:-1]]
    block=np.repeat(np.arange(len(n)),n)
    u,v=z[np.lexsort((-z,event))],r[np.lexsort((-r,event))]
    sums=segmented(u-v,starts[block])
    total=np.bincount(k,weights=z-r)
    high=np.maximum(0.,np.maximum.reduceat(sums,starts))
    worst=(2.*high-total)/n
    translate=abs(total)/n
    if (worst<translate-1.e-8).any():
        raise ArithmeticError("Invalid convex-order discrepancy")
    return n,np.maximum(translate,worst),translate


@dataclass
class SiteMap:
    codes: np.ndarray
    offset: np.ndarray

    def predict(self,codes):
        keys=np.asarray(codes)
        if keys.ndim!=1 or not np.issubdtype(keys.dtype,np.integer):
            raise ValueError("Need integer station keys")
        pos=np.searchsorted(self.codes,keys).clip(0,len(self.codes)-1)
        present=self.codes[pos]==keys
        return np.where(present,self.offset[pos],0.),present


def mapping(site,w,target,ridge=30.):
    w,target=np.asarray(w,float),np.asarray(target,float)
    aligned(site,w,target)
    if (w<=0.).any() or not np.isfinite(w.sum()) or ridge<0. or not np.isfinite(ridge):
        raise ValueError("Invalid shrinkage")
    w=w/w.mean()
    codes,j=np.unique(site,return_inverse=True)
    mu=np.bincount(j,weights=w*target)/(ridge+np.bincount(j,weights=w))
    return SiteMap(codes,mu)


def corrections(ix,test,keys,w,event,p,y,extra):
    """The event movement uses predictions only. The supervised control uses y."""
    w=w/w.mean()
    d=reversible(event[ix],p,w)
    k=keys["site"]
    def estimate(code,target):
        return mapping(code[ix],w,target).predict(code[test])
    offset,seen=estimate(k,d)
    observed,_=estimate(k,(y-p).clip(-.35,.35))
    result={"site":offset,"label":observed}
    info={"unknown":int((~seen).sum()),"target":np.average(abs(d),weights=w),
          "projected":abs(offset).mean()}
    if extra:
        _,inverse=np.unique(event[ix],return_inverse=True)
        mu=np.bincount(inverse,weights=w*p)/np.bincount(inverse,weights=w)
        result["uncapped"]=estimate(k,mu[inverse]-p)[0]
        for name in ("instrument","metadata"):
            value,known=estimate(keys[name],d)
            result[name]=value
            info["unknown_"+name]=int((~known).sum())
    return result,info


def variants(prefix,continuous,p,grid,offsets,extra):
    from experiments.local_direction import snap
    d,e=offsets["site"],offsets["label"]
    def use(add):
        return snap(continuous+add,grid)
    result={prefix:use(.25*d),prefix+"_label":use(.25*e),prefix+"_both":use(.125*(d+e))}
    if extra:
        result.update({prefix+"_"+k:use(.25*offsets[k]) for k in ("instrument","metadata","uncapped")})
        result.update(P43_half=use(.5*d),P43_eighth=use(.125*d),P43_after=use(0.)+.25*d,
                      P43_site=snap(p+.25*d,grid))
    return result
