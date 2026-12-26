"""P42. Estimate catalogue resolution from the training panel, then move and snap."""
from dataclasses import dataclass
import numpy as np

from experiments.local_direction import snap

FIXED={"P42_eighth":.125,"P42_quarter":.25,"P42_half":.5,"P42_full":1.}


def adjust(pool,direction,snap_to,mean,high):
    pool,direction = np.asarray(pool,float),np.asarray(direction,float)
    if (pool.ndim!=1 or pool.shape!=direction.shape or not np.isfinite(pool).all()
        or not np.isfinite(direction).all() or snap_to not in (0,10,100,1000)
        or not np.isfinite([mean,high]).all() or min(mean,high)<-1.e-11):
        raise ValueError("Inconsistent forecast or local gains")
    a,b = max(mean,0.),max(high,0.)
    share = a/(a+b) if a+b>0. else 0.
    step = direction-pool
    def policy(k):
        return snap(pool+k*step,snap_to)
    return dict(P42=policy(.5*share),P42_continuous=pool+.5*share*step,
            P42_first=snap(pool,snap_to)+.5*share*step,
            P42_share=policy(share),P42_double=policy(2.*share),
            **{k:policy(s) for k,s in FIXED.items()})


@dataclass
class Interval:
    left: float
    right: float
    minimum: float
    start: float
    end: float
    slope: float


def interval(y,p,q,r1,r2,strict):
    """Sublevel interval (endpoints may be open), jointly vs two fixed comparators."""
    y,p,q,r1,r2 = (np.asarray(a,dtype=float) for a in (y,p,q,r1,r2))
    if (not y.size or y.ndim!=1 or any(y.shape!=a.shape or not np.isfinite(a).all()
            for a in (y,p,q,r1,r2))):
        raise ValueError("Need aligned, finite predictions")
    diff=q-p
    error=abs(y-p)
    # Center the two sums to avoid cancellation with the original MAE.
    excess=max((error-abs(y-r1)).mean(),(error-abs(y-r2)).mean())
    if (p==r1).all() or (p==r2).all():
        excess=max(excess,0.)
    crossing=np.divide(y-p,diff,out=np.zeros_like(y),where=diff!=0.)
    slope=np.where(crossing>0.,-abs(diff),abs(diff)).mean()
    middle=(crossing>0.)&(crossing<1.)
    at,indices=np.unique(crossing[middle],return_inverse=True)
    jumps=2.*np.bincount(indices,weights=abs(diff[middle]))/len(y)
    grid=np.r_[0.,at,1.]
    price=np.r_[excess,excess+np.cumsum(np.diff(grid)*np.r_[slope,slope+np.cumsum(jumps)])]
    if abs(price[-1]-excess-(abs(q-y)-error).mean())>1.e-10:
        raise ArithmeticError("End of broken line disagrees with direct cost")
    def at_zero(j,k):
        u=price[j]/(price[j]-price[k])
        return float(grid[j]+u*(grid[k]-grid[j]))
    ids=np.flatnonzero(price<0. if strict else price<=0.)
    left=right=np.nan
    if len(ids):
        lo,hi=ids[0],ids[-1]
        left=0. if not lo else at_zero(lo,lo-1)
        right=1. if hi==len(grid)-1 else at_zero(hi,hi+1)
    return Interval(left,right,float(price.min()),float(excess),float(price[-1]),float(slope))


def admissible(y,high,origin,target,r,p):
    high=np.asarray(high)
    if high.dtype.kind!="b" or high.shape!=np.shape(y) or not high.any():
        raise ValueError("Require a nonempty high-label mask")
    a=interval(y,origin,target,r,p,False)
    b=interval(y[high],origin[high],target[high],r[high],p[high],True)
    ok=False
    l=h=np.nan
    if np.isfinite([a.left,a.right,b.left,b.right]).all():
        l,h=max(a.left,b.left),min(a.right,b.right)
        if l<=h:
            z=origin+.5*(h+l)*(target-origin)
            da=abs(z-y)-abs(r-y)
            db=abs(z-y)-abs(p-y)
            ok=bool(max(da.mean(),db.mean())<=1.e-13 and
                    max(da[high].mean(),db[high].mean())<0.)
    data=dict(admissible=ok,left=l,right=h,width=h-l if ok else 0.)
    for title,measure in (("all",a),("high",b)):
        data.update({title+"_"+k:v for k,v in vars(measure).items()})
    return data
