"""Continuous hindsight frontier for every scalar shrinkage of a protected direction."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Path:
    scale: np.ndarray
    price: np.ndarray
    high: float
    right_slope: float

    def match(self,limit):
        """Return the largest step with mean increase <= limit, hence best high error."""
        if not np.isfinite(limit):
            raise ValueError("Invalid mean error limit")
        k=np.flatnonzero(self.price<=limit+1.e-13)
        if not len(k):
            return np.nan,np.nan
        i=k[-1]
        if i+1==len(self.price):
            return 1.,float(self.high)
        diff=self.price[i+1]-self.price[i]
        z=np.clip((limit-self.price[i])/diff,0.,1.)
        s=self.scale[i]+z*(self.scale[i+1]-self.scale[i])
        return float(s),float(s*self.high)


def build(y,r,a,t):
    r,a,y=map(lambda x:np.asarray(x,float),(r,a,y))
    if (r.ndim!=1 or not len(r) or a.shape!=r.shape or y.shape!=r.shape
            or not np.isfinite([r,a,y]).all() or not np.isfinite(t) or (a<r-1.e-12).any()
            or ((a>r)&(a>t+1.e-12)).any() or not (y>=t).any()):
        raise ValueError("Expected finite complete upward direction below the tail cutoff")
    d=np.maximum(0.,a-r)
    high=-d[y>=t].mean()
    ratio=np.zeros_like(r)
    np.divide(y-r,d,out=ratio,where=d>0.)
    right=(d.sum()-2.*d[ratio>0.].sum())/len(y)
    mid=(ratio>0.)&(ratio<1.)
    ix=np.argsort(ratio[mid],kind="stable")
    q=ratio[mid][ix]
    distinct,first=np.unique(q,return_index=True)
    jumps=2.*np.add.reduceat(d[mid][ix],first)/len(y) if len(q) else np.empty(0,float)
    slope=np.r_[right,right+np.cumsum(jumps)]
    grid=np.r_[0.,distinct,1.]
    price=np.r_[0.,np.cumsum(np.diff(grid)*slope)]
    observed=abs(y-a)-abs(y-r)
    if (abs(price[-1]-observed.mean())>1.e-10 or abs(high-observed[y>=t].mean())>1.e-10):
        raise ArithmeticError("Cost integral differs from the endpoint")
    return Path(grid,price,high,right)
