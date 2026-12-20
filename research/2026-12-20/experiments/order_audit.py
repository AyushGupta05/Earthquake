"""Exact empirical cost of the most adverse monotone table at a fixed expected bill.

Works only on the supplied (weighted) calibration population. No model assumption
is required for the bound on that population. Generalization is a separate question.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Vertex:
    bill: float
    excess: float
    prefixes: np.ndarray


@dataclass
class Boundary:
    lower: float
    upper: float
    slope: float
    intercept: float
    iterations: int


class Envelope:
    def __init__(self,score,bill,excess,baseline=0.):
        """Rows are arbitrary. Columns are bought left to right at each score.

        Provide already weighted price and loss increments for each piece.
        The zero-purchase measured excess (including free steps) is baseline.
        """
        s,p,h=[np.asarray(v,dtype=float) for v in (score,bill,excess)]
        if (s.ndim!=1 or p.ndim!=2 or p.shape!=h.shape or len(s)!=len(p)
                or not p.size or not all(np.isfinite(v).all() for v in (s,p,h))
                or (p<0).any() or (h[p==0]!=0).any() or not np.isfinite(baseline)):
            raise ValueError("Invalid score, cost or increment matrix")
        use=p.sum(axis=1)>0.
        self.K=p.shape[1]
        order=np.flatnonzero(use)
        order=order[np.argsort(-s[order],kind="stable")]
        index=np.r_[0,1+np.flatnonzero(np.diff(s[order]))] if len(order) else np.empty(0,int)
        self.scores=s[order[index]]
        def sums(x):
            out=np.zeros((self.K,len(index)+1))
            if len(index):
                np.cumsum(np.add.reduceat(x[order],index,axis=0).T,axis=1,out=out[:,1:])
            return out
        self.bill=sums(p)
        self.excess=sums(h)
        self.base=float(baseline)
        self.maximum=float(self.bill[:,-1].sum())
        self.slope=max(0.,float(np.max(np.divide(h,p,out=np.zeros_like(h),where=p>0))))
        self.zeros=Vertex(0.,0.,np.zeros(self.K,int))
        self._peak=None

    def support(self,slope):
        """Maximize measured loss minus slope times nominal bill in O(rows x prices)."""
        if not np.isfinite(slope) or slope<0.:
            raise ValueError("Only nonnegative slopes")
        v=self.excess-slope*self.bill
        for k in range(self.K-2,-1,-1):
            v[k]+=np.maximum.accumulate(v[k+1])
        ptr=v.shape[1]
        idx=np.empty(self.K,int)
        for k in range(self.K):
            idx[k]=np.argmax(v[k,:ptr])
            ptr=idx[k]+1
        rows=np.arange(self.K)
        return Vertex(float(self.bill[rows,idx].sum()),float(self.excess[rows,idx].sum()),idx)

    @property
    def peak(self):
        if self._peak is None:
            self._peak=self.support(0.)
        return self._peak

    def boundary(self,budget=None,loss=None):
        """For fixed budget, bound the exact worst excess including the base.

        For fixed allowable loss (including base), bound the largest safe budget.
        The latter is used only if even the zero-price movement meets the target.
        Return a conservative side of the pair when deploying a budget.
        """
        if (budget is None)==(loss is None):
            raise ValueError("Provide exactly one boundary condition")
        a,b=self.zeros,self.peak
        invert=loss is not None
        if invert:
            if not np.isfinite(loss) or loss<self.base:
                raise ValueError("Baseline itself violates the requirement")
            target=float(loss-self.base)
            if target>=b.excess:
                return Boundary(self.maximum,self.maximum,0.,self.base+b.excess,0)
        else:
            if not np.isfinite(budget) or budget<0:
                raise ValueError("Invalid bill")
            target=float(budget)
            if target>=b.bill:
                return Boundary(self.base+b.excess,self.base+b.excess,0.,self.base+b.excess,0)
        if target==0.:
            value=0. if invert else self.base
            return Boundary(value,value,self.slope,self.base,0)
        scale=max(1.,self.maximum if invert else abs(self.base)+abs(b.excess))
        low,high=-np.inf,np.inf
        dual=None
        for iteration in range(1,97):
            if b.bill<=a.bill or b.excess<=a.excess:
                raise ArithmeticError("Invalid support bracket")
            slope=(b.excess-a.excess)/(b.bill-a.bill)
            z=self.support(slope)
            line=z.excess-z.bill*slope
            if invert:
                upper=a.bill+(target-a.excess)/slope
                lower=(target-line)/slope
            else:
                lower=self.base+a.excess+slope*(target-a.bill)
                upper=self.base+line+slope*target
            if (invert and lower>low) or (not invert and upper<high):
                dual=slope,line+self.base
            low,high=max(low,lower),min(high,upper)
            if high<low-1.e-9*scale:
                raise ArithmeticError("Impossible primal-dual gap")
            if high-low<=2.e-10*scale:
                return Boundary(max(0.,low) if invert else low,max(low,high),*dual,iteration)
            if (z.bill<=a.bill or z.bill>=b.bill or z.excess<=a.excess or z.excess>=b.excess):
                raise ArithmeticError("Support did not refine a separated bracket")
            if (z.excess if invert else z.bill)<=target:
                a=z
            else:
                b=z
        raise ArithmeticError("Support search did not converge")


def from_calibration(c,y,w):
    y=np.asarray(y,dtype=float)
    w=np.asarray(w,dtype=float)
    if (w.shape!=c.free.shape or y.shape!=w.shape or not np.isfinite(w).all()
            or (w<=0.).any() or not np.isfinite(y).all()):
        raise ValueError("Invalid labels or weights")
    w=w/w.sum()
    start=c.reference+c.free-y
    offset=float(np.sum(w*(abs(start)-abs(c.reference-y))))
    # Clip each chord to the actual piece length. This also forces a
    # zero increment exactly for columns of zero length after clipping.
    end=start[:,None]+np.cumsum(c.sizes,axis=1)
    labels=np.clip(abs(end)-abs(end-c.sizes),-c.sizes,c.sizes)
    return Envelope(c.score,w[:,None]*c.sizes*c.prices,w[:,None]*labels,offset)
