"""Single-stream causal decision using no labels or other stations.

The internal units are probability-weighted absolute losses for money,
forecast units for movements and one-based indices in docs/online.md.
Here prices and priorities have zero-based indices, with priority zero first.
"""
from dataclasses import dataclass
import numpy as np


BREAKS=np.array([1.e-5,1.e-4,1.e-3,.01,.05,.2])
PRIORITIES=1+len(BREAKS)


def priority(score):
    s=np.asarray(score,dtype=float)
    if not np.isfinite(s).all() or (s<0).any() or (s>1).any():
        raise ValueError("Invalid exceedance score")
    return (len(BREAKS)-np.searchsorted(BREAKS,s,side="right")).astype(np.int32)


def parameters(prices,m,gamma):
    c=np.array(prices,dtype=float,copy=True)
    if (c.ndim!=1 or not c.size or not np.isfinite(c).all() or c[0]<=0
            or (np.diff(c)<=0).any() or not isinstance(m,(int,np.integer)) or m<1
            or not 0<=gamma<=1):
        raise ValueError("Invalid ascending positive prices, priorities or fraction")
    increments=np.diff(np.r_[0.,c])
    a=-np.diff(np.r_[1./c,0.])
    h=np.sum(increments/c)
    alpha=1./(m*h)
    return c,increments,a,alpha*gamma


def cost(prices,sizes,movement):
    return np.sum(prices*np.clip(movement-(np.cumsum(sizes)-sizes),0.,sizes))


def admissible(prices,dc,capacity,constant,breaks,required,cash):
    """Endpoints using the breakpoints of the convex money requirement."""
    active=breaks.ravel()
    top=float(capacity.sum())
    if required>top+1.e-9:
        raise ArithmeticError("No action with sufficient priority coverage")
    start=np.clip(required,0.,top)
    knots=np.unique(np.r_[start,capacity.cumsum().clip(start,top),active.clip(start,top),top])
    bill=[]
    for x in knots:
        bill.append(cost(prices,capacity,x)+constant+
                    np.sum(np.maximum(breaks-x,0.)*dc)-cash)
    v=np.array(bill)
    eps=2.e-11*max(1.,cash)
    good=np.flatnonzero(v<=eps)
    if not len(good):
        raise ArithmeticError(f"No feasible action, residual {v.min()}")
    def edge(i,j):
        if j<0 or j==len(v) or v[i]>=0.:
            return knots[i]
        return knots[i]+(knots[j]-knots[i])*v[i]/(v[i]-v[j])
    return edge(good[0],good[0]-1),edge(good[-1],good[-1]+1)


@dataclass
class Step:
    movement: float
    paid: float
    required: float
    lower: float
    upper: float
    reserve: float
    cash: float


class Stream:
    """Small reference implementation. Each step returns the full viability interval."""
    def __init__(self,prices,m=PRIORITIES,gamma=1.):
        self.c,self.dc,self.a,self.beta=parameters(prices,m,gamma)
        self.m=m
        self.money=0.
        self.cash=0.
        self.unspent=np.zeros((m,len(self.c)))
        self.gain=np.zeros(m)

    @property
    def opt(self):
        return ((self.money-self.unspent)*self.a).sum(axis=1)

    @property
    def saturated(self):
        return self.opt[:,None]+np.cumsum((self.unspent*self.a)[:,::-1],axis=1)[:,::-1]

    @property
    def reserve(self):
        return np.sum(self.dc*np.maximum(0.,self.beta*self.saturated-self.gain[:,None]))

    def step(self,rank,credit,sizes,target):
        d=np.array(sizes,dtype=float,copy=True)
        if (not isinstance(rank,(int,np.integer)) or not 0<=rank<self.m or
                d.shape!=self.c.shape or not np.isfinite(d).all() or (d<0).any()
                or not np.isfinite([credit,target]).all() or credit<0. or target<0.):
            raise ValueError("Invalid arrival")
        self.cash+=credit
        self.money+=credit
        self.unspent+=credit
        self.unspent[rank:]=np.maximum(0.,self.unspent[rank:]-np.cumsum(self.c*d))
        deficit=self.beta*self.saturated-self.gain[:,None]
        fixed=np.sum(self.dc*np.maximum(deficit[:rank],0.))
        required=max(0.,np.max(self.beta*self.opt[rank:]-self.gain[rank:]))
        lower,upper=admissible(self.c,self.dc,d,fixed,deficit[rank:],required,self.cash)
        move=float(np.clip(target,lower,upper))
        paid=cost(self.c,d,move)
        self.cash=max(0.,self.cash-paid)
        self.gain[rank:]+=move
        if self.cash+1.e-9<self.reserve or (self.gain+1.e-9<self.beta*self.opt).any():
            raise ArithmeticError("Unviable state")
        return Step(move,paid,required,lower,upper,self.reserve,self.cash)


def from_histograms(pool,reference,t,rule,stream):
    """Apply P12 to one forecast using only the current prefix and earlier state.

    Supply a one-row probability distribution (UniformBins), the original
    scalar reference median, a P11 Policy and a Stream per station/deadline.
    """
    from experiments.quantile_rule import calibration
    if pool.n!=1 or stream.m!=PRIORITIES:
        raise ValueError("One forecast and the standard priorities required")
    detail=calibration(pool,np.array([reference]),t)
    if not np.array_equal(stream.c,detail.prices):
        raise ValueError("Incompatible prices")
    target=np.sum(detail.sizes*rule.fraction(detail.score))
    trace=stream.step(priority(detail.score)[0],.25*detail.credit[0],detail.sizes[0],target)
    return min(detail.cap[0],reference+detail.free[0]+trace.movement),trace
