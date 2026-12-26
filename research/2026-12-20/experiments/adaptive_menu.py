"""P31. Simultaneous regret relative to every fixed expert mixture, with order."""
from dataclasses import dataclass

import numpy as np

from experiments.price_core import bracket

RATIO = 2.**np.arange(13)
GRID = np.r_[(RATIO-1.)/(RATIO+1.),1.]
RATES = 2.**(-np.arange(1,15))
SHARE = 1.e-10


def validate(grid):
    g = np.asarray(grid,float)
    if (g.ndim!=1 or len(g)<2 or not np.isfinite(g).all() or g[0]!=0. or g[-1]!=1.
            or np.any(np.diff(g)<=0.)):
        raise ValueError("Need distinct increasing prices from zero to one")
    return g


def interpolate(grid,z,q):
    g = validate(grid)
    price = np.atleast_1d(np.asarray(q,float))
    if (price.ndim!=1 or not np.isfinite(price).all() or z.ndim!=2 or z.shape[1]!=len(g)
            or not np.isfinite(z).all() or np.any((price<0.)|(price>1.))):
        raise ValueError("Check price and menu dimensions")
    j = np.searchsorted(g,price,side="right").clip(1,len(g)-1)
    s = (price-g[j-1])/(g[j]-g[j-1])
    return z[:,j-1]*(1.-s)+z[:,j]*s


def repair(x,t,grid,importance):
    """Use the exact high-only endpoint. Its low-label projection has zero mass."""
    g = validate(grid)
    w = np.asarray(importance,float)
    x = np.asarray(x,float)
    if (x.ndim!=2 or x.shape[1]!=len(g) or not np.isfinite(t)
            or w.shape!=g.shape or not np.isfinite(w).all() or (w<=0.).any()):
        raise ValueError("Check raw menu, threshold and positive importance")
    a,b = w[:-1]*(1.-g[:-1]),w*(1.+g)
    hi = bracket(x,t,b,b)
    low = bracket(x[:,:-1],t,a,a)
    # Continuous limit as the last low weight goes to zero.
    lo = np.column_stack((low,np.maximum(low[:,-1],x[:,-1])))
    if (hi>lo+1.e-9).any():
        raise ArithmeticError("Projection comparison failed")
    return np.maximum(np.minimum(t,lo),hi)


def gradient(x,z,y,t,grid):
    """Sum the linearized excesses over a block. Ties at T have derivative -1."""
    truth = np.asarray(y,float)
    if (truth.shape!=(len(x),) or not np.isfinite(truth).all()
            or z.shape!=(len(x),len(grid))):
        raise ValueError("Labels and forecasts differ")
    c = 1.+np.where((truth>=t)[:,None],grid,-grid)
    sign = np.sign(z-truth[:,None])
    sign[(truth==t)[:,None] & (z==t)] = -1.
    d = c*sign
    base = x[:,[0]]
    return np.sum(d*(z-base),axis=0)[:,None]-np.einsum("ij,ik->jk",d,x-base,optimize=False)


@dataclass
class Exposure:
    mixture: np.ndarray
    raw: np.ndarray
    ordered: np.ndarray
    importance: np.ndarray
    round: int


class Learner:
    """One prediction rule per feedback block. No label enters publish()."""

    def __init__(self,t,prior,grid=GRID,rates=RATES,share=SHARE,ordered=True):
        self.grid = validate(grid).copy()
        self.rates = np.asarray(rates,float).copy()
        p = np.asarray(prior,float)
        if (p.ndim!=1 or not len(p) or not np.isfinite(p).all() or (p<=0.).any()
                or not np.isfinite(t) or not 0.<share<1. or self.rates.ndim!=1
                or not len(self.rates) or not np.isfinite(self.rates).all()
                or np.any((self.rates<=0.)|(self.rates>.5))):
            raise ValueError("Invalid prior, threshold or learning rates")
        self.t,self.share,self.ordered = float(t),share,ordered
        self.prior = p/p.sum()
        size = (len(self.grid),len(p),len(self.rates))
        self.initial = np.broadcast_to(self.prior[None,:,None]/(size[0]*size[2]),size).copy()
        if not np.isfinite(self.initial).all() or np.min(self.initial)<=0.:
            raise ValueError("Prior is outside numeric range")
        self.capital = self.initial.copy()
        self.scale = 1.
        self.total,self.quad,self.residual = (np.zeros(size[:2]) for _ in range(3))
        self.debit = 0.
        self.blocks = 0
        self.maximum_violation = -np.inf

    def publish(self,x):
        """The current forecast acts independently on each row of x."""
        x = np.asarray(x,float)
        if (x.ndim!=2 or x.shape[1]!=len(self.prior) or not len(x)
                or not np.isfinite(x).all()):
            raise ValueError("Check expert matrix")
        w = np.einsum("ijk,k->ij",self.capital,self.rates,optimize=False)
        importance = w.sum(axis=1)
        mixing = w/importance[:,None]
        raw = np.einsum("ik,jk->ij",x,mixing,optimize=False)
        z = repair(raw,self.t,self.grid,importance) if self.ordered else raw
        return Exposure(mixing,raw,z,importance,self.blocks)

    def update(self,x,view,y):
        if view.round!=self.blocks:
            raise ValueError("Already updated or stale forecasts")
        g = gradient(x,view.ordered,y,self.t,self.grid)
        c = view.importance[:,None]*view.mixture
        check = float((g*c).sum()/c.sum())
        self.maximum_violation = max(check,self.maximum_violation)
        if not np.isfinite(g).all() or check>1.e-9+1.e-12*len(x):
            raise ArithmeticError("Linearized excess above aggregate bound")
        old = self.scale
        self.scale = max(old,float(np.max(abs(g))))
        k = old/self.scale
        self.total += g
        self.quad += old*(g/self.scale)**2
        self.residual += (1.-k)*g
        wealth = self.capital*(1.+(g/self.scale)[:,:,None]*self.rates)
        if k!=1.:
            wealth = self.initial*(wealth/self.initial)**k
        self.capital = (1.-self.share)*wealth+self.share*self.initial
        if (not np.isfinite(self.capital).all() or (self.capital<=0.).any()
                or self.capital.sum()>1.+1.e-8):
            raise ArithmeticError("Wealth conservation failure")
        self.debit -= self.scale*np.log1p(-self.share)
        self.blocks += 1
        return g

    def bound(self):
        values = ((self.scale*(-np.log(self.initial))+self.debit)/self.rates+
                  self.quad[:,:,None]*self.rates+self.residual[:,:,None])
        if np.any(values<self.total[:,:,None]-1.e-7) or np.any(
                np.abs(self.residual)>self.scale-1.+1.e-8):
            raise ArithmeticError("Capital certificate contradicted by gradients")
        return values.min(axis=-1)
