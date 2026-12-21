"""A label-free decoder and exact empirical optimization on a grid of fractions.

The fractions are discretized. The fitted cut positions and the issued predictions
use real coordinates. Each orientation has its own monotone sequence of cuts.
"""
from dataclasses import dataclass

import numpy as np


LOW,HIGH = -1.,10.


def vectors(*inputs):
    args = [np.asarray(v,float) for v in inputs]
    if any(z.ndim!=1 or z.shape!=args[0].shape or not np.isfinite(z).all() for z in args):
        raise ValueError("Supply aligned finite vectors")
    return args


def pairs(a,b):
    a,b = vectors(a,b)
    if np.any((np.minimum(a,b)<LOW)|(np.maximum(a,b)>HIGH)):
        raise ValueError("Input outside the prediction domain")
    return a,b


def fractions(steps,prior):
    if not isinstance(steps,int) or not 1<=steps<=128 or not 0.<=prior<=1.:
        raise ValueError("Invalid mesh or prior")
    return np.unique(np.r_[np.linspace(0.,1.,steps+1),prior])


def ladder(lo,hi,t):
    z = lo[:,None]+(hi-lo)[:,None]*t
    z = np.clip(z,lo[:,None],hi[:,None])
    z[:,-1] = hi
    return z


@dataclass(frozen=True)
class Direction:
    levels: np.ndarray
    left: np.ndarray
    right: np.ndarray
    gain: float

    def __post_init__(self):
        grid = np.asarray(self.levels)
        if (grid.ndim!=1 or len(grid)<2 or grid[0]!=0. or grid[-1]!=1.
                or not np.all(np.diff(grid)>0.) or not np.isfinite(self.gain)):
            raise ValueError("Missing endpoints or unordered fractions")
        for z in (self.left,self.right):
            if (np.shape(z)!=(len(grid)-1,) or not np.isfinite(z).all()
                    or z[0]>HIGH or z[-1]<LOW or np.any(np.diff(z)>0.)):
                raise ValueError("Cuts must be nonincreasing")
        if np.any(self.left>self.right):
            raise ValueError("Inconsistent extremal cuts")

    def evaluate(self,lo,hi):
        lo,hi = pairs(lo,hi)
        if np.any(lo>hi):
            raise ValueError("Need sorted endpoints")
        z = ladder(lo,hi,self.levels[1:])
        def output(cuts):
            return np.maximum(lo,np.minimum(z,cuts).max(1))
        return output(self.left),output(self.right)

    def export(self):
        return dict(levels=self.levels.tolist(),left=self.left.tolist(),
                    right=self.right.tolist(),gain=float(self.gain))


def solve(lo,hi,y,w,levels,prior,beta):
    """Maximize savings vs lo. Prefix-value arrays give the two extremal paths."""
    lo,hi = pairs(lo,hi)
    y,w,prior,_ = vectors(y,w,prior,lo)
    t = np.asarray(levels,float)
    if (t.ndim!=1 or len(t)<2 or t[0]!=0. or t[-1]!=1. or not np.all(np.diff(t)>0.)
            or (hi<=lo).any() or not 0.<=beta<=1. or (w<=0.).any()
            or not np.isfinite(w.sum())):
        raise ValueError("Invalid interval, loss, or grid")
    if len(lo)==0:
        return Direction(t,np.full(len(t)-1,LOW),np.full(len(t)-1,HIGH),0.)
    z = ladder(lo,hi,t)
    norm = w.sum()
    weights = w/norm
    targets = np.stack((y,prior),axis=1).clip(lo[:,None],hi[:,None])
    knots,inv = np.unique(np.r_[LOW,HIGH,z.ravel(),targets.ravel()],return_inverse=True)
    labels = inv[2+z.size:].reshape(-1,2)
    step = inv[2:2+z.size].reshape(z.shape)
    length = np.diff(knots)
    def masses(ix):
        return np.bincount(ix,weights=weights,minlength=len(knots))
    scores = []
    prev = step[:,0]
    start = masses(prev)*(1.+beta)
    for j in range(1,len(t)):
        end = step[:,j]
        stop = masses(end)*(1.+beta)
        # The saving grows at +w before a label and at -w thereafter,
        # and is constant outside this row's adjacent fractional endpoints.
        slope = start+stop-2.*masses(np.clip(labels[:,0],prev,end))
        if beta:
            slope -= (2.*beta)*masses(np.clip(labels[:,1],prev,end))
        v = np.empty(len(knots))
        v[0] = 0.
        np.cumsum(np.cumsum(slope[:-1])*length,out=v[1:])
        if scores:
            v += np.maximum.accumulate(scores[-1][::-1])[::-1]
        scores.append(v)
        prev,start = end,stop
    # Previous cuts must be at least as large as subsequent cuts. The
    # smallest and largest maximizing indices are monotone in this bound.
    l,r = 0,0
    left,right = [],[]
    tol = 2.e-12*(HIGH-LOW)
    for v in reversed(scores):
        l += int(np.argmax(v[l:]>=v[l:].max()-tol))
        r = len(v)-1-int(np.argmax(v[r:][::-1]>=v[r:].max()-tol))
        left.append(knots[l])
        right.append(knots[r])
    best = float(scores[-1].max())
    rule = Direction(t,np.asarray(left[::-1]),np.asarray(right[::-1]),best*norm)
    for value in rule.evaluate(lo,hi):
        realized = np.sum(weights*(abs(lo-y)-abs(value-y)+beta*(abs(lo-prior)-abs(value-prior))))
        if abs(realized-best)>tol*(len(t)+1):
            raise ArithmeticError("Fitted thresholds disagree with the absolute loss")
    return rule


@dataclass(frozen=True)
class Potential:
    up: Direction
    down: Direction

    def extremes(self,a,b):
        a,b = pairs(a,b)
        small,big = a.copy(),a.copy()
        for ix,part in ((a<b,self.up),(b<a,self.down)):
            lo,hi = np.minimum(a[ix],b[ix]),np.maximum(a[ix],b[ix])
            small[ix],big[ix] = part.evaluate(lo,hi)
        return small,big

    def predict(self,a,b):
        l,h = self.extremes(a,b)
        return l+.5*(h-l)

    def export(self):
        return dict(up=self.up.export(),down=self.down.export())

    @classmethod
    def restore(cls,data):
        def one(z):
            return Direction(*(np.asarray(z[k],float) for k in ("levels","left","right")),z["gain"])
        return cls(one(data["up"]),one(data["down"]))


def train(a,b,y,w,fraction,beta,steps=16):
    a,b = pairs(a,b)
    y,w,_ = vectors(y,w,a)
    if not len(a) or np.any(w<=0.):
        raise ValueError("Need calibration observations with positive weights")
    prior = a+fraction*(b-a)
    lo,hi = np.minimum(a,b),np.maximum(a,b)
    def fit(ix,share):
        return solve(lo[ix],hi[ix],y[ix],w[ix],fractions(steps,share),prior[ix],beta)
    return Potential(fit(a<b,fraction),fit(b<a,1.-fraction))
