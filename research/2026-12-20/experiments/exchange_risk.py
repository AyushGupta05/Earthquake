"""P145. Cross-sequence residual replacement without forming any pairs.

The arrays A, D and C index a magnitude threshold and a trial decision.
An all-record column of thresholds is supplied automatically as row zero.
Use actual (unrenormalized) weights for the fixed-weight population identity.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Table:
    raw: np.ndarray
    shift: np.ndarray
    covariance: np.ndarray
    groups: int

    def at(self, ordinary, high):
        if not (0 <= ordinary <= 1 and 0 <= high <= 1):
            raise ValueError("Expected two coefficients in [0,1]")
        return self.raw[[0,-1]] + np.array([ordinary,high])[:,None]*self.shift[[0,-1]]


def _prefix(x):
    return np.concatenate((np.zeros_like(x[:1]),np.cumsum(x,axis=0)),axis=0)


class _Donors:
    """Integrate gains over a suffix of ordered residuals for each recipient."""

    def __init__(self, u, w, thresholds, groups=None):
        n = len(w)
        if groups is None:
            self.order = np.argsort(u,kind="stable")
            self.key = u[self.order]
            self.first = self.last = None
        else:
            # Work with integer insertion ranks. Adding a group-dependent
            # offset to a floating-point residual could destroy label ties.
            self.first = groups*(n+1)
            self.order = np.lexsort((u,groups))
            rank = np.argsort(np.argsort(u,kind="stable"))
            self.key = (self.first+rank)[self.order]
            self.last = np.searchsorted(self.key,self.first+n)[:,None]
        self.u = u[self.order,None]
        self.w = w[self.order,None]
        self.mass = _prefix(self.w)
        self.moment = _prefix(self.w*self.u)
        if groups is not None:
            begin = np.searchsorted(self.key,self.first)[:,None]
            self.local_size = self.mass[self.last,0]-self.mass[begin,0]
        self.start = self.bounds(thresholds)

    def bounds(self, v):
        key = v if self.first is None else self.first[:,None]+v
        return np.searchsorted(self.key,key,side="left")

    def intervals(self, left, right):
        a = self.bounds(left)
        b = self.bounds(right)
        return (np.maximum(a,self.start),np.maximum(b,self.start)),a,b

    def changes(self, observed, pieces, intervals, multiplier=None):
        # The three parts of a signed absolute-error contrast are a negative
        # plateau, a ramp and a positive plateau, reversed for a downward move.
        if multiplier is None:
            mass,moment = self.mass,self.moment
            def take(v,i):
                return v[i,0]
        else:
            if self.first is not None:
                raise ValueError("Multiplier is only needed on all donors")
            w = self.w*multiplier[self.order]
            mass,moment = _prefix(w),_prefix(w*self.u)
            def take(v,i):
                return np.take_along_axis(v,i,axis=0)
        a,b = intervals
        left,right = take(mass,a),take(mass,b)
        total = mass[-1] if self.last is None else mass[self.last,0]
        sign,width,slope,center = pieces
        crossed = width*((total-right)-(left-take(mass,self.start)))
        crossed += slope*(take(moment,b)-take(moment,a))-center*(right-left)
        size = total if self.last is None else self.local_size
        return sign*crossed-size*observed


def table(y,weights,sequence,p,scale,r,actions,thresholds):
    """Exact sums with all within-sequence donors left at the observed label.

    Input weights are used as given. For the convex mixture in the experiments,
    the caller sets their sum equal to the number k of distinct sequences.
    Time O(n log n * (levels + choices) + n * levels * choices), with no
    dependence on the number of cross-sequence pairs in memory.
    """
    y,w,p,d,r,q,levels = [np.asarray(x,float) for x in
                         (y,weights,p,scale,r,actions,thresholds)]
    seq = np.asarray(sequence)
    n = y.size
    if (not n or any(x.shape!=(n,) for x in (y,w,p,d,r,seq))
            or q.ndim!=2 or q.shape[0]!=n or not q.size
            or levels.ndim!=1 or not levels.size or (np.diff(levels)<=0.).any()
            or (w<=0.).any() or (d<=0.).any()
            or not all(np.isfinite(x).all() for x in (y,w,p,d,r,q,levels,seq))):
        raise ValueError("Expected aligned finite inputs, ordered levels and positive weights/scales")
    ids,g = np.unique(seq,return_inverse=True)
    k = len(ids)
    u = (y-p)/d
    cut = np.concatenate(([-np.inf],levels))
    high = y[:,None]>=cut
    raw = np.empty((len(cut),q.shape[1]))
    move = np.zeros_like(raw)
    cov = np.zeros_like(raw)
    if k>=3:
        donors = _Donors(u,w,(cut-p[:,None])/d[:,None])
        local = _Donors(u,w,donors.start,g)
    for j,x in enumerate(q.T):
        effect = (abs(r-y)-abs(x-y))[:,None]*high
        obs = w[:,None]*effect
        raw[:,j] = obs.sum(0)/k
        if k<3 or not np.any(x!=r):
            continue
        sums = np.zeros((k,len(cut)))
        np.add.at(sums,g,obs)
        center = sums[g]-raw[:,j]
        pieces = tuple(v[:,None] for v in (np.sign(x-r),abs(x-r),2.*d,x+r-2.*p))
        a,b = (np.minimum(r,x)-p)/d,(np.maximum(r,x)-p)/d
        segments,lo,hi = donors.intervals(a[:,None],b[:,None])
        same,_,_ = local.intervals(lo,hi)
        total = donors.changes(effect,pieces,segments)
        within = local.changes(effect,pieces,same)
        donor = donors.changes(effect,pieces,segments,center)
        # The two centered contributions coincide within a group.
        move[:,j] = (w[:,None]*(total-within)).sum(0)/(k*k)
        incident = center*(total-2.*within)+donor
        cov[:,j] = (w[:,None]*incident).sum(0)/(k*k*(k-2))
    if not np.isfinite([raw,move,cov]).all():
        raise ArithmeticError("Nonfinite gain estimate")
    return Table(raw,move,cov,k)


def profile(blocks,thresholds):
    """Minimize the estimated squared-error difference on the unit interval."""
    z = np.asarray(thresholds,float)
    if (not blocks or z.ndim!=1 or not z.size or not np.isfinite(z).all()
            or (np.diff(z)<=0.).any()
            or any(len(b.raw)!=len(z)+1 for b in blocks)):
        raise ValueError("Blocks and cutoffs must agree")
    energy = sum((b.shift**2).sum(axis=1) for b in blocks)
    cov = sum(b.covariance.sum(axis=1) for b in blocks)
    factors = 10.**(2.*(z-z[-1]))
    def rate(c,v):
        return float(np.clip(-c/v,0.,1.)) if v>0. else 0.
    return dict(ordinary=rate(cov[0],energy[0]),
                high=rate(factors@cov[1:],factors@energy[1:]),
                single=rate(cov[-1],energy[-1]),
                ordinary_change=energy[0],ordinary_cov=cov[0],
                high_change=factors@energy[1:],high_cov=factors@cov[1:])
