"""An exact empirical frontier over monotone combinations of two ordered forecast lists.

The first coordinate is a threshold landmark. A one means the current layer
lies below T, including layers whose high-label cost can only be negative.
A zero means the current layer lies above T, with nonnegative low-label cost.
"""
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from experiments.projection import UniformBins

SCALE = 10**13


def check_lists(first, second):
    a,b = (np.asarray(x,dtype=float) for x in (first,second))
    if (a.ndim!=2 or b.ndim!=2 or len(a)!=len(b) or not a.size or not b.size
            or any(not np.isfinite(v).all() or (np.diff(v,axis=1)<0).any() for v in (a,b))):
        raise ValueError("Two finite, nondecreasing lists of forecasts are required")
    return a,b


def thresholds(f,x,t):
    """Primitives of low and high derivatives, relative to the landmark."""
    if not isinstance(f,UniformBins) or f.n!=len(x):
        raise ValueError("Need an aligned predictive distribution")
    u = ((x-f.lower)/f.width).clip(0.,f.k)
    j = u.astype(np.int64).clip(0,f.k-1)
    frac = u-j
    ix = f.rows[:,None]
    integral = (f.area[ix,j]+f.width*frac*(f.cdf[ix,j]+.5*frac*f.p[ix,j])
                +np.maximum(0.,x-(f.lower+f.width*f.k)))
    all_ = 2.*(integral-f.integral(t)[:,None])-(x-t)
    below = f.prob(t)[:,None]
    high = np.where(x<=t,-(1.-below)*(x-t),all_-below*(x-t))
    return all_-high,high


@dataclass
class Costs:
    low: np.ndarray
    high: np.ndarray

    def __post_init__(self):
        self.low = np.asarray(self.low)
        self.high = np.asarray(self.high)
        shape = self.low.shape
        if (self.high.shape!=shape or len(shape)!=3 or shape[0]!=2 or min(shape[1:])<2
                or not all(np.issubdtype(a.dtype,np.integer) for a in (self.low,self.high))
                or (self.low[0]<0).any() or (self.high[1]>0).any()):
            raise ValueError("Need integral costs with correct signs on both sides of T")
        # Arbitrary precision is useful for reproducible cross products of chord slopes.
        self.low = self.low.astype(object)
        self.high = self.high.astype(object)
        self.overall = self.low+self.high
        self.m,self.n = shape[1]-1,shape[2]-1
        self.base = 1+sum(abs(int(v)) for z in (self.overall,self.high) for v in z.flat)

    def score(self,rule):
        chosen = rule.indicators(self.n)
        if chosen.shape!=self.low.shape:
            raise ValueError("Mismatched rule")
        return Point(int(self.overall[chosen].sum()),int(self.high[chosen].sum()),rule)

    def optimize(self,first,second):
        if (any(not isinstance(v,(int,np.integer)) or v<0 for v in (first,second))
                or int(first)+int(second)==0):
            raise ValueError("Need a nonnegative integer normal with positive sum")
        # Break ties by high loss, then overall loss, then greatest winning set.
        objective = ((int(first)*self.overall+int(second)*self.high)*self.base+
                      self.high)*self.base+self.overall
        rule = sweep(objective)
        return self.score(rule)


def layers(first,second,t,w,y,model=None,observed=1.):
    """Integrate each signed derivative on intervals with constant coalitions."""
    a,b = check_lists(first,second)
    m,n = a.shape[1],b.shape[1]
    w,y = (np.asarray(z,dtype=float) for z in (w,y))
    if (not 0<=observed<=1. or w.shape!=(len(a),) or y.shape!=w.shape or (w<0).any()
            or not np.isfinite(w.sum()) or w.sum()<=0 or not np.isfinite(y).all()
            or not np.isfinite(t) or (observed<1. and model is None)):
        raise ValueError("Invalid calibration sample")
    v = np.column_stack((a,b,np.full(len(a),t)))
    rank = v.argsort(axis=1,kind="stable")
    z = np.take_along_axis(v,rank,axis=1)
    order = rank[:,:-1]
    i = m-np.cumsum(order<m,axis=1)
    j = n-np.cumsum((order>=m)&(order<m+n),axis=1)
    below = 1-np.cumsum(order==m+n,axis=1)
    key = ((below*(m+1)+i)*(n+1)+j).ravel()
    d = np.diff(np.abs(z-y[:,None]),axis=1)
    lo = d*(y<t)[:,None]*observed
    hi = d*(y>=t)[:,None]*observed
    if observed<1.:
        x1,x2 = thresholds(model,z,t)
        lo += (1.-observed)*np.diff(x1,axis=1)
        hi += (1.-observed)*np.diff(x2,axis=1)
    dims = (2,m+1,n+1)
    def collapse(x):
        val = np.bincount(key,weights=(x*(w/w.sum())[:,None]).ravel(),
                          minlength=int(np.prod(dims))).reshape(dims)
        if not np.isfinite(val).all() or np.max(abs(val))*SCALE>=2.**62:
            raise ValueError("Scale targets to a numerically representable range")
        return np.rint(val*SCALE).astype(np.int64)
    return Costs(collapse(lo),collapse(hi))


@dataclass(eq=False)
class Rule:
    # boundary[d,i] is the least second-list count that wins with first-list count i.
    boundary: np.ndarray

    def indicators(self,n):
        v = np.asarray(self.boundary)
        if (v.ndim!=2 or v.shape[0]!=2 or v.shape[1]<2 or not np.issubdtype(v.dtype,np.integer)
                or (v>n+1).any() or (v<0).any() or (np.diff(v,axis=1)>0).any()
                or (v[1]>v[0]).any() or (v[:,0]==0).any() or (v[:,-1]>n).any()):
            raise ValueError("Nonmonotone or out-of-range boundary")
        return np.arange(n+1)>=v[:,:,None]

    def issue(self,first,second,t):
        a,b = check_lists(first,second)
        m,n = a.shape[1],b.shape[1]
        if self.indicators(n).shape!=(2,m+1,n+1) or not np.isfinite(t):
            raise ValueError("Rule and input dimensions disagree")
        # A lower contour of the truth table suffices. Equal adjacent requirements
        # are redundant since votes in each list are nested.
        def evaluate(c):
            loc = np.flatnonzero(np.r_[True,c[1:]<c[:-1]] & (c<=n))
            if not len(loc):
                raise ValueError("Missing winning coalition")
            result = np.full(len(a),-np.inf)
            for i in loc:
                j = c[i]
                if i==0:
                    point = b[:,-j]
                elif j==0:
                    point = a[:,-i]
                else:
                    point = np.minimum(a[:,-i],b[:,-j])
                np.maximum(result,point,out=result)
            return result
        return np.maximum(evaluate(self.boundary[0]),np.minimum(t,evaluate(self.boundary[1])))


@dataclass(eq=False)
class Point:
    mean: int
    high: int
    rule: Rule

    @property
    def pair(self):
        return self.mean,self.high


def sweep(weight):
    """Minimum-weight monotone truth table in O(m n^2) arithmetic operations."""
    c = np.asarray(weight,dtype=object)
    if c.ndim!=3 or c.shape[0]!=2 or min(c.shape[1:])<2:
        raise ValueError("Expected a two-level landmark and two nonempty lists")
    m,n = c.shape[1]-1,c.shape[2]-1
    width = n+2
    row = np.zeros((2,m+1,width),dtype=object)
    row[:,:,:-1] = np.cumsum(c[:,:,::-1],axis=2)[:,:,::-1]
    invalid = np.triu(np.ones((width,width),dtype=bool),k=1)
    # Every valid entire path lies in [-radius, radius]. Infinity cannot be
    # confused with a path after any number of negative partial charges.
    infinity = 1+2*sum(abs(int(v)) for v in c.flat)
    steps = []
    upper = None
    for i in range(m+1):
        dp = row[0,i,:,None]+row[1,i,None,:]
        if upper is not None:
            dp += upper
        dp[invalid] = infinity
        if i==0:
            dp[:,0] = infinity
        if i==m:
            dp[-1,:] = infinity
        steps.append(dp)
        upper = np.minimum.accumulate(np.minimum.accumulate(dp[::-1,::-1],axis=1),
                                      axis=0)[::-1,::-1]
    # All minimizers form a lattice. Choose the smallest feasible pair of
    # cutoffs in each constrained traceback, giving the largest winning set.
    boundary = np.empty((2,m+1),int)
    p=q=0
    for i in range(m,-1,-1):
        v = steps[i][p:,q:]
        flat = int(np.argmin(v))
        if v.flat[flat]>=infinity:
            raise ArithmeticError("No finite path")
        dp,dq = divmod(flat,v.shape[1])
        p,q = p+dp,q+dq
        boundary[:,i] = p,q
    rule = Rule(boundary)
    rule.indicators(n)
    return rule


def frontier(cost):
    """Exact supported vertices, in increasing overall loss order."""
    a,b = cost.optimize(1,0),cost.optimize(0,1)
    if a.pair==b.pair:
        return [a]
    queue = [(a,b)]
    out = [a]
    while queue:
        left,right = queue.pop()
        x = left.high-right.high
        y = right.mean-left.mean
        if x<=0 or y<=0 or (left.rule.boundary<right.rule.boundary).any():
            raise ArithmeticError("Nested monotone path invariant failed")
        mid = cost.optimize(x,y)
        gap = x*(mid.mean-left.mean)+y*(mid.high-left.high)
        if gap>0:
            raise ArithmeticError("Optimum above an attainable chord")
        if gap==0:
            out.append(right)
        else:
            queue.extend(((mid,right),(left,mid)))
    return out


def first_list(cost):
    return [cost.score(Rule(np.tile(np.where(np.arange(cost.m+1)>=i,0,cost.n+1),(2,1))))
            for i in range(1,cost.m+1)]


def second_list(cost):
    return [cost.score(Rule(np.full((2,cost.m+1),j))) for j in range(1,cost.n+1)]


def lower(points):
    """Nondominated convex vertices, minimizing both coordinates."""
    out = []
    for p in sorted(points,key=lambda z:z.pair):
        if out and (out[-1].mean==p.mean or out[-1].high<=p.high):
            continue
        while len(out)>1:
            x,y = out[-2:]
            if (p.high-y.high)*(y.mean-x.mean)>(y.high-x.high)*(p.mean-y.mean):
                break
            out.pop()
        out.append(p)
    return out


@dataclass
class Choice:
    first: Point
    second: Point
    rate: Fraction
    gain: Fraction
    high_gain: Fraction

    @property
    def product(self):
        return self.gain*self.high_gain

    def issue(self,a,b,t):
        lo = self.first.rule.issue(a,b,t)
        if not self.rate:
            return lo
        hi = self.second.rule.issue(a,b,t)
        # Avoid moving a value shared by both endpoints even by one ulp.
        return lo+float(self.rate)*(hi-lo)


def select(points,base,deterministic=False):
    """Maximize the product of nonnegative decreases relative to a feasible baseline."""
    candidates = lower([*points,base])
    best = Choice(base,base,Fraction(0),Fraction(0),Fraction(0))
    def consider(l,r,f):
        nonlocal best
        ma = base.mean-l.mean-f*(r.mean-l.mean)
        hi = base.high-l.high-f*(r.high-l.high)
        if ma<0 or hi<0:
            return
        rule = Choice(l,r,f,ma,hi)
        if (rule.product,rule.high_gain,rule.gain)>(best.product,best.high_gain,best.gain):
            best = rule
    for p in candidates if not deterministic else points:
        consider(p,p,Fraction(0))
    if not deterministic:
        for l,r in zip(candidates,candidates[1:]):
            u,v = r.mean-l.mean,l.high-r.high
            a,b = base.mean-l.mean,base.high-l.high
            rate = Fraction(a*v-b*u,2*u*v)
            if 0<rate<1:
                consider(l,r,rate)
    return best
