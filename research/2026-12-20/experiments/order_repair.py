"""Outcome-weighted absolute loss and simultaneous ordering of several point forecasts.

For a layer between adjacent landmarks, over-weights and under-weights are
positive vectors indexed by the desired forecast order. The coefficients can
depend on the true outcome. Forecasts at inference use only the menu of
possible coefficients and the locations of the landmarks.
"""
from dataclasses import dataclass
import itertools

import numpy as np


def chain(forecasts,weights):
    """Rowwise weighted least squares on the increasing cone for short menus.

    Use the max-min formula over all intervals in O(n*d^2) work with a
    running suffix minimum. Production use on long menus can use PAVA.
    """
    a,w = map(lambda x:np.asarray(x,float),(forecasts,weights))
    if (a.ndim!=2 or not a.shape[1] or not np.isfinite(a).all()
            or w.shape!=(a.shape[1],) or not np.isfinite(w).all() or w.min()<=0.):
        raise ValueError("Need finite inputs and positive price weights")
    invalid = (np.diff(a,axis=1)<0.).any(axis=1)
    output = a.copy()
    if not invalid.any():
        return output
    x = a[invalid]
    out = np.full_like(x,-np.inf)
    for i in range(len(w)):
        # Interval average of x[:,i:j+1] for every candidate endpoint j>=i.
        avg = np.cumsum(x[:,i:]*w[i:],axis=1)/np.cumsum(w[i:])
        row = np.minimum.accumulate(avg[:,::-1],axis=1)[:,::-1]
        np.maximum(out[:,i:],row,out=out[:,i:])
    output[invalid] = np.maximum.accumulate(out,axis=1).clip(
                                   x.min(1,keepdims=True),x.max(1,keepdims=True))
    return output


def isotonic(values,weight):
    """Weighted least squares on a chain using pooled adjacent violators."""
    y,w = (np.asarray(z,dtype=float) for z in (values,weight))
    if (y.ndim!=1 or y.shape!=w.shape or not len(y) or not np.isfinite(y).all()
            or not np.isfinite(w).all() or w.min()<=0.):
        raise ValueError("Need positive finite aligned weights")
    total = []
    for j in range(len(y)):
        total.append((j,w[j],y[j]*w[j]))
        while len(total)>=2:
            a,b = total[-2:]
            if a[2]/a[1]<=b[2]/b[1]:
                break
            total[-2:] = [(a[0],a[1]+b[1],a[2]+b[2])]
    z = np.empty_like(y)
    k = len(y)
    for j,u,s in reversed(total):
        z[j:k] = s/u
        k = j
    return z


@dataclass
class Menu:
    edges: np.ndarray
    over: np.ndarray
    under: np.ndarray
    first: np.ndarray
    last: np.ndarray

    def __post_init__(self):
        self.edges = np.asarray(self.edges,dtype=float)
        if (self.edges.ndim!=1 or not np.isfinite(self.edges).all()
                or (np.diff(self.edges)<=0.).any()):
            raise ValueError("Landmarks must be strictly increasing and finite")
        self.over = np.asarray(self.over,dtype=float)
        self.under = np.asarray(self.under,dtype=float)
        self.first = np.asarray(self.first)
        self.last = np.asarray(self.last)
        self.levels = len(self.edges)+1
        for w,index in ((self.over,self.first),(self.under,self.last)):
            if (w.ndim!=2 or not w.size or not np.isfinite(w).all() or w.min()<=0.
                    or not np.issubdtype(index.dtype,np.integer) or index.shape!=(len(w),)
                    or index.min()<0 or index.max()>=self.levels):
                raise ValueError("Invalid loss vectors or active levels")
        if (self.first.min()!=0 or self.last.max()!=self.levels-1 or
                self.over.shape[1]!=self.under.shape[1]):
            raise ValueError("Every layer needs at least one vector for each direction")
        self.size = self.over.shape[1]

    @classmethod
    def pieces(cls,edges,over,under=None):
        """One loss pair per label interval. Use the adjacent value at a landmark."""
        index = np.arange(len(edges)+1,dtype=int)
        return cls(edges,over,over if under is None else under,index,index)

    def distortion(self):
        """Largest reversed odds for two positions and two compatible layers."""
        value = 0.
        for pos,row in zip(self.first,np.log(self.over)):
            ratio = row-np.log(self.under[self.last>=pos])
            reverse = ratio-np.minimum.accumulate(ratio,axis=1)
            value = max(value,float(reverse.max()))
        if value>700.:
            raise ValueError("Dynamic range too large for floating point verification")
        return float(np.exp(value))

    def compile(self,importance=None):
        """Compile a numerical lookup table for modest ordered menus."""
        if self.size>16:
            raise ValueError("For larger menus evaluate the encountered states only")
        k = (1.+np.sqrt(self.distortion()))/2.
        w = np.ones(self.size) if importance is None else np.asarray(importance,dtype=float)
        if w.shape!=(self.size,) or w.min()<=0. or not np.isfinite(w).all():
            raise ValueError("Need positive objective multipliers")
        a = self.over*w
        b = self.under*w
        if (not np.isfinite(a).all() or not np.isfinite(b).all() or a.min()<=0. or b.min()<=0.):
            raise ValueError("Unrepresentable scaled costs")
        a = a/a.sum(axis=1,keepdims=True)
        b = b/b.sum(axis=1,keepdims=True)
        bits = np.array(list(itertools.product([0,1],repeat=self.size)),dtype=float)
        grid = np.empty((self.levels,len(bits),self.size))
        for j,pattern in enumerate(bits):
            if (np.diff(pattern)>=0.).all():
                grid[:,j,:] = pattern
                continue
            up = np.stack([isotonic(pattern,z) for z in a])
            down = np.stack([isotonic(pattern,z) for z in b])
            for i in range(self.levels):
                ceiling = np.minimum(1.,k*up[self.first<=i].min(0))
                floor = np.maximum(0.,1.-k*(1.-down[self.last>=i].max(0)))
                if (ceiling<floor-1.e-10).any():
                    raise ArithmeticError("Inconsistent ordered loss inequalities")
                grid[i,j] = .5*(floor+ceiling)
        if ((np.diff(grid,axis=2)<-1.e-10).any() or (np.diff(grid,axis=0)>1.e-10).any()
                or not np.isfinite(grid).all()):
            raise ArithmeticError("Nonmonotone repair table")
        for d in range(self.size):
            zero = np.flatnonzero(bits[:,d]==0.)
            one = zero+2**(self.size-d-1)
            if (grid[:,one]<grid[:,zero]-1.e-10).any():
                raise ArithmeticError("Bit monotonicity failed")
        for i,x in enumerate(grid):
            la,lb = a[self.first<=i],b[self.last>=i]
            if (((x-k*bits)@la.T>1.e-10).any() or (((1-x)-k*(1-bits))@lb.T>1.e-10).any()):
                raise ArithmeticError("Pointwise risk check failed")
        return Table(self.edges.copy(),grid,k)


@dataclass
class Table:
    edges: np.ndarray
    grid: np.ndarray
    factor: float

    def predict(self,actions):
        x = np.asarray(actions,dtype=float)
        if x.ndim!=2 or x.shape[1]!=self.grid.shape[-1] or not np.isfinite(x).all():
            raise ValueError("Invalid point predictions")
        if not len(x):
            return x.copy()
        n,m = x.shape
        if m==1:
            return x.copy()
        a = np.column_stack((x,np.tile(self.edges,(n,1))))
        order = np.argsort(a,axis=1,kind="stable")
        sorted_values = np.take_along_axis(a,order,axis=1)
        # Index rows in itertools.product bit order from all ones down to zero.
        steps = order[:,:-1]
        index = np.r_[1<<np.arange(m-1,-1,-1),np.zeros(len(self.edges),int)]
        remaining = (2**m-1)-np.cumsum(index[steps],axis=1)
        bands = np.cumsum(steps>=m,axis=1)
        length = np.diff(sorted_values,axis=1)
        # Integrate only over the span of the input list to avoid cancellation
        # when a landmark is very far away.
        active = (remaining>0)&(remaining<2**m-1)
        increment = np.einsum("ij,ijk->ik",length*active,self.grid[bands,remaining])
        ans = x.min(axis=1,keepdims=True)+increment
        valid = (np.diff(x,axis=1)>=0).all(axis=1)
        ans[valid] = x[valid]
        ans = np.maximum.accumulate(ans,axis=1)
        return ans.clip(x.min(axis=1,keepdims=True),x.max(axis=1,keepdims=True))
