"""Exact parametric maximum closure for two ordered lists, a reference and a landmark."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import subprocess
import sys

import numpy as np

from experiments.lattice import SCALE, Point, check_lists, thresholds

SOURCE = Path(__file__).with_suffix(".cpp")
LIB = Path(".cache/landmark_cut"+(".dylib" if sys.platform=="darwin" else ".so"))
LABELS = np.ctypeslib.ndpointer(dtype=np.uint8,ndim=4,flags="C_CONTIGUOUS")
COST = np.ctypeslib.ndpointer(dtype=np.int64,ndim=4,flags="C_CONTIGUOUS")


def build():
    LIB.parent.mkdir(exist_ok=True,parents=True)
    subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared","-Wall","-Wextra",str(SOURCE),
                    "-o",str(LIB)],check=True)


@lru_cache
def loader():
    if not LIB.exists() or LIB.stat().st_mtime<SOURCE.stat().st_mtime:
        raise RuntimeError("Build via python -m experiments.landmark_cut")
    fn = ct.CDLL(str(LIB.resolve())).landmark
    fn.argtypes = [ct.c_int,ct.c_int,COST,COST,ct.c_int64,ct.c_int64,LABELS,LABELS,LABELS]
    fn.restype = ct.c_int
    return fn


def valid(q,shape):
    if (q.shape!=shape or q.dtype!=np.uint8 or not q.flags.c_contiguous or q.max()>1 or
            q[:,0,0,0].any() or not q[:,1,-1,-1].all()):
        return False
    return all(not (np.diff(q.astype(np.int8),axis=k)<0).any() for k in range(4))


@dataclass(eq=False)
class Vote:
    table: np.ndarray

    def terms(self):
        # Minimal winning states give a short max-of-mins representation.
        a = self.table
        short = a.copy()
        for k in range(4):
            curr,prev = [slice(None)]*4,[slice(None)]*4
            curr[k],prev[k] = slice(1,None),slice(0,-1)
            short[tuple(curr)] &= 1-a[tuple(prev)]
        return np.argwhere(short>0)

    def predict(self,a,b,r,t):
        if (self.table.shape!=(2,2,a.shape[1]+1,b.shape[1]+1)
                or len(a)!=len(b) or r.shape!=(len(a),) or not np.isfinite(t)):
            raise ValueError("Unaligned vote inputs")
        z = np.full(len(a),-np.inf)
        for d,h,i,j in self.terms():
            x = np.minimum(t if d else np.inf,r if h else np.inf)
            if i:
                x = np.minimum(x,a[:,-i])
            if j:
                x = np.minimum(x,b[:,-j])
            np.maximum(z,x,out=z)
        if not np.isfinite(z).all():
            raise ArithmeticError("Unbounded lattice decision")
        return z


class Problem:
    def __init__(self,low,high):
        low,high = map(np.asarray,(low,high))
        if (low.ndim!=4 or low.shape!=high.shape or low.shape[:2]!=(2,2)
                or not all(2<=k<=49 for k in low.shape[2:])
                or not all(np.issubdtype(z.dtype,np.signedinteger) for z in [low,high])
                or (high[1]>0).any() or (low[0]<0).any()):
            raise ValueError("Bad landmark cost table")
        self.shape = low.shape
        self.m,self.n = low.shape[2]-1,low.shape[3]-1
        bound = sum(abs(int(v)) for x in (low,high) for v in x.flat)
        if bound>2**57:
            raise ValueError("Rescale inputs to preserve exact path arithmetic")
        self.mean = np.ascontiguousarray(low.astype(np.int64)+high.astype(np.int64))
        self.high = np.ascontiguousarray(high,dtype=np.int64)
        self.bound = bound
        self.lo = np.zeros(low.shape,dtype=np.uint8)
        self.lo[:,1,-1,-1] = 1
        self.hi = np.ones(low.shape,dtype=np.uint8)
        self.hi[:,0,0,0] = 0

    def score(self,q):
        if not valid(q,self.shape):
            raise ValueError("Invalid winning set")
        return Point(int((self.mean*q).sum()),int((self.high*q).sum()),Vote(q))

    def solve(self,a,b,left=None,right=None):
        if (not all(isinstance(k,(int,np.integer)) and 0<=k<=2**59 for k in (a,b))
                or int(a)+int(b)==0):
            raise ValueError("Bad price normal")
        l = self.lo if left is None else left.rule.table
        h = self.hi if right is None else right.rule.table
        if not valid(l,self.shape) or not valid(h,self.shape) or (l>h).any():
            raise ValueError("Non-nested winning sets")
        q = np.empty_like(self.lo)
        status = loader()(self.m,self.n,self.mean,self.high,int(a),int(b),l,h,q)
        if status or (q<l).any() or (q>h).any():
            raise ArithmeticError(f"Invalid closure solution, status {status}")
        return self.score(q)

    def candidates(self):
        _,r,i,j = np.indices(self.shape)
        a = [self.score((i>=s).astype("u1")) for s in range(self.m,0,-1)]
        b = [self.score((j>=s).astype("u1")) for s in range(self.n,0,-1)]
        return a,b,self.score(r.astype("u1"))

    def envelope(self):
        left,right = self.solve(1,0),self.solve(1,self.bound+1)
        if left.pair==right.pair:
            return [left]
        queue = [(left,right)]
        result = [left]
        while queue:
            a,b = queue.pop()
            x,y = a.high-b.high,b.mean-a.mean
            if x<=0 or y<=0:
                raise ArithmeticError("Unordered Pareto frontier")
            z = self.solve(x,y,a,b)
            gap = (z.mean-a.mean)*x+(z.high-a.high)*y
            if gap>0:
                raise ArithmeticError("Optimized cost above feasible chord")
            if gap<0:
                queue.extend(((z,b),(a,z)))
            else:
                result.append(b)
        return result


def evidence(a,b,r,t,w,y,h,observed=.5):
    """Signed costs for all layers. The reference is an independent vote."""
    a,b = check_lists(a,b)
    m,n = a.shape[1],b.shape[1]
    if h.n!=len(a) or not 0<=observed<=1 or not np.isfinite(t):
        raise ValueError("Invalid fitted law")
    r,w,y = map(h.vector,(r,w,y))
    if w.min()<0 or w.sum()<=0 or not np.isfinite(w.sum()):
        raise ValueError("Need nonnegative and nonzero weights")
    v = np.column_stack((a,b,r,np.full(len(a),t)))
    order = v.argsort(axis=1,kind="stable")
    z = np.take_along_axis(v,order,axis=1)
    cut = order[:,:-1]
    i = m-np.cumsum(cut<m,axis=1)
    j = n-np.cumsum((cut>=m)&(cut<m+n),axis=1)
    base = 1-np.cumsum(cut==m+n,axis=1)
    landmark = 1-np.cumsum(cut==m+n+1,axis=1)
    key = (((landmark*2+base)*(m+1)+i)*(n+1)+j).ravel()
    dims = (2,2,m+1,n+1)
    loss = np.diff(np.abs(z-y[:,None]),axis=1)
    lo = loss*(y<t)[:,None]*observed
    hi = loss*(y>=t)[:,None]*observed
    if observed<1.:
        s1,s2 = thresholds(h,z,t)
        lo += (1.-observed)*np.diff(s1,axis=1)
        hi += (1.-observed)*np.diff(s2,axis=1)
    def table(d):
        values = np.bincount(key,weights=(d*(w/w.sum())[:,None]).ravel(),minlength=int(np.prod(dims)))
        if not np.isfinite(values).all() or np.sum(abs(values))*SCALE>2**57:
            raise ArithmeticError("Integrated losses exceed supported range")
        return np.rint(values*SCALE).astype(np.int64).reshape(dims)
    return Problem(table(lo),table(hi))


if __name__=="__main__":
    build()
