"""P77. Exact MAE on a stable two-dimensional grid with shared rounding."""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from experiments.price_core import array


SOURCE = Path(__file__).with_name("field_flow.cpp")
LIB = Path(".cache/field_flow"+(".dylib" if sys.platform=="darwin" else ".so"))
INT = np.ctypeslib.ndpointer(dtype="i4",ndim=2,flags="C_CONTIGUOUS")
DBL = np.ctypeslib.ndpointer(dtype=float,ndim=1,flags="C_CONTIGUOUS")


def build():
    LIB.parent.mkdir(exist_ok=True,parents=True)
    path = LIB.with_name(f"{os.getpid()}-{LIB.name}")
    subprocess.run(["c++","-std=c++17","-O3","-shared","-fPIC","-Wall","-Wextra",
                    str(SOURCE),"-o",str(path)],check=True)
    path.replace(LIB)


@lru_cache(None)
def native():
    if not LIB.is_file() or LIB.stat().st_mtime<SOURCE.stat().st_mtime:
        raise RuntimeError("Build first using python -m experiments.field_core")
    fn = ct.CDLL(str(LIB.resolve())).field_cut
    fn.argtypes = [ct.c_int]*3+[DBL,ct.c_int,INT,INT,DBL]
    fn.restype = ct.c_int
    return fn


def valid(table,integer=False):
    f = array(table)
    if (f.ndim!=2 or f.shape[0]!=f.shape[1] or len(f)<2
            or (integer and not np.array_equal(f,f.round()))
            or not np.allclose(np.diag(f),np.arange(len(f)),atol=1.e-9,rtol=0.)
            or (np.diff(f,axis=1)<-1.e-9).any() or (np.diff(f,axis=0)<-1.e-9).any()
            or (f[1:,1:]-f[:-1,:-1]>1.+1.e-9).any()):
        raise ValueError("Table must be monotone, unanimous and nonexpansive")
    return f


@dataclass(frozen=True)
class Grid:
    start: float = -1.
    step: float = .1
    size: int = 110

    def __post_init__(self):
        if (type(self.size) is not int or not 1<=self.size<=150 or not self.step>0.
                or not np.isfinite([self.start,self.step,self.end]).all()
                or self.end<=self.start):
            raise ValueError("Use finite steps with 1 to 150 intervals")

    @property
    def end(self):
        return self.start+self.size*self.step

    def units(self,data):
        z = array(data)
        if not np.all((z>=self.start-1.e-10*self.step)&(z<=self.end+1.e-10*self.step)):
            raise ValueError("Input outside table")
        return np.clip((z-self.start)/self.step,0.,self.size)

    def apply(self,table,pair):
        x = self.units(pair)
        f = valid(table)
        if len(f)!=self.size+1 or x.ndim!=2 or x.shape[1]!=2:
            raise ValueError("Expected two estimates per row and a compatible table")
        i,j = np.minimum(x.astype(int),self.size-1).T
        a,b = x[:,0]-i,x[:,1]-j
        low,right,up,top = f[i,j],f[i+1,j],f[i,j+1],f[i+1,j+1]
        w0,w1 = 1.-np.maximum(a,b),np.maximum(0.,a-b)
        w2,w3 = np.maximum(0.,b-a),np.minimum(a,b)
        values = w0*low+w1*right+w2*up+w3*top
        # A forecast which copies an endpoint must remain exactly tied to
        # it. Test the actual vertices instead of thresholding small changes.
        left = (((w0==0.)|(low==i)) & ((w1==0.)|(right==i+1))
                & ((w2==0.)|(up==i)) & ((w3==0.)|(top==i+1)))
        other = (((w0==0.)|(low==j)) & ((w1==0.)|(right==j))
                 & ((w2==0.)|(up==j+1)) & ((w3==0.)|(top==j+1)))
        first,second = array(pair).T
        actual = np.clip(self.start+self.step*values,np.minimum(first,second),np.maximum(first,second))
        return np.where(left,first,np.where(other,second,actual))

    def split(self,pair,label):
        """Integrate common rounding of the two inputs and the target exactly."""
        x,y = self.units(pair),array(label)
        if x.ndim!=2 or x.shape[1]!=2 or y.shape!=(len(x),):
            raise ValueError("One pair per outcome")
        # Very large or small labels can be projected into the domain
        # without changing any possible difference of absolute losses.
        z = np.column_stack((x,self.units(np.clip(y,self.start,self.end))))
        base = z.astype("i4")
        frac = z-base
        knots = np.column_stack((np.zeros(len(x)),np.sort(frac,axis=1),np.ones(len(x))))
        duration = np.diff(knots,axis=1)
        ids,col = np.nonzero(duration>0.)
        values = base[ids]+(frac[ids]>knots[ids,col,None])
        return values,ids,duration[ids,col]


def mask_cost(grid,values,weight):
    """Signed savings per threshold in one of the two orientations."""
    n = len(values)
    if (values.shape!=(n,3) or weight.shape!=(n,2) or values.dtype.kind!="i"
            or not np.isfinite(weight).all() or (weight<0.).any()
            or (values<0).any() or (values>grid.size).any()):
        raise ValueError("Malformed rounding table")
    lo,hi,y = values.T
    length = hi-lo
    if not n:
        return 0,np.empty((2,0))
    if length.min()<=0:
        raise ValueError("Expected strict inequalities")
    width = int(length.max())
    ix = np.repeat(np.arange(n),length)
    k = lo[ix]+1+np.arange(len(ix))-np.repeat(np.cumsum(length)-length,length)
    pos = ((lo[ix]+width-k)*width+hi[ix]-k)*grid.size+grid.size-k
    signed = np.where(y[ix]>=k,grid.step,-grid.step)
    cost = np.stack([np.bincount(pos,weights=w[ix]*signed,minlength=grid.size*width**2)
                     for w in weight.T])
    return width,cost


def cut(grid,part,price):
    width,z = part
    b = grid.size
    if (type(width) is not int or not 0<=width<=b or z.shape!=(2,b*width**2)
            or not 0.<=price<=1.):
        raise ValueError("Incorrect graph size or price")
    cost = np.ascontiguousarray((1.-price)*z[0]+price*z[1],float)
    left = np.empty((b+1,b+1),"i4")
    right = np.empty_like(left)
    stats = np.empty(3)
    error = native()(b,width,cost.size,cost,left.size,left,right,stats)
    if error:
        raise ArithmeticError(f"Closure flow failed with code {error}")
    return left,right,stats


class Problem:
    def __init__(self,pair,label,mass,threshold,grid=Grid()):
        self.grid = grid
        self.x,self.y,w = map(array,(pair,label,mass))
        if (w.shape!=self.y.shape or w.ndim!=1 or w.min()<0.
                or not 0.<w.sum()<np.inf or not np.isfinite(threshold)):
            raise ValueError("Supply finite weights and threshold")
        if (grid.start<threshold<grid.end and
                abs((threshold-grid.start)/grid.step-round((threshold-grid.start)/grid.step))>1.e-9):
            raise ValueError("The high threshold must align with the grid")
        high = w*(self.y>=threshold)
        self.support = high.sum()>0.
        self.weight = np.column_stack((w/w.sum(),high/high.sum() if self.support else w/w.sum()))
        values,ids,prob = grid.split(self.x,self.y)
        w2 = self.weight[ids]*prob[:,None]
        a,b,_ = values.T
        self.parts = (mask_cost(grid,values[a<b],w2[a<b]),
                      mask_cost(grid,values[a>b][:,[1,0,2]],w2[a>b]))
        self.floor = self.cost(self.x.min(1))
        self.ref = self.cost(self.x[:,0])
        self.base = np.broadcast_to(np.arange(grid.size+1)[:,None],(grid.size+1,)*2).copy()

    def cost(self,estimate):
        error = np.abs(estimate-self.y)
        return np.einsum("i,ij->j",error,self.weight)

    def gain(self,table):
        return self.ref-self.cost(self.grid.apply(table,self.x))

    def optimize(self,price):
        a,b,ab = cut(self.grid,self.parts[0],price)
        u,v,vu = cut(self.grid,self.parts[1],price)
        low = valid(a+np.triu(u,1).T,True)
        high = valid(b+np.triu(v,1).T,True)
        weights = np.array([1.-price,price])
        gain = float(np.sum((self.ref-self.floor)*weights)+(ab[0]+vu[0]))
        realized = [np.sum(self.gain(tab)*weights) for tab in (low,high)]
        if (not np.isfinite(gain) or np.any(low>high)
                or max(abs(gain-value) for value in realized)>1.e-8):
            raise ArithmeticError("Disagreement between interpolation and cut bound")
        return low,high,gain


if __name__=="__main__":
    build()
