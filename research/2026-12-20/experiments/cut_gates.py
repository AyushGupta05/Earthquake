"""P68. Ordered absolute-error forecasts by one clipped cut per inverted pair."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from experiments.gate_layers import PAIRS
from experiments.gate_schedule import layers,violation
from experiments.price_core import MAT,VEC,array
from experiments.uncross import check


SOURCE = Path(__file__).with_suffix(".cpp")
LIB = Path(".cache/cut_gates"+(".dylib" if sys.platform=="darwin" else ".so"))
INTS = np.ctypeslib.ndpointer(dtype=np.int32,ndim=1,flags="C_CONTIGUOUS")


def build():
    LIB.parent.mkdir(exist_ok=True,parents=True)
    path = LIB.with_name(f"pending-{os.getpid()}-{LIB.name}")
    subprocess.run(["c++","-std=c++17","-O3","-shared","-fPIC","-Wall","-Wextra",
                    str(SOURCE),"-o",str(path)],check=True)
    path.replace(LIB)


@lru_cache(None)
def native():
    if not LIB.is_file() or any(q.stat().st_mtime>LIB.stat().st_mtime for q in
                                 (SOURCE,SOURCE.with_name("uncross.cpp"))):
        raise RuntimeError("Build first using python -m experiments.cut_gates")
    lib = ct.CDLL(str(LIB.resolve()))
    tail = [PAIRS,ct.c_int,VEC,INTS,MAT]
    lib.cut_fit.argtypes = [ct.c_int]*3+[ct.c_double]*5+[MAT]*4+[VEC]+tail
    lib.cut_use.argtypes = [ct.c_int,ct.c_int,MAT]+tail
    for f in (lib.cut_fit,lib.cut_use):
        f.restype = ct.c_int
    return lib


def pairs(d,spec):
    blocks = layers(d,spec)
    if violation(d,blocks) is not None:
        raise ArithmeticError("Invalid gate schedule")
    return np.array([p for b in blocks for p in b],np.int32).reshape(-1,2)


class Cuts:
    """Portable inference, including real-valued or infinite cuts."""
    def __init__(self,d,spec,values):
        self.order = pairs(d,spec)
        self.d = d
        self.values = np.array(values,float)
        if self.values.shape!=(len(self.order),) or np.isnan(self.values).any():
            raise ValueError("Supply exactly one cut per pair")

    def predict(self,x):
        z = array(x).copy()
        if z.ndim!=2 or self.d!=z.shape[1]:
            raise ValueError("Incompatible forecasts")
        for (i,j),cut in zip(self.order,self.values):
            a,b = z[:,i],z[:,j]
            use = a>b
            a[use] = b[use] = np.clip(cut,b[use],a[use])
        return check(0,z)


def empiric(a,b,y,w):
    """Best continuous cut, scanning derivative jumps. a > b on the moving rows."""
    a,b,y,w = map(array,(a,b,y,w))
    if (a.ndim!=1 or any(t.shape!=a.shape for t in (b,y,w)) or (w<0).any()
            or not np.isfinite(w.sum())):
        raise ValueError("Use finite measures and aligned rows")
    use = (a>b)&(w>0.)
    if not use.any():
        return -np.inf
    high,low,y,w = [q[use] for q in (a,b,y,w)]
    mid = np.clip(y,low,high)
    knots,ix = np.unique(np.concatenate([low,mid,high]),return_inverse=True)
    slope = np.bincount(ix,weights=np.concatenate([-w,2.*w,-w])).cumsum()
    cost = np.r_[0.,np.cumsum(slope[:-1]*np.diff(knots))]
    if not np.isfinite(cost).all():
        raise ArithmeticError("Nonfinite crossing objective")
    return float(knots[np.argmin(cost)])


def weighted(x,y,weight,mass=None,spec="gap"):
    """Empirical theorem for any d positive label weights ordered by likelihood ratio.

    weight[i,j] gives user j's importance for training label y[i]. Each user
    can also pay any mixture between its own weight and the next one, since
    we fit a comparison at the first weight of the user on the right.
    """
    x,y,weight = map(array,(x,y,weight))
    if (x.ndim!=2 or y.shape!=(len(x),) or x.shape!=weight.shape or weight.min()<=0):
        raise ValueError("One positive price per observation and user")
    if mass is None:
        mass = np.ones_like(y)
    mass = array(mass)
    if mass.shape!=y.shape or mass.min()<0 or mass.sum()<=0 or not np.isfinite(mass.sum()):
        raise ValueError("Invalid sample mass")
    ids = np.argsort(y,kind="stable")
    log_ratio = np.diff(np.log(weight[ids]),axis=1)
    change = np.diff(log_ratio,axis=0)
    if np.any(change< -1.e-12) or np.any(np.abs(change[np.diff(y[ids])==0])>1.e-12):
        raise ValueError("Price ratios must be nondecreasing functions of y")
    z = x.copy()
    cuts = []
    for i,j in pairs(x.shape[1],spec):
        a,b = z[:,i],z[:,j]
        t = empiric(a,b,y,mass*weight[:,j])
        cuts.append(t)
        use = a>b
        a[use] = b[use] = np.clip(t,b[use],a[use])
    return Cuts(x.shape[1],spec,cuts)


class MarketCuts:
    """Native fitting for observed labels mixed with piecewise-uniform densities."""
    def __init__(self,m,x,edge,spec="gap",extra=()):
        x,edge = array(x),array(edge)
        if (x.ndim!=2 or len(x)!=m.n or edge.shape!=(x.shape[1]+1,)
                or (np.diff(edge)<0.).any() or edge.min()<0. or edge.max()>1.):
            raise ValueError("Check design inputs and adjacent price intervals")
        m.check()
        self.d = x.shape[1]
        self.order = pairs(self.d,spec)
        self.grid = array(np.unique([m.t,*extra]))
        self.index = np.zeros(len(self.order),np.int32)
        self.spec = spec
        z = np.empty_like(x)
        self.calibration = check(native().cut_fit(*x.shape,*m.inputs,x,edge,*self.args(),z),z)

    def args(self):
        if (self.order.shape!=(self.d*(self.d-1)//2,2) or self.index.shape!=(len(self.order),)
                or self.grid.ndim!=1 or not 0<len(self.grid)<2**29):
            raise ValueError("Invalid compiled cuts")
        return self.order,len(self.grid),self.grid,self.index

    def portable(self):
        return Cuts(self.d,self.spec,np.r_[-np.inf,self.grid,np.inf][self.index])

    def predict(self,x):
        x = array(x)
        if x.ndim!=2 or x.shape[1]!=self.d:
            raise ValueError("Incompatible forecasts")
        z = np.empty_like(x)
        return check(native().cut_use(*x.shape,x,*self.args(),z),z)


if __name__=="__main__":
    build()
