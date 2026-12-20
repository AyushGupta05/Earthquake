"""Certified linear lower bounds, priced absolute errors, and ordered outputs."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import subprocess
import sys

import numpy as np


SOURCE = Path(__file__).with_suffix(".cpp")
LIB = Path(".cache/price_core"+(".dylib" if sys.platform=="darwin" else ".so"))
MAT = np.ctypeslib.ndpointer(dtype=np.float64,ndim=2,flags="C_CONTIGUOUS")
VEC = np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags="C_CONTIGUOUS")


def build():
    LIB.parent.mkdir(exist_ok=True,parents=True)
    subprocess.run(["c++","-std=c++17","-O3","-shared","-fPIC","-Wall","-Wextra",
                    str(SOURCE),"-o",str(LIB)],check=True)


@lru_cache
def loader():
    if not LIB.exists() or LIB.stat().st_mtime<SOURCE.stat().st_mtime:
        raise RuntimeError("Build using python -m experiments.price_core")
    lib = ct.CDLL(str(LIB.resolve()))
    base = [ct.c_int]*3+[ct.c_double]*5+[MAT]*4
    lib.score_linear.argtypes = [*base,VEC,ct.c_double,VEC]
    lib.score_actions.argtypes = [*base,MAT]
    lib.price_bracket.argtypes = [ct.c_int,ct.c_int,ct.c_double,MAT,VEC,VEC,MAT]
    for f in (lib.score_linear,lib.score_actions,lib.price_bracket):
        f.restype = ct.c_int
    return lib


def array(x):
    r = np.ascontiguousarray(x,dtype=float)
    if not r.size or not np.isfinite(r).all() or max(r.shape)>=2**29:
        raise ValueError("Expected a finite nonempty numeric array")
    return r


def bracket(x,t,low,high):
    x,low,high = map(array,(x,low,high))
    if (x.ndim!=2 or low.shape!=(x.shape[1],) or high.shape!=low.shape
            or min(low.min(),high.min())<=0. or not np.isfinite(t)
            or np.any(np.diff(np.log(high)-np.log(low))< -1.e-10)):
        raise ValueError("Check shapes and ordered ratios")
    out = np.empty_like(x)
    status = loader().price_bracket(*x.shape,float(t),x,low/low.max(),high/high.max(),out)
    if status or not np.isfinite(out).all():
        raise ArithmeticError("Numerical PAVA failure")
    return out


@dataclass
class Support:
    actual: np.ndarray
    smooth: np.ndarray
    slack: np.ndarray
    gradient: np.ndarray
    alpha: np.ndarray

    def lower(self):
        """One affine lower bound per pure vertex and per risk coordinate."""
        mean = np.sum(self.gradient*self.alpha,axis=1)
        return (self.actual-self.slack-mean)[:,None]+self.gradient


class Market:
    """Observed labels and posterior mass both contribute to the same design."""
    def __init__(self,f,t,y,weights,observed=.5):
        y,w = map(f.vector,(y,weights))
        if (not 0<=observed<=1 or not np.isfinite(t) or not len(w)
                or (w<0).any() or w.sum()<=0 or not np.isfinite(w.sum())):
            raise ValueError("Invalid forecast evaluation law")
        self.n,self.k,self.t = f.n,f.k,float(t)
        w = w/w.sum()
        ft = f.prob(t).clip(0.,1.)
        row = np.column_stack((w,y,ft,f.integral(t)))
        self.prior = float(np.sum(w*(observed*(y>=t)+(1.-observed)*(1.-ft))))
        if self.prior<=0. or self.prior>1.+1.e-12:
            raise ValueError("Undefined conditional high-label error")
        cdf,area = array(f.cdf),array(f.area)
        self.inputs = (self.k,f.width,f.lower,self.t,observed,self.prior,cdf,area,array(row))
        self.check()

    def check(self):
        cdf,area,rows = self.inputs[-3:]
        if (cdf.shape!=(self.n,self.k+1) or area.shape!=cdf.shape or rows.shape!=(self.n,4)
                or self.inputs[0]!=self.k):
            raise ValueError("Invalid risk kernel dimensions")

    def costs(self,x):
        x = array(x)
        self.check()
        if x.ndim!=2 or x.shape[0]!=self.n:
            raise ValueError("Unaligned predictions")
        costs = np.empty((2,x.shape[1]))
        if loader().score_actions(*x.shape,*self.inputs,x,costs) or not np.isfinite(costs).all():
            raise ArithmeticError("Nonfinite risks")
        return costs

    def support(self,x,alpha,delta=1.e-4):
        x,alpha = map(array,(x,alpha))
        self.check()
        if (x.ndim!=2 or x.shape[0]!=self.n or alpha.shape!=(x.shape[1],)
                or not np.isfinite(delta) or delta<=0.):
            raise ValueError("Invalid predictions or coefficient dimensions")
        out = np.empty(6+2*x.shape[1])
        flag = loader().score_linear(*x.shape,*self.inputs,x,alpha,float(delta),out)
        if flag or not np.isfinite(out).all() or out[4:6].min()< -1.e-12:
            raise ArithmeticError("Bad support calculation")
        return Support(out[:2],out[2:4],out[4:6],out[6:].reshape(2,-1),alpha.copy())


if __name__=="__main__":
    build()
