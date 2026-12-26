"""Score gradients and bounded convex leaf updates for the ordered student."""
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import subprocess
import sys

import numpy as np

from experiments.price_core import MAT,VEC,array,Market

SOURCE = Path(__file__).with_suffix(".cpp")
LIB = Path(".cache/student_core"+(".dylib" if sys.platform=="darwin" else ".so"))
LEAVES = np.ctypeslib.ndpointer(dtype=np.int32,ndim=1,flags="C_CONTIGUOUS")


def build():
    LIB.parent.mkdir(exist_ok=True,parents=True)
    subprocess.run(["c++","-std=c++17","-O3","-shared","-fPIC","-Wall","-Wextra",
                    str(SOURCE),"-o",str(LIB)],check=True)


@lru_cache
def loader():
    if not LIB.exists() or LIB.stat().st_mtime<SOURCE.stat().st_mtime:
        raise RuntimeError("Build with python -m experiments.student_core")
    lib = ct.CDLL(str(LIB.resolve()))
    base = [ct.c_int]*3+[ct.c_double]*4+[MAT,MAT,VEC,MAT]
    lib.gradients.argtypes = [*base,MAT]
    lib.shifts.argtypes = [*base,ct.c_int,LEAVES,ct.c_double,ct.c_double,ct.c_int,MAT]
    for f in (lib.gradients,lib.shifts):
        f.restype = ct.c_int
    return lib


class Objective:
    def __init__(self,teacher,threshold,y,w,price,mix):
        self.y,self.w = map(teacher.vector,(y,w))
        self.r = array(price)
        if (self.r.ndim!=1 or self.r.min()<=0. or (np.diff(self.r)<0.).any()
                or not np.isfinite(threshold) or not 0.<=mix<=1.
                or not teacher.n or self.w.min()<=0. or not np.isfinite(self.w.sum())):
            raise ValueError("Check the teacher and objective weights")
        self.w = self.w/self.w.sum()
        self.n,self.d = teacher.n,len(self.r)
        self.shape = (self.n,self.d)
        self.t = float(threshold)
        self.mix = float(mix)
        ft = teacher.prob(self.t).clip(0.,1.)
        self.pi = float(np.dot(self.w,self.mix*(self.y>=threshold)+(1.-self.mix)*(1.-ft)))
        self.importance = 1./(1.+(self.r-1.)*self.pi)
        self.scale = np.sqrt(1.+(self.r**2-1.)*self.pi)
        self.rows = array(np.column_stack((self.w,self.y,ft)))
        self.grid = array(teacher.cdf)
        self.k = teacher.k
        self.lower = min(teacher.lower,float(self.y.min()))
        self.upper = max(teacher.lower+teacher.k*teacher.width,float(self.y.max()))
        self.width,self.base = teacher.width,teacher.lower
        self.market = Market(teacher,threshold,y,w,mix) if self.pi>0. else None

    def inputs(self,x):
        a = array(x)
        if (a.shape!=self.shape or self.rows.shape!=(self.n,3)
                or self.grid.shape!=(self.n,self.k+1) or self.r.shape!=(self.d,)):
            raise ValueError("Loss dimensions do not match")
        return (self.n,self.d,self.k,self.base,self.width,self.t,self.mix,
                self.rows,self.grid,self.r,a)

    def gradient(self,x):
        p = self.inputs(x)
        out = np.empty(self.shape)
        if loader().gradients(*p,out) or not np.isfinite(out).all():
            raise ArithmeticError("Invalid score derivatives")
        return out

    def shifts(self,x,leaf,count,ridge=.15,cap=.4,rounds=16):
        p = self.inputs(x)
        v = np.asarray(leaf)
        if (not isinstance(count,(int,np.integer)) or not 0<count<=100000
                or not isinstance(rounds,(int,np.integer)) or not 1<=rounds<=60
                or v.shape!=(self.n,) or not np.issubdtype(v.dtype,np.integer)
                or v.min()<0 or v.max()>=count or not np.isfinite([ridge,cap]).all()
                or cap<=0. or ridge<0.):
            raise ValueError("Invalid bounded update")
        ids = np.ascontiguousarray(v,dtype=np.int32)
        out = np.empty((count,self.d))
        if loader().shifts(*p,int(count),ids,cap,ridge,int(rounds),out) or not np.isfinite(out).all():
            raise ArithmeticError("Numerical bisection failure")
        return out

    def loss(self,x):
        """Weighted mean across the price menu, measured relative to constant T."""
        if self.market is None:
            # With no high mass, all prices reduce to the same ordinary cost.
            raw = np.abs(self.inputs(x)[-1]-self.y[:,None])-abs(self.y-self.t)[:,None]
            if self.mix<1.:
                from experiments.projection import UniformBins
                f = UniformBins(np.diff(self.grid,axis=1).clip(min=0.),self.base,self.width)
                grid = np.column_stack([2.*(f.integral(a)-f.integral(self.t))-(a-self.t)
                                        for a in x.T])
                raw = self.mix*raw+(1.-self.mix)*grid
            return float(np.mean(np.sum(raw*self.w[:,None],axis=0)))
        m,h = self.market.costs(x)
        return float(np.mean(self.importance*(m+(self.r-1.)*self.pi*h)))


if __name__=="__main__":
    build()
