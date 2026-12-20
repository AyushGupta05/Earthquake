"""P41. Exact profile and revision adversary for all weak magnitude cutoffs."""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from experiments.price_core import VEC, MAT


SOURCE = Path(__file__).with_suffix(".cpp")
LIB = Path(".cache/revision_core"+(".dylib" if sys.platform=="darwin" else ".so"))
INT = np.ctypeslib.ndpointer(dtype=np.int32,ndim=1,flags="C_CONTIGUOUS")


def build():
    LIB.parent.mkdir(exist_ok=True,parents=True)
    tmp = LIB.with_name(f"build-{os.getpid()}-{LIB.name}")
    subprocess.run(["c++","-std=c++17","-O3","-shared","-fPIC","-Wall","-Wextra",
                    str(SOURCE),"-o",str(tmp)],check=True)
    tmp.replace(LIB)


@lru_cache
def scanner():
    if not LIB.exists() or LIB.stat().st_mtime<SOURCE.stat().st_mtime:
        raise RuntimeError("Build using python -m experiments.revision_core")
    f = ct.CDLL(str(LIB.resolve())).revision_worst
    f.argtypes = [ct.c_int]*3+[ct.c_double]*2+[ct.c_int]+[INT]*2+[VEC]*5+[MAT]*2+[VEC]*2
    f.restype = ct.c_int
    return f


@dataclass
class Witness:
    value: np.ndarray
    cutoff: np.ndarray
    weights: np.ndarray
    labels: np.ndarray


class Revision:
    """For all rows, T+, or any c<=T. Weights are in original row order."""
    def __init__(self,y,event,w,n,t,radius,allcuts=True):
        y,w,n = (np.asarray(a,float) for a in (y,w,n))
        event = np.asarray(event)
        if (y.ndim!=1 or not 0<len(y)<2**29 or any(a.shape!=y.shape for a in (w,n,event))
            or not np.issubdtype(event.dtype,np.integer) or (event<0).any()
            or any(not np.isfinite(a).all() for a in (y,w,n)) or not np.isfinite([t,radius]).all()
            or radius<0. or (w<=0.).any() or (n<=0.).any() or not np.isfinite(w.sum())
            or not np.isfinite(abs(y)+radius).all() or not isinstance(allcuts,bool)):
            raise ValueError("Invalid revision law")
        _,idx,e = np.unique(event,return_index=True,return_inverse=True)
        if not np.array_equal(y[idx][e],y) or not np.array_equal(n[idx][e],n):
            raise ValueError("Event label and sensor counts must be constant within each event")
        ranks = np.argsort(y[idx],kind="stable")
        self.y = np.ascontiguousarray(y[idx[ranks]])
        self.grid,g = np.unique(n[idx[ranks]],return_inverse=True)
        self.cell = np.ascontiguousarray(g,dtype=np.int32)
        self.ids = np.argsort(ranks)[e]
        self.order = np.argsort(self.ids,kind="stable")
        self.offset = np.ascontiguousarray(np.r_[0,np.cumsum(np.bincount(self.ids))],dtype=np.int32)
        self.mass = w/w.sum()
        self.w = np.ascontiguousarray(self.mass[self.order])
        if (self.w<=0.).any():
            raise ValueError("Design weights underflowed")
        self.prior = self.mass[y+radius>=t].sum()
        self.t,self.radius,self.allcuts = float(t),float(radius),allcuts

    def evaluate(self,a,r):
        if self.prior<=0.:
            raise ValueError("No possible high event")
        a,r = np.asarray(a,float),np.asarray(r,float)
        if any(z.shape!=self.order.shape or not np.isfinite(z).all() for z in (a,r)):
            raise ValueError("Invalid predictions")
        m = len(self.y)
        factors,labels = np.empty((3,m)),np.empty((3,m))
        score,cuts = np.empty(3),np.empty(3)
        code = scanner()(len(a),m,len(self.grid),self.t,self.radius,int(self.allcuts),
            self.offset,self.cell,self.grid,self.y,self.w,r[self.order],a[self.order],
            factors,labels,score,cuts)
        if code or not np.isfinite(score).all() or not np.isfinite(factors).all():
            raise ArithmeticError("Revision scan failed with code "+str(code))
        if (not np.isfinite(labels).all() or (factors<0.).any()
            or (labels<self.y-self.radius).any() or (labels>self.y+self.radius).any()
            or cuts[0]!=-np.inf or cuts[1]!=self.t or not cuts[2]<=self.t
            or ((labels<cuts[:,None]) & (factors>0.)).any()
            or (self.allcuts and score[2]<max(score[:2])-1.e-10)):
            raise ArithmeticError("Inconsistent revision profile")
        w = factors[:,self.ids]*self.mass
        z = labels[:,self.ids]
        actual = np.sum(w*(abs(a-z)-abs(r-z)),axis=1)
        if (not np.isfinite(actual).all() or abs(w.sum(1)-1.).max()>1.e-9
            or abs(actual-score).max()>1.e-9):
            raise ArithmeticError("Inconsistent revision witness")
        return Witness(actual,cuts,w,z)


if __name__=="__main__":
    build()
