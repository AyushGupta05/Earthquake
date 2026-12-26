"""P36. Finite pairwise corrections at intermediate prices."""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

import numpy as np

from experiments.price_core import array, MAT, VEC
from experiments.price_frontier import endpoints


SOURCE = Path(__file__).with_suffix(".cpp")
LIB = Path(".cache/uncross"+(".dylib" if sys.platform=="darwin" else ".so"))
CUBE = np.ctypeslib.ndpointer(dtype=np.float64,ndim=3,flags="C_CONTIGUOUS")


def build():
    LIB.parent.mkdir(exist_ok=True,parents=True)
    import os
    tmp = LIB.with_name(f"build-{os.getpid()}-{LIB.name}")
    subprocess.run(["c++","-std=c++17","-O3","-shared","-fPIC","-Wall","-Wextra",
                    str(SOURCE),"-o",str(tmp)],check=True)
    tmp.replace(LIB)


@lru_cache
def loader():
    if not LIB.exists() or LIB.stat().st_mtime<SOURCE.stat().st_mtime:
        raise RuntimeError("Build using python -m experiments.uncross")
    lib = ct.CDLL(str(LIB.resolve()))
    lib.learn_gates.argtypes = [ct.c_int]*3+[ct.c_double]*5+[MAT]*4+[VEC,ct.c_int,CUBE,CUBE,MAT]
    lib.use_gates.argtypes = [ct.c_int]*2+[ct.c_double,MAT,CUBE,MAT]
    lib.learn_gates.restype = lib.use_gates.restype = ct.c_int
    return lib


def check(code,z):
    if code or not np.isfinite(z).all() or (np.diff(z,axis=1)< -1.e-9).any():
        raise ArithmeticError("Invalid ordered forecast")
    return z


@dataclass
class Crossing:
    t: float
    weights: np.ndarray

    def predict(self,x):
        x,w = array(x),array(self.weights)
        if (x.ndim!=2 or w.shape!=(2,x.shape[1],x.shape[1]) or not np.isfinite(self.t)
                or w.min()<0. or w.max()>1.):
            raise ValueError("Check the policy order or threshold")
        z = np.empty_like(x)
        return check(loader().use_gates(*x.shape,self.t,x,w,z),z)

    def portable(self,x):
        """NumPy reference evaluator for individual stations."""
        result = []
        for band,w in zip([np.minimum(self.t,x),np.maximum(self.t,x)],self.weights):
            d = band.shape[1]
            for gap in range(d-1,0,-1):
                for i in range(d-gap):
                    j = i+gap
                    a,b = band[:,i],band[:,j]
                    z = b+w[i,j]*(a-b)
                    use = a>b
                    band[use,i] = band[use,j] = z[use]
            result.append(band)
        return result[0]+(result[1]-self.t)


def uncross(m,x,edge,simple=False):
    """Return one ordered menu, the reusable gates, and measurements."""
    x,edge = array(x),array(edge)
    if (x.ndim!=2 or x.shape[0]!=m.n or edge.shape!=(x.shape[1]+1,)
            or edge.min()<0. or edge.max()>1. or (np.diff(edge)<0.).any()):
        raise ValueError("Expected aligned predictions and ordered price intervals")
    m.check()
    n,d = x.shape
    w = np.zeros((2,d,d))
    totals,z = np.zeros_like(w),np.empty_like(x)
    flag = loader().learn_gates(n,d,*m.inputs,x,edge,int(bool(simple)),w,totals,z)
    check(flag,z)
    policy = Crossing(m.t,w)
    error = endpoints(m.costs(z)-m.costs(x),edge)
    if error.max()>1.e-7:
        raise ArithmeticError("Calibration endpoint risk increased")
    metrics = dict(pairs=d*(d-1)//2,active_gates=int((totals>0.).sum()),
            interior=int(((totals>0.)&(w>1.e-9)&(w<1.-1.e-9)).sum()),
            crossings_per_row=totals.sum()/n,maximum=error.max(),
            strict=int((error< -1.e-9).sum()),endpoints=error.size)
    return z,policy,metrics


if __name__=="__main__":
    build()
