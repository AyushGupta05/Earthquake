"""P64. Fit a fixed-width binary repair in any certified parallel ordering."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from experiments.gate_schedule import layers,violation
from experiments.price_core import MAT,VEC,array
from experiments.uncross import CUBE,check


SOURCE = Path(__file__).with_suffix(".cpp")
LIB = Path(".cache/gate_layers"+(".dylib" if sys.platform=="darwin" else ".so"))
PAIRS = np.ctypeslib.ndpointer(dtype=np.int32,ndim=2,flags="C_CONTIGUOUS")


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
        raise RuntimeError("Build with python -m experiments.gate_layers")
    a = ct.CDLL(str(LIB.resolve()))
    a.schedule_fit.argtypes = [ct.c_int]*3+[ct.c_double]*5+[MAT]*4+[VEC,PAIRS,CUBE,CUBE,MAT]
    a.schedule_use.argtypes = [ct.c_int,ct.c_int,ct.c_double,MAT,PAIRS,CUBE,MAT]
    a.schedule_fit.restype = a.schedule_use.restype = ct.c_int
    return a


class Circuit:
    def __init__(self,m,x,edge,spec):
        x,edge = array(x),array(edge)
        if (x.ndim!=2 or len(x)!=m.n or edge.shape!=(x.shape[1]+1,)
                or (np.diff(edge)<0.).any() or edge.min()<0. or edge.max()>1.):
            raise ValueError("Invalid gate fitting parameters")
        m.check()
        self.d,self.t = x.shape[1],m.t
        self.blocks = layers(self.d,spec)
        if violation(self.d,self.blocks) is not None:
            raise ArithmeticError("Invalid schedule")
        self.order = np.array([p for b in self.blocks for p in b],np.int32).reshape(-1,2)
        self.weights = np.zeros((2,self.d,self.d))
        self.counts = np.zeros_like(self.weights)
        z = np.empty_like(x)
        self.calibration = check(native().schedule_fit(*x.shape,*m.inputs,x,edge,self.order,
                                 self.weights,self.counts,z),z)

    def predict(self,x):
        x = array(x)
        if (x.ndim!=2 or x.shape[1]!=self.d or self.weights.shape!=(2,self.d,self.d)
                or self.order.shape!=(self.d*(self.d-1)//2,2)):
            raise ValueError("Incomplete gate data")
        z = np.empty_like(x)
        return check(native().schedule_use(*x.shape,self.t,x,self.order,self.weights,z),z)

    def parallel(self,x):
        """Portable evaluation with one gather and scatter per layer and band."""
        x = array(x)
        if x.ndim!=2 or x.shape[1]!=self.d:
            raise ValueError("Invalid input width")
        halves = [np.minimum(x,self.t),np.maximum(x,self.t)]
        for b,w in zip(halves,self.weights):
            for layer in self.blocks:
                i,j = np.array(layer,int).T
                a,c = b[:,i],b[:,j]
                value = np.where(w[i,j]>0.,a,c)
                b[:,i],b[:,j] = np.minimum(a,value),np.maximum(c,value)
        # A binary copy selects one entire endpoint on crossed pairs.
        return halves[0]+(halves[1]-self.t)


if __name__=="__main__":
    build()
