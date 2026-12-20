"""Compiled version of the exact one-stream policy for large experiments.

Run python -m experiments.online_scan once to build the local shared library.
The source is self-contained C++17 with no third-party dependencies.
"""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

import numpy as np

from experiments.online import parameters,PRIORITIES


SOURCE=Path(__file__).with_name("viability.cpp")
LIBRARY=Path(".cache/viability.dylib" if sys.platform=="darwin" else ".cache/viability.so")
INT=np.ctypeslib.ndpointer(dtype=np.int32,ndim=1,flags="C_CONTIGUOUS")
VEC=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags="C_CONTIGUOUS")
MAT=np.ctypeslib.ndpointer(dtype=np.float64,ndim=2,flags="C_CONTIGUOUS")


def build():
    LIBRARY.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared","-Wall","-Wextra",
                    str(SOURCE),"-o",str(LIBRARY)],check=True)


@lru_cache
def library():
    if not LIBRARY.exists() or LIBRARY.stat().st_mtime<SOURCE.stat().st_mtime:
        raise RuntimeError("Build with python -m experiments.online_scan first")
    func=ct.CDLL(str(LIBRARY.resolve())).scan
    func.argtypes=[ct.c_int]*3+[VEC]*3+[ct.c_double,ct.c_int,INT,INT,VEC,MAT,VEC,MAT]
    func.restype=ct.c_int
    return func


def scan(prices,start,rank,credit,sizes,target,m=PRIORITIES,gamma=1.,conservative=False):
    c,dc,a,beta=parameters(prices,m,gamma)
    rank=np.asarray(rank)
    start=np.asarray(start)
    b,d,x=[np.ascontiguousarray(i,dtype=np.float64) for i in (credit,sizes,target)]
    n=len(b)
    if (n<1 or start.shape!=(n,) or not np.isin(start,[0,1]).all() or not start[0]
            or rank.shape!=(n,) or rank.dtype.kind not in "iu" or rank.min()<0 or rank.max()>=m
            or b.shape!=(n,) or x.shape!=(n,) or d.shape!=(n,len(c))
            or any((not np.isfinite(v).all() or v.min()<0.) for v in (b,d,x))
            or max(n*max(8,len(c)),m*len(c),2*len(c)*(m+1)+8)>=2**31):
        raise ValueError("Invalid stream, capacities or targets")
    out=np.empty((n,8),dtype=np.float64)
    failure=library()(n,m,len(c),c,dc,a,beta,int(bool(conservative)),
                      np.ascontiguousarray(start,dtype=np.int32),
                      np.ascontiguousarray(rank,dtype=np.int32),b,d,x,out)
    if failure:
        raise ArithmeticError(f"No viable action at row {failure-1}")
    if (not np.isfinite(out[:,[0,1,2,3,4,6,7]]).all() or np.isnan(out[:,5]).any()
            or (out[:,0]<-1.e-9).any() or (out[:,0]>d.sum(1)+1.e-8).any()
            or (out[:,2]+1.e-8<out[:,3]).any()):
        raise ArithmeticError("Inconsistent online result")
    return out


if __name__=="__main__":
    build()
