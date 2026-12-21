"""P159. Stationary assignment averaging of measured gains on one panel."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

import numpy as np

SOURCE = Path(__file__).with_name("assignment_scan.cpp")
LIBRARY = Path(".cache/assignment_scan.dylib" if sys.platform=="darwin" else
               ".cache/assignment_scan.so")
F = np.ctypeslib.ndpointer(dtype=np.float64,flags=("C_CONTIGUOUS","ALIGNED"))
I = np.ctypeslib.ndpointer(dtype=np.int64,flags=("C_CONTIGUOUS","ALIGNED"))


def build():
    LIBRARY.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(["c++","-std=c++17","-O3","-fPIC","-shared","-Wall","-Wextra",
                    str(SOURCE),"-o",str(LIBRARY)],check=True)


@lru_cache
def library():
    if not LIBRARY.exists() or LIBRARY.stat().st_mtime_ns<SOURCE.stat().st_mtime_ns:
        raise RuntimeError("Build with python -m experiments.assignment first")
    f = ct.CDLL(str(LIBRARY.resolve())).assignment_scan
    f.argtypes = [ct.c_int64]*4+[ct.c_double,F,I,F,F,F,F,I,F,F,F]
    f.restype = ct.c_int
    return f


def schedule(n, seed, states=256):
    rng = np.random.default_rng(seed)
    order = np.empty((states-1,n),np.int64)
    uniforms = np.empty((states-1,n//2))
    for j in range(states-1):
        order[j] = rng.permutation(n)
        uniforms[j] = rng.random(n//2)
    return order,uniforms


def lookup(labels, lower, width, k):
    """Leave actual labels untouched, even outside the compatibility grid."""
    if not np.isfinite([lower,width]).all() or width<=0. or k<1:
        raise ValueError("Invalid histogram")
    return np.asarray(np.floor((np.asarray(labels)-lower)/width).clip(0,k-1),np.int64)


def path(y, cells, w, q, f, t, insert, order, uniform):
    """Three vectors per state. Overall and high gains, then an insertion at t."""
    y,w,q,f,uniform = [np.require(v,dtype=np.float64,requirements=["C","A"])
                       for v in (y,w,q,f,uniform)]
    order,cells = (np.asarray(v) for v in (order,cells))
    if (y.ndim!=1 or not len(y) or w.shape!=y.shape or (w<=0.).any()
            or not np.isclose(w.mean(),1.,rtol=1.e-10,atol=1.e-12)
            or q.ndim!=2 or q.shape[0]!=len(y) or q.shape[1]<2
            or f.ndim!=2 or f.shape[0]!=len(y) or f.shape[1]<1 or (f<=0.).any()
            or not isinstance(insert,(int,np.integer)) or not 0<=insert<f.shape[1]
            or cells.shape!=y.shape or cells.dtype.kind not in "iu"
            or (cells<0).any() or (cells>=f.shape[1]).any()
            or order.ndim!=2 or order.shape[1]!=len(y) or order.dtype.kind not in "iu"
            or uniform.shape!=(len(order),len(y)//2)
            or (uniform<0.).any() or (uniform>=1.).any() or not np.isfinite(t)
            or not all(np.isfinite(z).all() for z in (y,w,q,f,uniform))):
        raise ValueError("Invalid assignment panel")
    n,m = q.shape
    if len(order):
        # Each row is a permutation. Linear check with one flat histogram.
        if np.any(order<0) or np.any(order>=n):
            raise ValueError("Pairing index outside panel")
        offsets = n*np.arange(len(order),dtype=np.int64)
        codes = order.astype(np.int64, copy=False)+offsets[:,None]
        if not np.all(np.bincount(codes.ravel(),minlength=codes.size)==1):
            raise ValueError("Pairing needs a permutation")
    order,cells = [np.require(v,dtype=np.int64,requirements=["C","A"]) for v in (order,cells)]
    ins = f[:,[insert]]/f
    ins /= ins.sum(axis=0)
    if not np.isfinite(ins).all() or (ins<=0.).any():
        raise ValueError("Unstable insertion ratio")
    length = len(order)+1
    out = np.empty((length,3,m))
    stats = np.empty((length,6))
    code = library()(n,m,f.shape[1],length,float(t),y,cells,w,q,f,ins,order,uniform,out,stats)
    if (code or not np.isfinite(out).all() or not np.isfinite(stats).all()
            or (stats[:,4]!=np.sum(y>=t)).any() or out[:,:,0].any()):
        raise ArithmeticError(f"Invalid assignment trajectory ({code})")
    return out,stats


def energy(z):
    """Dispersion of scores relative to the reference and over all ordered pairs."""
    d = z-z.mean(axis=0)
    return np.mean(d[:,:,1:]**2,axis=(0,2)),2.*np.mean(d.var(axis=2),axis=0)


if __name__=="__main__":
    build()
