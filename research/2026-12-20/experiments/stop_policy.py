"""Exact empirical regret under a shared monotone stopping rule at three deadlines."""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


SOURCE = Path(__file__).with_suffix(".cpp")
LIB = Path(".cache/stop_policy"+(".dylib" if sys.platform=="darwin" else ".so"))
INT = np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
DBL = np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")


def build():
    path = LIB.with_name(f"pending-{os.getpid()}-{LIB.name}")
    LIB.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(["c++","-std=c++17","-O3","-shared","-fPIC","-Wall","-Wextra",
                    str(SOURCE),"-o",str(path)],check=True)
    path.replace(LIB)


@lru_cache(None)
def native():
    if not LIB.is_file() or LIB.stat().st_mtime<SOURCE.stat().st_mtime:
        raise RuntimeError("Build first using python -m experiments.stop_policy")
    fn = ct.CDLL(str(LIB.resolve())).policy
    fn.restype = ct.c_int
    fn.argtypes = [ct.c_int]*3+[INT]*3+[DBL,INT,DBL,ct.c_int,INT,DBL]
    return fn


@dataclass
class Report:
    regret: float
    dual: float
    steps: np.ndarray
    cut: np.ndarray
    positive: float
    sent: float
    paths: int
    arcs: np.ndarray | None
    flow: np.ndarray | None


def finite(x):
    t = np.ascontiguousarray(x,float)
    if not np.isfinite(t).all():
        raise ValueError("Finite scores and losses required")
    return t


class Family:
    """Nondecreasing by each observed score, forced exit at 5s. Ties are indivisible."""
    def __init__(self,scores):
        score = finite(scores)
        if score.ndim!=2 or score.shape[1]!=2 or not 0<len(score)<=np.iinfo("i4").max//4:
            raise ValueError("Supply n pairs of scores")
        self._n = len(score)
        first,last = score.T
        values,r = np.unique(last,return_inverse=True)
        self._m = len(values)
        p = np.lexsort((r,first))
        self._perm = p.astype("i4")
        self._rank = np.ascontiguousarray(self._m-r[p],dtype="i4")
        f = first[p]
        edges = np.flatnonzero(f[:-1]!=f[1:])+1
        self._edges = np.r_[0,edges,self._n].astype("i4")

    def solve(self,cost,arcs=False):
        """Cost is already weighted. Row decisions are indices 0,1,2 for 1,3,5 seconds."""
        loss = finite(cost)
        n,m = self._n,self._m
        edge,perm,rank = self._edges,self._perm,self._rank
        b = len(edge)-1
        if (loss.shape!=(n,3) or perm.shape!=(n,) or rank.shape!=(n,)
                or edge.shape!=(b+1,) or not 1<=m<=n or not 1<=b<=n):
            raise ValueError("Mismatched rows")
        cut = np.empty(b,"i4")
        totals = np.empty(2)
        uv = np.empty((2*n if arcs else 0,2),dtype="i4")
        amount = np.empty(len(uv))
        size = native()(n,m,b,edge,perm,rank,loss,cut,totals,int(bool(arcs)),uv,amount)
        if size<0 or (cut[1:]<cut[:-1]).any() or cut[0]<0 or cut[-1]>m+1:
            raise ArithmeticError("Invalid ordered solution")
        k = np.repeat(cut,np.diff(edge))
        steps = np.empty(n,np.int8)
        steps[perm] = np.where(k==m+1,0,np.where(rank<=k,1,2))
        primal = loss[np.arange(n),steps].sum()
        dual = loss[:,2].sum()+totals[0]-totals[1]
        scale = 1.+np.abs(loss).sum()
        if (not np.isfinite([scale,primal,dual]).all() or
                max(abs(primal-dual),loss.sum(0).max()-primal,primal-loss.max(1).sum())>1.e-9*scale):
            raise ArithmeticError("Stopping-rule value outside bounds or duality gap")
        return Report(float(primal),float(dual),steps,cut,*map(float,totals),size,
                      uv[:size] if arcs else None,amount[:size] if arcs else None)

    def confirm(self,report,cost):
        """Check domination and tickets independently of the optimizing sweep."""
        n = self._n
        d = finite(cost)
        if report.arcs is None or report.flow is None or d.shape!=(n,3):
            raise ValueError("Need correct trajectories and explicit paths")
        u,v = report.arcs.T
        f = report.flow
        if ((report.arcs<0).any() or (report.arcs>=2*n).any() or
                f.shape!=u.shape or not np.isfinite(f).all() or (f<=0).any()):
            raise ValueError("Invalid transport path")
        first = np.empty(n,"i4")
        first[self._perm] = np.repeat(np.arange(len(report.cut)),np.diff(self._edges))
        rank = np.empty(n,"i4")
        rank[self._perm] = self._rank

        def at(id_):
            return np.where(id_%2,self._m+1,rank[id_//2])

        if (first[u//2]>first[v//2]).any() or (at(u)<at(v)).any():
            raise ValueError("Transport in wrong direction")
        cap = np.column_stack([d[:,1]-d[:,2],d[:,0]-d[:,1]]).ravel()
        pos,neg = np.maximum(cap,0.),np.maximum(-cap,0.)
        unused = pos-np.bincount(u,weights=f,minlength=2*n)
        debt = neg-np.bincount(v,weights=f,minlength=2*n)
        tol = 1.e-9*(1.+np.abs(d).sum())
        feasible = np.minimum(0.,unused).sum()+np.minimum(0.,debt).sum()
        expected = d[:,2].sum()+unused.sum()
        k = report.cut[first]
        if ((np.diff(report.cut)<0).any() or (k<0).any() or (k>self._m+1).any()
                or not np.array_equal(report.steps,np.where(k==self._m+1,0,np.where(rank<=k,1,2)))):
            raise ValueError("Infeasible witness")
        got = d[np.arange(n),report.steps].sum()
        if (not np.isfinite([got,expected,report.regret,report.dual,feasible,tol]).all()
                or max(-feasible,abs(expected-got),abs(got-report.regret),abs(got-report.dual))>tol):
            raise ValueError("Invalid certificate")


if __name__=="__main__":
    build()
