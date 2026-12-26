"""P144. Exact small witnesses for whole-record versus fractional trimming."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.trim_checks import binary, explicit
from experiments.trim_proxy import solve


def interval_pair(p,e,i,j,a,b,beneficial):
    if not a<b:
        raise ValueError("Require positive length")
    p[i,j],e[i,j] = (a,b) if beneficial else (b,a)


def linked_witness(eps):
    if not 0.<eps<=.25:
        raise ValueError("Require 0 < width <= 1/4")
    p = np.zeros((9,2))
    e = np.zeros_like(p)
    for j in range(2):
        a,b,s,x = range(4*j,4*j+4)
        start = j*.5
        for i in (a,b,s):
            interval_pair(p,e,i,0,start,start+eps,i==s)
        interval_pair(p,e,x,0,1.,1.+eps,True)
        interval_pair(p,e,a,1,start,start+eps,True)
        interval_pair(p,e,b,1,start+eps,start+2.*eps,True)
        interval_pair(p,e,x,1,start,start+2.*eps,False)
    interval_pair(p,e,8,0,1.,1.+eps,False)
    interval_pair(p,e,8,1,1.,2.,True)
    return p,e


def tracks(left):
    """Two half-open unit intervals per job. One positive path supplies capacity."""
    a = np.asarray(left,float)
    if a.ndim!=2 or a.shape[1]!=2 or not len(a) or not np.isfinite(a).all():
        raise ValueError("Need two finite start positions per job")
    return np.vstack((a+1.,a.min(0))),np.vstack((a,(a+1.).max(0)))


def triples(edges):
    """One unit interval per coordinate. One supply path covers all coordinates."""
    x = np.asarray(edges)
    if x.ndim!=2 or x.shape[1]!=3 or not len(x) or x.dtype.kind not in ("i","u"):
        raise ValueError("Expected nonempty integral triples")
    v = np.column_stack([np.unique(col,return_inverse=True)[1] for col in x.T]).astype(float)
    return np.vstack((v+1.,np.zeros(3))),np.vstack((v,v.max(0)+1.))


def check(p,e):
    if len(p)>14:
        raise ValueError("Exhaustive check limited to 14 paths")
    w, t = np.ones(len(p)),max(p.max(),e.max())+1.
    cost,mat,_,_ = explicit(p,e,w,t,np.arange(len(p)))
    sol = solve(p,e,w,t)
    return sol.fraction,binary(cost,mat),cost.sum()


def maximum_disjoint(n,conflict):
    """Independent enumeration using only the combinatorial conflict definition."""
    best = 0
    for subset in product((False,True),repeat=n):
        if sum(subset)<=best:
            continue
        ids = np.flatnonzero(subset)
        if all(not conflict(i,j) for i in ids for j in ids if i<j):
            best = len(ids)
    return best


def verify(dest):
    rows = []
    for k in (2,4,8,12,16,20,24,28,32,36,40):
        z = 2.**(-k)
        frac,whole,total = check(*linked_witness(z))
        theory = (7.*z/(1.+17.*z),(1.+11.*z)/(1.+17.*z),1.+17.*z)
        np.testing.assert_allclose([frac,whole,total],theory,rtol=1.e-10,atol=1.e-16)
        rows.append(dict(width=z,fractional=frac,binary=whole,gap=whole-frac,ratio=whole/frac))
    rng = np.random.default_rng(144911)
    cases = []
    for _ in range(200):
        n = int(rng.integers(2,10))
        a = rng.integers(0,64,size=(n,2))*.125
        opt = maximum_disjoint(n,lambda i,j:(abs(a[i]-a[j])<1.).any())
        frac,whole,total = check(*tracks(a))
        np.testing.assert_allclose(whole*total,2.*(n-opt),rtol=0.,atol=1.e-12)
        cases.append(dict(case="tracks",size=n,maximum=opt,fractional=frac,binary=whole))
    edges = np.array(list(product(range(2),repeat=3)),int)
    for subset in product((False,True),repeat=len(edges)):
        if not any(subset):
            continue
        a = edges[np.array(subset)]
        n = len(a)
        opt = maximum_disjoint(n,lambda i,j:(a[i]==a[j]).any())
        frac,whole,total = check(*triples(a))
        np.testing.assert_allclose(whole*total,3.*(n-opt),rtol=0.,atol=1.e-12)
        cases.append(dict(case="matching",size=n,maximum=opt,fractional=frac,binary=whole))
    dest.mkdir(parents=True,exist_ok=True)
    for name,values in (("gap",rows),("reductions",cases)):
        table = pd.DataFrame(values)
        if (table.fractional>table.binary+1.e-9).any():
            raise ArithmeticError("Fractional LP exceeds binary optimum")
        table.to_csv(dest/f"{name}.csv",index=False,float_format="%.17g")
        print(name,len(table),float((table.binary-table.fractional).max()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest",type=Path,default=Path("results/trim_checks"))
    with threadpool_limits(1):
        verify(p.parse_args().dest)
