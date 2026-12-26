"""P136. Independent dense inequalities, dual evaluation and binary enumeration."""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from threadpoolctl import threadpool_limits

from experiments.trim_proxy import solve, profile


def explicit(p,e,w,t,g):
    """Build every signed row directly, without sorting or cumulative differences."""
    labels = np.unique(g)
    member = np.equal.outer(g,labels).astype(float)
    cost = (w*np.abs(e-p).sum(axis=1))@member
    rows, thresholds = [], []
    for j in range(p.shape[1]):
        z = sorted(set(np.r_[p[:,j],e[:,j]]))
        lev = np.array([v for v in z if v<t])
        thresholds.append(lev)
        for a in lev:
            hazard = (e[:,j]<=a).astype(int)-(p[:,j]<=a).astype(int)
            rows.append((w*hazard)@member)
    return cost, np.asarray(rows).reshape(-1,len(cost)), member, thresholds


def binary(cost, mat):
    if not cost.sum():
        return 0.
    feasible = []
    for x in product((0.,1.),repeat=len(cost)):
        if np.all(np.einsum("ij,j->i",mat,x)<=1.e-10):
            feasible.append(cost@x)
    return 1.-max(feasible)/cost.sum()


def compare(p,e,w,t,g,integer=False):
    cost,mat,member,z = explicit(p,e,w,t,g)
    result = solve(p,e,w,t,g)
    ans = linprog(-cost,A_ub=mat,b_ub=np.zeros(len(mat)),bounds=(0.,1.),method="highs-ds")
    if not ans.success:
        raise ArithmeticError(ans.message)
    total = cost.sum()
    optimum = 1.+ans.fun/total if total else 0.
    price = np.concatenate([b for _,b in result.prices])
    for a,(level,b) in zip(z,result.prices,strict=True):
        np.testing.assert_array_equal(a,level)
        if (b<0.).any():
            raise ValueError("Negative threshold price")
    keep = (member.T@result.keep)/member.sum(0)
    np.testing.assert_allclose(member@keep,result.keep,atol=1.e-10,rtol=0.)
    dual = np.minimum(cost,np.einsum("ij,i->j",mat,price)).sum()/total if total else 0.
    primal = (cost@(1.-keep))/total if total else 0.
    gap = float(np.max(abs(np.array([primal,optimum,dual,result.dual])-result.fraction)))
    err = float(np.max(np.einsum("ij,j->i",mat,keep),initial=0.)/w.sum())
    if not np.isfinite([gap,err]).all() or gap>2.e-7 or err>2.e-8:
        raise ArithmeticError("Independent check disagrees")
    extra = binary(cost,mat)-primal if integer else np.nan
    if integer and (not np.isfinite(extra) or extra < -2.e-7):
        raise ArithmeticError("Invalid fractional relaxation")
    return gap,err,extra


def run(dest,iterations):
    rng = np.random.default_rng(36421)
    records = []
    for h in (1,2,3,5):
        for grouped,weighted in product((False,True),repeat=2):
            results = []
            for i in range(iterations):
                n = int(rng.integers(2,25))
                p,e = (rng.integers(0,9,(2,n,h)).astype(float) if i%2
                       else rng.uniform(-1.,10.,(2,n,h)))
                if i%5==0:
                    e[0] = p[0]
                if i%11==0:
                    e[:min(n,2)] = 7.
                w = rng.uniform(.2,30.,n) if weighted else np.ones(n)
                g = rng.integers(0,min(n,7),n) if grouped else np.arange(n)
                integer = np.unique(g).size<=8
                a = compare(p,e,w,6.,g,integer)
                if integer and h==1 and not weighted and not grouped and abs(a[2])>2.e-7:
                    raise ArithmeticError("Integrality failed at one deadline")
                f = profile(p,e,w,6.,g)
                results.append([*a,f["path"]-f["separate"],f["sequence"]-f["path"]])
            a = np.asarray(results)
            integral = np.isfinite(a[:,2])
            records.append(dict(deadlines=h,grouped=grouped,weighted=weighted,n=iterations,
                        max_gap=a[:,0].max(),max_violation=a[:,1].max(),
                        enumerated=int(integral.sum()),strict_binary=int((a[:,2]>2.e-7).sum()),
                        max_binary_gap=a[integral,2].max(initial=0.),
                        strict_time=int((a[:,3]>2.e-7).sum()),
                        strict_group=int((a[:,4]>2.e-7).sum())))
    dest.parent.mkdir(parents=True,exist_ok=True)
    out = pd.DataFrame(records)
    out.to_csv(dest,index=False,float_format="%.17g")
    print(out.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest",type=Path,default=Path("results/trim_checks/verification.csv"))
    p.add_argument("--iterations",type=int,default=75)
    a = p.parse_args()
    with threadpool_limits(1):
        run(a.dest,a.iterations)
