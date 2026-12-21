"""P136. Fractionally retain paired movements subject to threshold dominance.

All decisions in this module are about the diagnostic sample. There is no
implication for the performance of a different estimator or a future sample.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, hstack


@dataclass(frozen=True)
class Solution:
    fraction: float
    dual: float
    violation: float
    keep: np.ndarray
    # Within each deadline, a pair of arrays (levels below T, dual prices).
    prices: tuple


def _data(p,e,w,t):
    p,e,w = map(lambda v:np.asarray(v,float),(p,e,w))
    if (p.ndim!=2 or p.shape!=e.shape or not p.shape[1] or w.shape!=(len(p),) or
            np.ndim(t) or not np.isfinite(t) or np.any(w<=0.) or
            not all(np.isfinite(x).all() for x in (p,e,w))):
        raise ValueError("Expected paired finite arrays and positive observation weights")
    return p,e,w


def _index(group,n):
    if group is None:
        return np.arange(n)
    labels = np.asarray(group)
    if labels.shape!=(n,) or labels.dtype.kind not in ("i","u","U","S"):
        raise ValueError("Use one integer or string group identifier per recording")
    return np.unique(labels,return_inverse=True)[1].reshape(-1)


def _increments(p,e,w,t,idx,k):
    """A prefix sum of these columns gives the full signed threshold demands."""
    rows, cols, values, axes = [], [], [], []
    m = 0
    for a,b in zip(np.minimum(p,t).T,np.minimum(e,t).T,strict=True):
        levels = np.unique(np.r_[a,b,t])
        z = levels[:-1]
        size = len(z)
        axes.append((slice(m,m+size),z))
        for key, sign in ((b,1.),(a,-1.)):
            hit = (key<t)&(a!=b)
            rows.append(m+np.searchsorted(z,key[hit]))
            cols.append(idx[hit])
            values.append(sign*w[hit])
        m += size
    mat = coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),
                     shape=(m,k)).tocsc()
    mat.eliminate_zeros()
    return mat, axes


def _difference(axes,m):
    lo = np.concatenate([np.arange(sl.start+1,sl.stop) for sl,_ in axes])
    diag = np.arange(m)
    return coo_matrix((np.r_[np.ones(m),-np.ones(len(lo))],
                       (np.r_[diag,lo],np.r_[diag,lo-1])),shape=(m,m)).tocsc()


def solve(p,e,w,t,group=None):
    """Minimize the fraction of full movement cost discarded.

    A scalar retention x in [0,1] per group applies to both sides and all
    deadlines. At each threshold z<T require sum w*x*(1[e<=z]-1[p<=z])<=0.
    Returned keep is expanded to observation order. Prices use the input
    units of length per unit of weight; violations are relative to total w.
    """
    p,e,w = _data(p,e,w,t)
    idx = _index(group,len(w))
    k = int(idx.max(initial=-1))+1
    total = float(w.sum())
    size = float(np.max(w,initial=0.)) if len(w) else 1.
    weight = w/size
    cost = np.bincount(idx,weight*np.abs(e-p).sum(axis=1),minlength=k)
    amount = float(cost.sum())
    if not np.isfinite([total,amount]).all() or (weight==0.).any():
        raise ValueError("Unsupported dynamic range")
    mat, axes = _increments(p,e,weight,t,idx,k)
    m = mat.shape[0]
    if amount==0. or not mat.nnz:
        return Solution(0.,0.,0.,np.ones(len(p)),tuple((z,np.zeros(len(z))) for _,z in axes))
    # Each inequality D x <= 0 becomes E x + (I-L) s = 0, s nonnegative.
    # L shifts down by one level, separately on each deadline.
    eq = hstack([mat,_difference(axes,m)],format="csc")
    norm = amount/max(1,np.count_nonzero(cost))
    bounds = np.zeros((m+k,2))
    bounds[:k,1] = 1.
    bounds[k:,1] = np.inf
    ans = linprog(np.r_[-cost/norm,np.zeros(m)],A_eq=eq,b_eq=np.zeros(m),
                  bounds=bounds,method="highs",
                  options={"primal_feasibility_tolerance":1.e-9,
                           "dual_feasibility_tolerance":1.e-9})
    if not ans.success:
        raise ArithmeticError("Trimming optimization failed: "+ans.message)
    x = np.clip(ans.x[:k],0.,1.)
    y = ans.eqlin.marginals.copy()*norm
    residual = mat@x
    prices, violation = [], 0.
    for sl,z in axes:
        if len(z):
            violation = max(violation,float(np.cumsum(residual[sl]).max()))
        # Project roundoff onto the signed cumulative dual cone.
        y[sl] = np.minimum(np.maximum.accumulate(y[sl]),0.)
        prices.append((z,np.diff(np.r_[y[sl],0.])))
    dual = float(np.minimum(cost,-(mat.T@y)).sum()/amount)
    primal = float(np.sum(cost*(1.-x))/amount)
    violation /= float(weight.sum())
    if (not np.isfinite([primal,dual,violation]).all() or
            violation>2.e-8 or abs(dual-primal)>2.e-7):
        raise ArithmeticError("Primal feasibility or dual certificate failed")
    return Solution(primal,dual,violation,x[idx],tuple(prices))


def local_bounds(p,e,w,t):
    """Mean shortfall and independently repairable threshold relaxations."""
    p,e,w = _data(p,e,w,t)
    total = float(np.sum(w*np.abs(e-p).sum(axis=1)))
    if not np.isfinite(total):
        raise ValueError("Nonfinite total disagreement")
    if not total:
        return 0.,0.
    signed, area = 0.,0.
    for a,b in zip(np.minimum(p,t).T,np.minimum(e,t).T,strict=True):
        z = np.unique(np.r_[a,b,t])
        inc = np.zeros(len(z))
        np.add.at(inc,np.searchsorted(z,b),w)
        np.add.at(inc,np.searchsorted(z,a),-w)
        mass = np.cumsum(inc)[:-1]
        area += float(np.sum(np.maximum(mass,0.)*np.diff(z)))
        signed += float(np.sum(w*(a-b)))
    return max(0.,signed)/total,area/total


def profile(p,e,w,t,sequence):
    """Compare nested feasible sets on exactly the same observations."""
    p,e,w = _data(p,e,w,t)
    mean,level = local_bounds(p,e,w,t)
    mass = np.einsum("i,ij->j",w,np.abs(e-p))
    per = [solve(p[:,[j]],e[:,[j]],w,t) for j in range(p.shape[1])]
    single = float(np.sum(mass*[s.fraction for s in per])/mass.sum()) if mass.sum() else 0.
    path = solve(p,e,w,t)
    linked = solve(p,e,w,t,sequence)
    values = np.array([0.,mean,level,single,path.fraction,linked.fraction,1.])
    if not np.isfinite(values).all() or (np.diff(values)<-4.e-7).any():
        raise ArithmeticError("Dominance hierarchy failed")
    checks = [*per,path,linked]
    return dict(mean=mean,level=level,separate=single,path=path.fraction,
                sequence=linked.fraction,disagreement=float(mass.sum()),
                violation=max(s.violation for s in checks),
                gap=max(abs(s.fraction-s.dual) for s in checks),
                fractional=int(((path.keep>1.e-7)&(path.keep<1.-1.e-7)).sum()))
