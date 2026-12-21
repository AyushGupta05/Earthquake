"""Integrate gains under a balanced positive matrix with tied label columns."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Scaling:
    # prob[i,c] is total row probability of all tokens in active bin c.
    prob: np.ndarray
    bins: np.ndarray
    inverse: np.ndarray
    counts: np.ndarray
    iterations: int
    error: float


def balance(f, cells, tolerance=2.e-10, max_iter=20000):
    """Uniform row and column margins, with duplicate column types collapsed."""
    a, ix = np.asarray(f,float),np.asarray(cells)
    if (a.ndim!=2 or not len(a) or not np.isfinite(a).all() or not (a>0.).all()
            or ix.shape!=(len(a),) or ix.dtype.kind not in "iu" or (ix<0).any()
            or (ix>=a.shape[1]).any() or not 0.<tolerance<1. or max_iter<1):
        raise ValueError("Invalid positive kernel or label grid")
    bins,inverse,counts = np.unique(ix,return_inverse=True,return_counts=True)
    n = len(a)
    k = np.ascontiguousarray(a[:,bins])
    # Row sums must be one. Column sums equal observed token counts.
    # Scaling factors for complete active bins include their multiplicity.
    scale = counts/n
    for step in range(1,max_iter+1):
        left = 1./np.einsum("ij,j->i",k,scale)
        right = np.einsum("i,ij->j",left,k)
        current = right*scale
        if np.max(abs(current/counts-1.)) <= tolerance:
            mass = k*scale*left[:,None]
            err = max(abs(mass.sum(1)-1.).max(),abs(mass.sum(0)/counts-1.).max())
            if err > 2.*tolerance or not np.isfinite(mass).all() or np.any(mass<=0.):
                raise ArithmeticError("Invalid transport marginals")
            return Scaling(mass,bins,inverse,counts,step,float(err))
        scale = counts/right
        scale /= scale.sum()
    raise ArithmeticError("Matrix scaling did not converge")


def integrate(plan, y, w, q, threshold):
    """Evaluate at actual labels without expanding the n x n coupling.

    Each label in a bin gets equal probability for any specific recipient.
    For each point action we need at most one partially covered bin.
    """
    y,w,q = map(lambda x: np.asarray(x,float),(y,w,q))
    n = len(plan.prob)
    if (y.shape!=(n,) or w.shape!=y.shape or not (w>0.).all() or not np.isfinite(w).all()
            or not np.isfinite(y).all() or not np.isfinite(q).all() or not np.isfinite(threshold)
            or q.ndim!=2 or q.shape[0]!=n or q.shape[1]<2):
        raise ValueError("Invalid weights, labels or actions")
    order = np.argsort(y,kind="stable")
    if np.any(np.diff(plan.inverse[order])<0):
        raise ValueError("Label cells must follow outcome order")
    values = y[order]
    start = np.r_[0,plan.counts.cumsum()]
    prefix = np.r_[0.,values.cumsum()]
    sums = np.diff(prefix[start])
    weight = plan.prob/plan.counts
    prob = np.column_stack((np.zeros(n),np.cumsum(plan.prob,axis=1)))
    first = np.column_stack((np.zeros(n),np.cumsum(weight*sums,axis=1)))
    row = np.arange(n)[:,None]

    def before(v):
        stop = np.searchsorted(values,v,side="left")
        c = np.minimum(np.searchsorted(start,stop,side="right")-1,len(sums)-1)
        a = weight[row,c]
        return (prob[row,c]+a*(stop-start[c]),
                first[row,c]+a*(prefix[stop]-prefix[start[c]]))

    p0,s0 = before(threshold)
    p,s = before(q)
    parts = []
    for mass,area in ((1.,p*q-s),(1.-p0,np.where(q>threshold,(p-p0)*q-(s-s0),0.))):
        # Up to an additive constant common to every action.
        loss = 2.*area-mass*q
        parts.append(np.average(loss[:,[0]]-loss,axis=0,weights=w))
    answer = np.stack(parts)
    if not np.any(y>=threshold):
        answer[1] = 0.
    if not np.isfinite(answer).all() or answer[:,0].any():
        raise ArithmeticError("Invalid transport gain")
    return answer
