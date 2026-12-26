"""P151–152. One observation per group, retaining the group's weight on the recipient."""
import numpy as np

from experiments.menu_covariance import METHODS
from experiments.menu_gains import Kernel


def alias(method):
    return method if method=="P150" else "P150_"+method


def representatives(groups,weight,seed):
    """Yield indices, weights summing to k, and an independent donor permutation."""
    seq,w = np.asarray(groups),np.asarray(weight,float)
    if (seq.ndim!=1 or not len(seq) or seq.shape!=w.shape or (w<=0.).any()
            or not np.isfinite(w).all() or not np.isfinite(seq).all()):
        raise ValueError("Expected group membership and positive weights")
    rng = np.random.default_rng(seed)
    _,labels = np.unique(seq,return_inverse=True)
    order = np.argsort(labels,kind="stable")
    size = np.bincount(labels)
    k = len(size)
    mass = np.bincount(labels,weights=w)
    relative = k*mass/mass.sum()
    if len(labels)==k:
        perm = rng.permutation(k)
        yield order[perm],relative[perm],rng.permutation(k)
        return
    # The interval of each group is its segment in the cumulative mass.
    # Use one separate uniform variate per group, rotated on later draws.
    edge = np.cumsum(w[order])
    stop = size.cumsum()
    end = edge[stop-1]
    start = np.r_[0.,end[:-1]]
    if (end<=start).any():
        raise ArithmeticError("A group is too light for cumulative sampling")
    u = rng.random(k)
    for j in range(4):
        target = start+(end-start)*((u+j/4.)%1.)
        idx = np.minimum(np.searchsorted(edge,target,side="right"),stop-1)
        if not np.array_equal(labels[order[idx]],np.arange(k)):
            raise ArithmeticError("A representative came from another group")
        perm = rng.permutation(k)
        yield order[idx[perm]],relative[perm],rng.permutation(k)


def tables(y,groups,weight,location,scale,q,t,seed):
    """Return joint gain tables in the original units. q[:,0] is the reference."""
    y,g,w,p,d,q = [np.asarray(v) for v in (y,groups,weight,location,scale,q)]
    n = len(y)
    if (not n or q.ndim!=2 or q.shape[0]!=n or q.shape[1]<2 or not np.isfinite(q).all()
            or any(x.shape!=(n,) for x in (g,y,w,p,d)) or not np.isfinite(t)
            or not np.isfinite([y,p,d]).all() or (d<=0.).any()):
        raise ValueError("Check observation and candidate alignment")
    scores = {alias(name):np.zeros((2,q.shape[1])) for name in METHODS}
    info = []
    for draw,(idx,recipient,perm) in enumerate(representatives(g,w,seed)):
        if len(idx)==1:
            loss = np.abs(q-y[:,None])
            gains = loss[:,[0]]-loss
            direct = np.stack((gains,gains*(y>=t)[:,None]))
            return {name:np.average(direct,axis=1,weights=w) for name in scores},[]
        for j,threshold in enumerate((-np.inf,t)):
            f = Kernel.create(y[idx],p[idx],d[idx],q[idx],recipient,threshold)
            fit,stats = f.solve(perm)
            check = abs(q[idx,[0]]-y[idx])[:,None]-abs(q[idx,1:]-y[idx,None])
            check *= (recipient*(y[idx]>=threshold))[:,None]
            np.testing.assert_allclose(fit["observed"],check.mean(0),rtol=1.e-10,atol=1.e-11)
            for name,vector in fit.items():
                scores[alias(name)][j,1:] += vector
            info.append(dict(draw=draw,endpoint=("all","high")[j],groups=len(idx),**stats))
    return {key:val/(draw+1) for key,val in scores.items()},info
