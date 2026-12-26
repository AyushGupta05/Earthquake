"""Compress an unknown change of cluster weights into one posterior tilt.

The base classifier may be any probability distribution on an ordered grid.
The mapping from a grid cell to the size distribution is a separate assumption.
"""
from dataclasses import dataclass

import numpy as np

from experiments.exposure_policy import support
from experiments.projection import UniformBins, project
from experiments.quantile_rule import ceiling


def kernel(y, size, bins=101, bandwidth=2.5):
    """Observed record-weighted size distribution, with smoothing in bin units."""
    y, count = np.asarray(y,dtype=float), np.asarray(size)
    if (y.ndim!=1 or not len(y) or y.shape!=count.shape or not np.isfinite(y).all()
            or not np.isfinite(count).all() or (count<1).any() or (np.floor(count)!=count).any()
            or not np.isfinite(bandwidth) or bandwidth<=0 or not isinstance(bins,int) or bins<2):
        raise ValueError("Invalid observations for the size model")
    levels, j = np.unique(count,return_inverse=True)
    i = np.floor((y+.5)*10.+.5).clip(0,bins-1).astype(int)
    table = np.bincount(i*len(levels)+j,minlength=bins*len(levels)).reshape(bins,-1)
    keep = table.sum(1)>0
    grid = np.arange(bins)
    logk = -.5*((grid[:,None]-grid[keep])/bandwidth)**2
    with np.errstate(under="ignore"):
        k = np.exp(logk-logk.max(axis=1,keepdims=True))
        smooth = np.einsum("ij,jk->ik",k,table[keep])
    return levels, smooth/smooth.sum(1,keepdims=True)


def ratios(counts, prob):
    """Solve max_w E[w|a]/E[w|b] for each a<b using finite Dinkelbach steps."""
    n, p = np.asarray(counts,dtype=float), np.asarray(prob,dtype=float)
    if (p.ndim!=2 or p.shape[0]<2 or n.shape!=(p.shape[1],) or not n.size or not np.isfinite(n).all()
            or n[0]<=0. or (np.diff(n)<=0.).any() or not np.isfinite(p).all()
            or (p<0.).any() or not np.allclose(p.sum(1),1.,atol=1.e-10,rtol=0.)):
        raise ValueError("Need a row-stochastic kernel on ordered positive counts")
    k = len(p)
    i,j = np.triu_indices(k,1)
    ans = np.ones((k,k))
    # The all-ones profile is admissible. Stop when the upper certificate
    # from the positive denominator lower bound reaches the achieved ratio.
    lower_den = np.sum(p*(n[0]/n),axis=1)
    if (lower_den<=0.).any():
        raise ValueError("Degenerate ratio denominator")
    for start in range(0,len(i),2048):
        a,b = i[start:start+2048],j[start:start+2048]
        num,den = p[a],p[b]
        r = np.ones(len(a))
        for _ in range(64):
            residual, weight = support(n,num-den*r[:,None])
            bound = np.maximum(residual,0.)/lower_den[b]
            if np.max(bound/np.maximum(1.,r)) < 1.e-11:
                break
            update = np.sum(num*weight,axis=1)/np.sum(den*weight,axis=1)
            r = np.maximum(r,update)
        else:
            raise ArithmeticError("Exposure ratio did not converge")
        ans[a,b] = r
    return ans


def log_tilt(ratios, tolerance=0.):
    """Least componentwise nonincreasing log tilt after anchoring the top to zero."""
    r = np.asarray(ratios,dtype=float)
    if (r.ndim!=2 or r.shape[0]!=r.shape[1] or len(r)<2 or not np.isfinite(r).all()
            or (r<1.).any() or not 0.<=tolerance<1.):
        raise ValueError("Invalid upper ratios or discrepancy")
    ell = np.zeros(len(r))
    slack = 4*np.arctanh(tolerance)
    for i in range(len(r)-2,-1,-1):
        ell[i] = max(ell[i+1], np.max(np.log(r[i,i+1:])+ell[i+1:]-slack))
    return ell


def difference_bound(ratios, ell):
    """Worst one-sided CDF shortfall over base histograms and admissible profiles."""
    r, v = np.asarray(ratios),np.asarray(ell)
    if r.shape!=(len(v),len(v)) or not np.isfinite(v).all() or (r<=0).any():
        raise ValueError("Bad dimensions or log weights")
    gap = np.triu(np.log(r)-v[:,None]+v[None,:]).max()
    return float(np.tanh(gap/4))


def sharp_gap(ratios, ell):
    """Worst excess pessimism versus the input-adaptive CDF envelope, exact for a cover."""
    if difference_bound(ratios,ell)>1.e-9:
        raise ValueError("Not a universal CDF cover")
    gap = ell[0]-ell[-1]-np.log(ratios[0,-1])
    return float(np.tanh(max(0.,gap)/4.))


@dataclass
class Cover:
    count: np.ndarray
    kernel: np.ndarray
    ratio: np.ndarray
    universal: np.ndarray
    endpoints: np.ndarray
    event: np.ndarray
    relaxed: np.ndarray


def learn(y,size):
    n, p = kernel(y,size)
    r = ratios(n,p)
    event = np.sum(p*(n[0]/n),axis=1)
    limits = np.maximum(1.,event[:,None]/event[None,:])
    full = log_tilt(r)
    adjacent = np.r_[np.cumsum(np.log(np.diag(r,1))[::-1])[::-1],0.]
    np.testing.assert_allclose(full,adjacent,atol=1.e-9,rtol=1.e-9)
    return Cover(n,p,r,full,log_tilt(limits),np.log(event)-np.log(event[-1]),log_tilt(r,.02))


def tilted(f,logweight):
    ell = np.asarray(logweight,dtype=float)
    if ell.shape!=(f.k,) or not np.isfinite(ell).all():
        raise ValueError("One finite weight per magnitude bin required")
    if np.ptp(ell)<550:
        return UniformBins(f.p*np.exp(ell-ell.max()),f.lower,f.width)
    with np.errstate(divide="ignore",under="ignore"):
        v = np.log(f.p)+ell
        return UniformBins(np.exp(v-v.max(axis=1,keepdims=True)),f.lower,f.width)


def issue(original, revised, r, t, cover):
    """Original and P15-recalibrated histograms on the current station prefix."""
    r = revised.vector(r)
    top = ceiling(r,t)
    f = tilted(revised,cover.universal)
    primary = project(f,r,top,.5,.06)
    rows = project(revised,r,top,.5,.06).point
    events = project(tilted(revised,cover.event),r,top,.5,.06).point
    a = dict(P19=primary.point,P19_rows=rows,P19_events=events,
             P19_both=np.minimum(rows,events),
             P19_endpoints=project(tilted(revised,cover.endpoints),r,top,.5,.06).point,
             P19_plain=project(tilted(original,cover.universal),r,top,.5,.06).point,
             P19_median=f.quantile(.5).clip(r,top),P19_min=primary.minimum,
             P19_spend=project(f,r,top,1.,.06).point,
             P19_no_stress=project(f,r,top,.5,0.).point,
             P19_relaxed=project(tilted(revised,cover.relaxed),r,top,.5,.06).point)
    if (primary.bound>1.e-10).any() or (primary.point<primary.minimum-1.e-10).any():
        raise ArithmeticError("Inconsistent modeled relative risk")
    return a,primary.bound
