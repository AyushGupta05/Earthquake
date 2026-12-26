"""P75. A cluster test against every monotone choice of a reporting time.

See docs/report-evidence.md for the statistical assumptions. This module has
no ability to detect reuse of labels, dependence across groups or a bad split.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from experiments.stop_policy import Family,finite


STAKES = np.array([.125,.25,.5,.75,.9375])
CUSHION = 1./32.


def logmean(x,axis=-1):
    x = np.asarray(x,float)
    return logsumexp(x,axis=axis)-np.log(x.shape[axis])


def intercept(cap,rate):
    """Maximize the sum of log intercepts for a fixed slope and a relative floor."""
    cap = finite(cap)
    if (cap.ndim!=1 or not len(cap) or cap.min()<0 or not np.isfinite(rate) or rate<=0.):
        raise ValueError("Invalid exposure or slope")
    floor = cap*rate/(1.-CUSHION)
    if floor.mean()>=1.:
        raise ValueError("Infeasible relative floor")
    if floor.max()<=1.:
        return np.ones_like(floor)
    lo,hi = 0.,1.
    for _ in range(60):
        x = .5*(lo+hi)
        if np.maximum(floor,x).mean()>1.:
            hi = x
        else:
            lo = x
    answer = np.maximum(floor,lo)
    if abs(answer.mean()-1.)>1.e-12:
        raise ArithmeticError("Intercepts do not balance")
    return answer


def stakes(cap):
    cap = finite(cap)
    if cap.ndim!=1 or cap.min()<0. or not np.isfinite(cap.sum()) or cap.max()<=0.:
        raise ValueError("Expected a nonzero finite harm budget")
    rates = np.r_[STAKES/cap.max(),STAKES/cap.mean()]
    start = np.vstack([intercept(cap,v) for v in rates])
    return rates,start


def signed(r,q,y,threshold=None,step=1.,weight=None):
    """Return the normalized excess path at step and an outcome-free bound for all steps."""
    r,q,y = map(finite,(r,q,y))
    if (r.ndim!=2 or r.shape[1]!=3 or r.shape!=q.shape or y.shape!=(len(r),)
            or not len(y) or not 0.<step<=1.):
        raise ValueError("Three forecasts and one outcome per record and a step in (0,1]")
    w = np.ones_like(y) if weight is None else finite(weight)
    if w.shape!=y.shape or w.min()<0 or not 0.<w.sum()<np.inf:
        raise ValueError("Invalid record weights")
    move = q-r
    # The savings are linear in the useful fraction, avoiding subtraction
    # of two nearly equal errors at a very small step.
    size = np.abs(move)
    toward = np.sign(move)*(y[:,None]-r)
    path = size-2.*np.minimum(np.maximum(toward,0.)/step,size)
    budget = size
    if threshold is not None:
        if not np.isfinite(threshold):
            raise ValueError("Finite threshold required")
        path *= y[:,None]>=threshold
        # For an upward move the greatest excess on y>=T is at T.
        budget = np.where(move>0.,np.maximum(0.,size-2.*np.maximum(threshold-r,0.)),size)
    return finite(path*w[:,None]),finite(w*budget.max(axis=1))


def clusters(group):
    z = np.asarray(group)
    if z.ndim!=1 or not len(z) or (z.dtype.kind in "cf" and not np.isfinite(z).all()):
        raise ValueError("Supply complete cluster identifiers")
    _,g = np.unique(z,return_inverse=True)
    return g


@dataclass
class Envelope:
    fixed: np.ndarray
    lower: np.ndarray
    witness: np.ndarray
    path_count: int

    def combined(self):
        return dict(best_fixed=float(logmean(self.fixed,1).max()),
                    worst_fixed=float(logmean(self.fixed,1).min()),
                    adaptive_low=float(logmean(self.lower)),
                    adaptive_high=float(self.witness.min()),sweeps=self.path_count)


def tables(group,delta,bound):
    d,bound = finite(delta),finite(bound)
    g = clusters(group)
    if (d.shape!=(len(g),3) or bound.shape!=(len(g),) or bound.min()<0.
            or (d.max(1)>bound+1.e-10).any()):
        raise ValueError("Mismatch or invalid per-record harm cap")
    cap = np.bincount(g,weights=bound)
    lo = np.bincount(g,weights=d.min(1))
    hi = np.bincount(g,weights=d.max(1))
    fixed = np.stack([np.bincount(g,weights=col) for col in d.T])
    if not np.isfinite([lo,hi,cap]).all():
        raise ArithmeticError("Nonfinite cluster totals")
    return g,cap,lo,hi,fixed


def factors(sums,rate,initial):
    f = initial-sums[...,None,:]*rate[:,None]
    if not np.isfinite(f).all() or np.any(f<=0.):
        raise ArithmeticError("Nonpositive betting factor")
    return np.log(f).sum(axis=-1)


def solve(group,delta,bound,scores,common=None):
    """Lower and witness upper bound on the log of inf_policy mean_stake product.

    A common vector of preassigned slopes with unit intercepts is used for
    the separate cross-fold sensitivity. Never choose it using held-out labels.
    """
    d = finite(delta)
    g,cap,lo,hi,fixed = tables(group,d,bound)
    if not scores or any(finite(s).shape!=(len(g),2) for s in scores.values()):
        raise ValueError("Need at least one pair of stopping scores per row")
    active = np.flatnonzero(d.max(axis=1)>d.min(axis=1))
    if common is not None:
        rate = finite(common)
        if rate.ndim!=1 or not rate.size or rate.min()<=0. or rate.max()*cap.max()>=1.:
            raise ValueError("The common slopes must give strictly positive factors")
        start = np.ones((len(rate),len(cap)))
    elif cap.max()==0.:
        # A single strict witness can disprove a zero-excess null if *every*
        # possible outcome is harmless and all admissible policies save.
        best = -np.inf
        for s in scores.values():
            best = max(best,Family(s).solve(d).regret)
        hit = np.inf if best< -1.e-10 else 0.
        cols = np.where(fixed.sum(1)<-1.e-10,np.inf,0.)[:,None]
        return Envelope(cols,np.array([hit]),np.array([hit]),len(scores))
    else:
        rate,start = stakes(cap)
    log_fixed = factors(fixed,rate,start)
    lower = log_fixed.min(axis=0)
    witness = list(logmean(log_fixed,1))
    if not len(active):
        return Envelope(log_fixed,lower,np.array(witness),0)
    # The secant of log(start - rate*D) is a simultaneous affine lower
    # bound for all cluster costs D in [lo,hi]. The rowwise minimum is lo.
    zero = factors(lo,rate,start)
    span = hi-lo
    x = rate[:,None]/(start-rate[:,None]*lo)
    slope = np.divide(-np.log1p(-x*span),span,out=x.copy(),where=span>0.)
    if not np.isfinite(slope).all() or (slope<0).any():
        raise ArithmeticError("Invalid chord")
    inc = d[active]-d[active].min(1,keepdims=True)
    group_id = g[active]
    rows = np.arange(len(active))
    for s in scores.values():
        family = Family(finite(s)[active])
        for j,penalty in enumerate(slope):
            cost = inc*penalty[group_id,None]
            solution = family.solve(cost)
            lower[j] = min(lower[j],zero[j]-max(solution.regret,solution.dual))
            result = lo+np.bincount(group_id,weights=inc[rows,solution.steps],minlength=len(lo))
            log_actual = factors(result,rate,start)
            if log_actual[j]<zero[j]-solution.regret-1.e-7:
                raise ArithmeticError("Witness below chord")
            witness.append(float(logmean(log_actual)))
    if logmean(lower)>min(witness)+1.e-7:
        raise ArithmeticError("Invalid evidence bracket")
    return Envelope(log_fixed,lower,np.array(witness),len(scores)*len(rate))


def combined_folds(parts):
    """Geometric combination for common slopes only, ignoring independence across folds."""
    if not parts or any(p.fixed.shape!=parts[0].fixed.shape for p in parts):
        raise ValueError("Use one family of fixed slopes across folds")
    # For the common-slope theorem each fixed deadline is itself a comparison.
    return dict(best_fixed=float(logmean(np.mean([p.fixed for p in parts],0),1).max()),
                worst_fixed=float(logmean(np.mean([p.fixed for p in parts],0),1).min()),
                adaptive_low=float(logmean(np.mean([p.lower for p in parts],0))),
                adaptive_high=np.nan,sweeps=sum(p.path_count for p in parts))
