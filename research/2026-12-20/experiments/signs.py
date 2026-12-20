"""Sign recalibration for one-sided absolute error decisions.

For an upward action, the negative residual distribution enters only through
its probability. Change the probability of being below the reference while
retaining both truncated conditional shapes of the pooled predictive law.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from experiments.pricing import guarded_cap


def features(center, r, t):
    """All features are computable at the current deadline. No verification outcomes."""
    q = center.prob(r).clip(1.e-5, 1.-1.e-5)
    low, middle, high = (center.quantile(x) for x in (.1,.5,.9))
    span = np.maximum(.05, high-low)
    size = (r-t)/2
    matrix = np.column_stack([size, size**2, np.log(span), q, q*size,
                              (middle-r)/span, (high+low-2*middle)/span,
                              center.prob(r+.2)-center.prob(r-.2),
                              1-center.prob(t), np.sin(20*np.pi*r), np.cos(20*np.pi*r)])
    return matrix,q


def group_partition(fold, group, blocks=3, seed=15827):
    """Sequence-blocked cross-calibration *inside* a fixed model's outer test fold."""
    out = np.full(len(group), -1, int)
    if blocks < 2 or len(fold)!=len(group):
        raise ValueError("Invalid calibration split")
    for f in np.unique(fold):
        ix = np.flatnonzero(fold==f)
        units, i = np.unique(group[ix], return_inverse=True)
        if len(units)<blocks:
            raise ValueError("Not enough distinct sequences")
        assignment = np.random.default_rng(seed+int(f)).permutation(len(units))%blocks
        out[ix] = assignment[i]
    if (out<0).any():
        raise ValueError("Missing calibration assignment")
    return out


@dataclass
class SignFit:
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray

    def prob(self, x, q):
        z = ((x-self.mean)/self.scale).clip(-5.,5.)
        return expit(logit(q)+self.coef[0]+np.sum(z*self.coef[1:],axis=1)).clip(1.e-5,1.-1.e-5)


def fit_sign(x, q, observed_below, weight, penalty=.02):
    if (not len(q) or x.ndim!=2 or any(v.shape!=(len(x),) for v in (q,observed_below,weight))
            or not all(np.isfinite(v).all() for v in [x,q,observed_below,weight])
            or (q<=0).any() or (q>=1).any() or (weight<=0).any() or penalty<=0
            or not np.isin(observed_below, [0,1]).all()):
        raise ValueError("Bad sign calibration sample")
    w = weight/weight.sum()
    mean = np.sum(x*w[:,None],axis=0)
    scale = np.maximum(.01,np.sqrt(np.sum((x-mean)**2*w[:,None],axis=0)))
    z = np.column_stack([np.ones(len(x)), ((x-mean)/scale).clip(-5.,5.)])
    off = logit(q)
    def loss(b):
        t = off+np.einsum("ij,j->i",z,b)
        nll = np.logaddexp(0.,t)-observed_below*t
        grad = np.einsum("i,ij->j",w*(expit(t)-observed_below),z)
        return np.sum(w*nll)+.5*penalty*np.sum(b*b), grad+penalty*b
    fit = minimize(loss,np.zeros(z.shape[1]),method="L-BFGS-B",jac=True,
                   options={"ftol":1.e-12,"gtol":1.e-8,"maxiter":200})
    if not fit.success or not np.isfinite(fit.x).all():
        raise ArithmeticError(fit.message)
    return SignFit(mean,scale,fit.x)


def remap_level(level, original, revised):
    """Quantile of the KL projection which assigns revised mass to Y<=r."""
    if (not np.isfinite([original,revised]).all() or (original<=0).any() or (original>=1).any()
            or (revised<=0).any() or (revised>=1).any()):
        raise ValueError("Non-degenerate sign probabilities required")
    return np.where(level<=revised, original*level/revised,
                    original+(1-original)*(level-revised)/(1-revised)).clip(0.,1.)


def calibrated(center, r, t, revised, k, rho=1/.88, protect=True):
    """Weighted median after sign update and robust distortion, without discretizing r."""
    original = center.prob(r).clip(0.,1.)
    active = (original>1.e-5)&(original<1-1.e-5)
    q = original.clip(1.e-5,1.-1.e-5)
    f = center.prob(t).clip(0.,1.)
    cut = np.where(f<=q, revised*f/q, revised+(1-revised)*(f-q)/(1-q)).clip(0.,1.)
    u = np.minimum(rho*cut, 1-(1-cut)/rho)
    half = .5*(1+k*(1-u))
    b = np.where(half<=u, half, u+(half-u)/(1+k))
    h = np.maximum(b/rho,1-rho*(1-b)).clip(0.,1.)
    level = remap_level(h,q,revised)
    value = np.where(active,center.quantile(level),r)
    if not protect:
        return value
    cap = np.minimum(np.maximum(r,2*t-r),guarded_cap(r))
    return value.clip(r,cap)
